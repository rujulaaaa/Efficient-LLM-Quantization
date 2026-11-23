"""End-to-end compression of a Qwen3.5 checkpoint to a byte budget.

1. Sensitivity: one forward/backward pass of the language model gives the
   diagonal output Fisher of every linear layer and of the vocabulary.
2. Analysis: decoder layers are streamed through the GPU with the original
   weights to measure each layer's GPTQ error trace (input side).
3. Planning: every row gets ``step = sqrt(lam * columns / sensitivity)``;
   rate curves predict the size for each ``lam``.
4. GPTQ: layers are quantized in order with their activations recomputed
   through the already quantized layers. After each layer the bytes actually
   produced feed back into ``lam`` so the total lands on the budget.
5. The tied embedding is quantized last with the output head's Hessian, and
   re-planned until it fits what is left of the budget exactly.
"""

from __future__ import annotations

import json
import lzma
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .allocation import (
    RateController,
    TensorPlan,
    global_grid,
    measure_curve,
    smooth_rows,
    solve_lambda,
)
from .calibration import load_token_counts, load_token_sequences
from .checkpoint import CheckpointReader, directory_bytes, resolve_checkpoint
from .entropy import assign_buckets, encode_codes
from .quantize import (
    EMBEDDING_NAME,
    LANGUAGE_LAYER_PREFIX,
    LANGUAGE_PREFIX,
    centroid_offset,
    decode_rho,
    encode_rho,
    error_trace,
    gptq_sweep,
    is_dropped,
    is_quantized,
    prepare_hessian,
    reconstruct,
    rotate,
)
from .sensitivity import Sensitivity, measure_sensitivity
from .tune import TuneOptions, tune_scales

FORMAT_NAME = "cs6013-entropy-coded-v1"
MANIFEST_NAME = "compression_config.json"
WEIGHTS_NAME = "model.safetensors"
MAX_SHARD_BYTES = 1_900_000_000
COMPRESSED_SUPPORT = {"tokenizer.json": "tokenizer.json.xz"}
SUPPORT_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)
EMBEDDING_CHUNK = 32768


@dataclass(frozen=True)
class CompressionOptions:
    target_fraction: float
    calibration_dataset: str
    calibration_file: str
    num_samples: int
    seq_len: int
    analysis_samples: int
    sensitivity_samples: int
    sensitivity_seq_len: int
    frequency_rows: int
    row_sensitivity_weight: float
    max_logit_error: float
    damping: float
    embedding_damping: float
    margin_bytes: int
    seed: int
    device: str
    dtype: str
    cache_dir: str | None
    tune_steps: int = 0
    tune_seq_len: int = 1024
    tune_lr_scale: float = 2e-4
    tune_lr_norm: float = 5e-5
    tune_top_k: int = 32


def _log(message: str) -> None:
    print(message, flush=True)


# --------------------------------------------------------------------------
# Layer streaming
# --------------------------------------------------------------------------


class LayerStreamer:
    """Runs individual Qwen3.5 decoder layers, loading weights on demand."""

    def __init__(self, source: Path, reader: CheckpointReader, device: str, dtype: torch.dtype):
        self.reader = reader
        self.device = torch.device(device)
        self.dtype = dtype

        text_config = AutoConfig.from_pretrained(source).text_config
        with torch.device("meta"):
            skeleton = AutoModelForCausalLM.from_config(text_config, dtype=dtype)
        self.skeleton = skeleton
        self.layers = skeleton.model.layers
        self.rotary = type(skeleton.model.rotary_emb)(skeleton.config).to(self.device)

    def _cast(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dtype in (torch.bfloat16, torch.float16):
            tensor = tensor.to(self.dtype)
        return tensor.to(self.device)

    def load(self, index: int) -> nn.Module:
        prefix = f"{LANGUAGE_LAYER_PREFIX}{index}."
        state = {
            name[len(prefix) :]: self._cast(self.reader.get(name))
            for name in self.reader.names
            if name.startswith(prefix)
        }
        layer = self.layers[index]
        layer.load_state_dict(state, strict=True, assign=True)
        return layer.eval()

    def unload(self, index: int) -> None:
        self.layers[index].to("meta")

    def final_norm(self) -> nn.Module:
        norm = self.skeleton.model.norm
        weight = self.reader.get(f"{LANGUAGE_PREFIX}norm.weight")
        norm.load_state_dict({"weight": self._cast(weight)}, assign=True)
        return norm

    @torch.inference_mode()
    def forward(self, layer: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden.to(self.device)
        positions = torch.arange(hidden.shape[1], device=self.device)[None, :]
        embeddings = self.rotary(hidden, positions[None].expand(3, -1, -1))
        return layer(hidden, position_embeddings=embeddings, attention_mask=None, position_ids=positions)


def _linears(layer: nn.Module, index: int, shapes: dict[str, list[int]]) -> dict[str, nn.Linear]:
    prefix = f"{LANGUAGE_LAYER_PREFIX}{index}."
    found = {}
    for name, module in layer.named_modules():
        full = f"{prefix}{name}.weight"
        if isinstance(module, nn.Linear) and full in shapes and is_quantized(full, shapes[full]):
            found[full] = module
    return found


def _collect_hessians(
    streamer: LayerStreamer, layer: nn.Module, linears: dict[str, nn.Linear], activations
) -> tuple[dict[str, torch.Tensor], int]:
    """``X^T X / tokens`` for every linear, sharing work between linears with one input."""
    hessians: dict[str, torch.Tensor] = {}
    # Inputs seen in the current forward pass, kept alive so ids are not reused.
    by_input: list[tuple[torch.Tensor, torch.Tensor]] = []

    def make_hook(name: str):
        def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            source = inputs[0]
            for seen, matrix in by_input:
                if seen is source:
                    hessians[name] = matrix
                    return
            if name not in hessians:
                width = source.shape[-1]
                hessians[name] = torch.zeros(width, width, dtype=torch.float32, device=source.device)
            flat = source.reshape(-1, source.shape[-1]).float()
            hessians[name].addmm_(flat.T, flat)
            by_input.append((source, hessians[name]))

        return hook

    handles = [module.register_forward_pre_hook(make_hook(n)) for n, module in linears.items()]
    tokens = 0
    for hidden in activations:
        by_input.clear()
        streamer.forward(layer, hidden)
        tokens += hidden.shape[1]
    for handle in handles:
        handle.remove()
    # Linears that share an input share one accumulator; scale each once.
    with torch.inference_mode():  # the accumulators were created inside the forward pass
        for matrix in {id(m): m for m in hessians.values()}.values():
            matrix /= tokens
    return hessians, tokens


# --------------------------------------------------------------------------
# Passes
# --------------------------------------------------------------------------


def _cached(cache: Path | None, name: str, compute):
    if cache is not None and (cache / name).is_file():
        _log(f"[cache] loading {name}")
        return torch.load(cache / name, weights_only=False)
    value = compute()
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        torch.save(value, cache / name)
    return value


def _embed(reader: CheckpointReader, sequences, dtype: torch.dtype) -> list[torch.Tensor]:
    embedding = reader.get(EMBEDDING_NAME)
    activations = [embedding[sequence].to(dtype) for sequence in sequences]
    del embedding
    return activations


def analysis_pass(source, reader, sequences, options, dtype) -> dict[str, float]:
    """GPTQ error traces with the original weights; also the output head's."""
    streamer = LayerStreamer(source, reader, options.device, dtype)
    shapes = {name: reader.shape(name) for name in reader.names}
    activations = _embed(reader, sequences, dtype)
    traces: dict[str, float] = {}
    started = time.time()
    for index in range(len(streamer.layers)):
        layer = streamer.load(index)
        linears = _linears(layer, index, shapes)
        hessians, _ = _collect_hessians(streamer, layer, linears, activations)
        for name in linears:
            _, inverse = prepare_hessian(hessians[name], options.damping)
            traces[name] = error_trace(inverse)
        del hessians
        for position, hidden in enumerate(activations):
            activations[position] = streamer.forward(layer, hidden).cpu()
        streamer.unload(index)
        _log(f"[analysis] layer {index + 1}/{len(streamer.layers)} ({time.time() - started:.0f}s)")

    head = _head_hessian(streamer, activations)
    _, inverse = prepare_hessian(head, options.embedding_damping)
    traces[EMBEDDING_NAME] = error_trace(inverse)
    return traces


def _head_hessian(streamer: LayerStreamer, activations) -> torch.Tensor:
    norm = streamer.final_norm()
    width = activations[0].shape[-1]
    hessian = torch.zeros(width, width, dtype=torch.float32, device=streamer.device)
    tokens = 0
    with torch.inference_mode():
        for hidden in activations:
            states = norm(hidden[0].to(streamer.device)).float()
            hessian.addmm_(states.T, states)
            tokens += states.shape[0]
    return hessian / tokens


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------


def build_plans(
    reader: CheckpointReader,
    sensitivity: Sensitivity,
    traces: dict[str, float],
    frequencies: torch.Tensor,
    options: CompressionOptions,
) -> dict[str, TensorPlan]:
    plans: dict[str, TensorPlan] = {}
    for name in reader.names:
        shape = reader.shape(name)
        if not is_quantized(name, shape) or name == EMBEDDING_NAME:
            continue
        weight = reader.get(name).float()
        fisher = smooth_rows(sensitivity.rows[name], options.row_sensitivity_weight)
        plans[name] = TensorPlan(
            name=name,
            columns=shape[1],
            sensitivity=fisher * traces[name],
            rms=weight.pow(2).mean(1).sqrt(),
        )

    # Embedding: output-head term plus input term from token frequencies.
    weight = reader.get(EMBEDDING_NAME).float()
    input_energy = float(sensitivity.embedding_input.sum())  # mean |g|^2 per token
    head_trace = traces[EMBEDDING_NAME]
    combined = sensitivity.head.double() * head_trace + frequencies.double() * input_energy
    # Cap the step so a row's RMS logit error stays below max_logit_error:
    # RMS^2 = step^2 * trace / 12.
    cap = options.max_logit_error * (12.0 / head_trace) ** 0.5
    plans[EMBEDDING_NAME] = TensorPlan(
        name=EMBEDDING_NAME,
        columns=weight.shape[1],
        sensitivity=combined.clamp_min(1e-30),
        rms=weight.pow(2).mean(1).sqrt(),
        max_step=torch.full((weight.shape[0],), cap, dtype=torch.float64),
    )
    return plans


def measure_curves(reader, plans: dict[str, TensorPlan], device: str) -> None:
    grid = global_grid(list(plans.values()))
    started = time.time()
    for count, (name, plan) in enumerate(plans.items(), start=1):
        measure_curve(plan, reader.get(name), grid, device)
        if count % 25 == 0 or count == len(plans):
            _log(f"[plan] rate curves {count}/{len(plans)} ({time.time() - started:.0f}s)")


# --------------------------------------------------------------------------
# Quantization
# --------------------------------------------------------------------------


def _row_format(plan: TensorPlan, lam: float, device: str):
    step = plan.steps(lam).to(device)
    rms = plan.rms.to(device).float()
    rho_code = encode_rho(centroid_offset(rms / step))
    buckets = assign_buckets(rms / step)
    return step, rho_code, decode_rho(rho_code), buckets


def _store(output: dict[str, torch.Tensor], name: str, step, rho_code, buckets, encoded) -> int:
    tensors = {
        f"{name}.stream": torch.from_numpy(encoded["stream"]),
        f"{name}.low": torch.from_numpy(encoded["low"]),
        f"{name}.offsets": torch.from_numpy(encoded["offsets"]),
        f"{name}.counts": torch.from_numpy(encoded["counts"]),
        f"{name}.step": step.to(torch.float16).cpu(),
        f"{name}.rho": rho_code.cpu(),
        f"{name}.bucket": buckets.cpu(),
    }
    output.update(tensors)
    return sum(t.numel() * t.element_size() for t in tensors.values())


def gptq_pass(source, reader, sequences, plans, controller, options, dtype, output, entries):
    streamer = LayerStreamer(source, reader, options.device, dtype)
    shapes = {name: reader.shape(name) for name in reader.names}
    activations = _embed(reader, sequences, dtype)
    started = time.time()

    for index in range(len(streamer.layers)):
        layer = streamer.load(index)
        linears = _linears(layer, index, shapes)
        hessians, _ = _collect_hessians(streamer, layer, linears, activations)
        lam = controller.next_lambda()
        layer_bytes = 0
        for name, module in linears.items():
            plan = plans[name]
            step, rho_code, rho, buckets = _row_format(plan, lam, options.device)
            order, inverse = prepare_hessian(hessians.pop(name), options.damping)
            codes = gptq_sweep(rotate(module.weight.data), step, rho, order, inverse)
            module.weight.data = reconstruct(codes, step, rho).to(module.weight.dtype)
            encoded = encode_codes(codes.cpu().numpy(), buckets.cpu().numpy())
            size = _store(output, name, step, rho_code, buckets, encoded)
            entries[name] = {"shape": list(module.weight.shape), "kind": "coded"}
            controller.record(name, lam, size)
            layer_bytes += size
        del hessians

        for position, hidden in enumerate(activations):
            activations[position] = streamer.forward(layer, hidden).cpu()
        streamer.unload(index)
        _log(
            f"[gptq] layer {index + 1}/{len(streamer.layers)} lam={lam:.3e} "
            f"{layer_bytes / 1e6:.1f} MB, used {controller.used / 1e6:.1f} of "
            f"{controller.budget / 1e6:.1f} MB, ratio {controller.ratio:.3f} "
            f"({time.time() - started:.0f}s)"
        )
    return _head_hessian(streamer, activations)


def quantize_embedding(reader, plan, head_hessian, budget, ratio, options, output, entries) -> int:
    """GPTQ the tied embedding against the output head's Hessian, fitted to ``budget``.

    Rows capped by ``max_logit_error`` set a size floor. If even the coarsest
    allowed steps do not fit, the cap is relaxed and the row is told so.
    """
    weight = reader.get(EMBEDDING_NAME)
    order, inverse = prepare_hessian(head_hessian, options.embedding_damping)
    cap = plan.max_step.clone()
    lam = solve_lambda([plan], budget, ratio)
    best = None
    previous = None
    for attempt in range(8):
        step, rho_code, rho, buckets = _row_format(plan, lam, options.device)
        codes = np.empty(weight.shape, dtype=np.int32)
        for start in range(0, weight.shape[0], EMBEDDING_CHUNK):
            end = min(start + EMBEDDING_CHUNK, weight.shape[0])
            rotated = rotate(weight[start:end].to(options.device))
            chunk = gptq_sweep(rotated, step[start:end], rho[start:end], order, inverse)
            codes[start:end] = chunk.cpu().numpy()
        encoded = encode_codes(codes, buckets.cpu().numpy())
        size = sum(a.nbytes for a in encoded.values()) + weight.shape[0] * 4
        relax = float(plan.max_step[0] / cap[0])
        _log(f"[embedding] attempt {attempt + 1}: lam={lam:.3e} cap x{relax:.2f} "
             f"{size / 1e6:.2f} MB for a budget of {budget / 1e6:.2f} MB")
        if size <= budget:
            if best is None or size > best[0]:
                best = (size, step, rho_code, buckets, encoded)
            if size >= 0.995 * budget:
                break
        ratio = size / max(plan.predict(lam), 1.0)
        stuck = previous is not None and size > budget and size > 0.995 * previous
        previous = size
        if stuck:
            # Size no longer responds to lam: the cap is the floor. Loosen it.
            plan.max_step = plan.max_step * 1.3
            measure_curve(plan, weight, plan.lambdas, options.device)
            ratio = 1.0
        lam = solve_lambda([plan], budget * (0.998 if size > budget else 1.0), ratio)
    if best is None:
        raise RuntimeError("Could not fit the embedding into the remaining budget")
    _, step, rho_code, buckets, encoded = best
    entries[EMBEDDING_NAME] = {"shape": list(weight.shape), "kind": "coded"}
    return _store(output, EMBEDDING_NAME, step, rho_code, buckets, encoded)


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def _support_bytes(source: Path) -> int:
    total = 0
    for name in SUPPORT_FILES:
        path = source / name
        if not path.is_file():
            continue
        if name in COMPRESSED_SUPPORT:
            total += len(lzma.compress(path.read_bytes(), preset=9 | lzma.PRESET_EXTREME))
        else:
            total += path.stat().st_size
    return total


def write_support_files(source: Path, destination: Path) -> None:
    for name in SUPPORT_FILES:
        path = source / name
        if not path.is_file():
            continue
        if name in COMPRESSED_SUPPORT:
            data = lzma.compress(path.read_bytes(), preset=9 | lzma.PRESET_EXTREME)
            (destination / COMPRESSED_SUPPORT[name]).write_bytes(data)
        else:
            shutil.copy2(path, destination / name)


def _write_weights(output: dict[str, torch.Tensor], destination: Path) -> list[str]:
    """One ``model.safetensors``, or numbered shards when larger than ``MAX_SHARD_BYTES``.

    Shards keep every file small enough to download and upload one at a time.
    """
    shards: list[dict[str, torch.Tensor]] = [{}]
    used = 0
    for name, tensor in output.items():
        size = tensor.numel() * tensor.element_size()
        if used and used + size > MAX_SHARD_BYTES:
            shards.append({})
            used = 0
        shards[-1][name] = tensor
        used += size
    if len(shards) == 1:
        names = [WEIGHTS_NAME]
    else:
        names = [f"model-{i:05d}-of-{len(shards):05d}.safetensors" for i in range(1, len(shards) + 1)]
    for name, shard in zip(names, shards):
        save_file(shard, destination / name, metadata={"format": FORMAT_NAME})
    return names


def compress_checkpoint(model_name: str, checkpoint_path: str, output_path: str, options) -> None:
    source = resolve_checkpoint(checkpoint_path)
    destination = Path(output_path)
    destination.mkdir(parents=True, exist_ok=True)
    reader = CheckpointReader(source)
    dtype = getattr(torch, options.dtype)
    cache = Path(options.cache_dir) if options.cache_dir else None
    tokenizer = AutoTokenizer.from_pretrained(source)

    # Byte budget for the coded matrices.
    output: dict[str, torch.Tensor] = {}
    entries: dict[str, dict] = {}
    raw_bytes = 0
    for name in reader.names:
        shape = reader.shape(name)
        if is_dropped(name):
            dtype_name = str(reader.get(name).dtype).removeprefix("torch.")
            entries[name] = {"shape": shape, "kind": "zeros", "dtype": dtype_name}
        elif not is_quantized(name, shape):
            tensor = reader.get(name).contiguous()
            output[name] = tensor
            entries[name] = {"shape": shape, "kind": "raw"}
            raw_bytes += tensor.numel() * tensor.element_size()
    # The reference size is the base model's text tower (all tensors except the
    # vision tower), and the whole output directory is counted against it.
    reference = reader.text_bytes
    total_budget = options.target_fraction * reference
    fixed = raw_bytes + _support_bytes(source) + options.margin_bytes
    budget = total_budget - fixed
    _log(f"[budget] target {total_budget / 1e6:.1f} MB, fixed {fixed / 1e6:.1f} MB, "
         f"coded matrices {budget / 1e6:.1f} MB")

    # 1. Output-side sensitivity.
    def sensitivity_inputs():
        sequences = load_token_sequences(
            tokenizer, options.calibration_dataset, options.calibration_file,
            options.sensitivity_samples, options.sensitivity_seq_len, options.seed + 1,
            skip=options.num_samples,
        )
        _log(f"[sensitivity] {len(sequences)} sequences of up to {options.sensitivity_seq_len} tokens")
        return measure_sensitivity(source, reader, sequences, options.device, dtype).__dict__

    sensitivity = Sensitivity(**_cached(cache, "sensitivity.pt", sensitivity_inputs))
    torch.cuda.empty_cache()

    # 2. Calibration data and input-side traces.
    sequences = load_token_sequences(
        tokenizer, options.calibration_dataset, options.calibration_file,
        options.num_samples, options.seq_len, options.seed,
    )
    _log(f"[calibration] {sum(s.numel() for s in sequences):,} tokens")
    traces = _cached(
        cache, "traces.pt",
        lambda: analysis_pass(source, reader, sequences[: options.analysis_samples], options, dtype),
    )

    vocabulary = reader.shape(EMBEDDING_NAME)[0]

    def frequencies():
        counts = load_token_counts(
            tokenizer, options.calibration_dataset, options.calibration_file,
            options.frequency_rows, vocabulary,
        )
        return counts.double() / counts.sum()

    token_frequency = _cached(cache, "frequencies.pt", frequencies)

    # 3. Plan.
    plans = build_plans(reader, sensitivity, traces, token_frequency, options)
    measure_curves(reader, plans, options.device)
    initial = solve_lambda(list(plans.values()), budget, 1.05)
    _log(f"[plan] initial lam={initial:.3e}")

    # 4. GPTQ with rate control; the embedding stays in the plan until the end.
    # GPTQ codes come out about 5% wider than the round-to-nearest estimate.
    controller = RateController(list(plans.values()), budget, initial_ratio=1.05)
    head_hessian = gptq_pass(source, reader, sequences, plans, controller, options, dtype, output, entries)

    # 5. Embedding with what is left.
    remaining = budget - controller.used
    used = quantize_embedding(
        reader, plans[EMBEDDING_NAME], head_hessian, remaining, controller.ratio,
        options, output, entries,
    )
    _log(f"[embedding] {used / 1e6:.2f} MB")

    # 6. Distil step sizes and norms end to end (same bytes).
    if options.tune_steps > 0:
        del sequences
        tune_sequences = load_token_sequences(
            tokenizer, options.calibration_dataset, options.calibration_file,
            options.tune_steps, options.tune_seq_len, options.seed + 2,
        )
        tune_scales(
            source, reader, output, entries, tune_sequences,
            TuneOptions(options.tune_steps, options.tune_lr_scale, options.tune_lr_norm, options.tune_top_k),
            options.device, _log,
        )

    weight_files = _write_weights(output, destination)
    del output
    write_support_files(source, destination)
    manifest = {
        "format": FORMAT_NAME,
        "model_name": model_name,
        "restore_dtype": "bfloat16",
        "compressed_support_files": COMPRESSED_SUPPORT,
        "weight_files": weight_files,
        "tensors": entries,
    }
    (destination / MANIFEST_NAME).write_text(json.dumps(manifest))

    size = directory_bytes(destination)
    fraction = size / reference
    _log(f"[size] original text-tower weights: {reference:,} bytes")
    _log(f"[size] compressed directory: {size:,} bytes")
    _log(f"[size] fraction of original: {fraction:.4f} (target {options.target_fraction})")
    if fraction > options.target_fraction:
        _log("[size] WARNING: checkpoint is larger than the target")
