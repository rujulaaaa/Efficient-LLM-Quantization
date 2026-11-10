"""End-to-end compression of a Qwen3.5 checkpoint.

Decoder layers are streamed through the GPU one at a time, so the full model
never has to fit in memory: calibration activations go through a layer, its
linear weights are quantized with GPTQ, and the activations are then recomputed
through the quantized layer before moving on to the next one.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .calibration import load_token_counts, load_token_sequences
from .checkpoint import (
    CheckpointReader,
    copy_support_files,
    directory_bytes,
    resolve_checkpoint,
)
from .quantize import (
    EMBEDDING_NAME,
    LANGUAGE_LAYER_PREFIX,
    LANGUAGE_PREFIX,
    QuantPlan,
    QuantSpec,
    codebook,
    gptq_quantize,
    gptq_sweep,
    pack_codes,
    prepare_hessian,
    reconstruct,
    rotate,
    rotation_signs,
    rtn_quantize,
)

FORMAT_NAME = "cs6013-rotated-codebook-v1"
MANIFEST_NAME = "compression_config.json"
WEIGHTS_NAME = "model.safetensors"


@dataclass(frozen=True)
class CompressionOptions:
    method: str
    calibration_dataset: str
    calibration_file: str
    num_samples: int
    seq_len: int
    seed: int
    device: str
    target_fraction: float
    embedding_damping: float
    frequency_rows: int


class LayerStreamer:
    """Runs individual Qwen3.5 decoder layers, loading weights on demand."""

    def __init__(self, source: Path, reader: CheckpointReader, device: str):
        self.reader = reader
        self.device = torch.device(device)

        text_config = AutoConfig.from_pretrained(source).text_config
        with torch.device("meta"):
            skeleton = AutoModelForCausalLM.from_config(text_config, dtype=torch.bfloat16)
        self.skeleton = skeleton
        self.layers = skeleton.model.layers
        rotary_class = type(skeleton.model.rotary_emb)
        self.rotary = rotary_class(skeleton.config).to(self.device)

    def load(self, index: int) -> nn.Module:
        prefix = f"{LANGUAGE_LAYER_PREFIX}{index}."
        state = {
            name[len(prefix) :]: self.reader.get(name).to(self.device)
            for name in self.reader.names
            if name.startswith(prefix)
        }
        layer = self.layers[index]
        layer.load_state_dict(state, strict=True, assign=True)
        return layer.eval()

    def unload(self, index: int) -> None:
        self.layers[index].to("meta")

    def final_norm(self, weight: torch.Tensor) -> nn.Module:
        norm = self.skeleton.model.norm
        norm.load_state_dict({"weight": weight.to(self.device)}, assign=True)
        return norm

    @torch.inference_mode()
    def forward(self, layer: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden.to(self.device)
        positions = torch.arange(hidden.shape[1], device=self.device)[None, :]
        embeddings = self.rotary(hidden, positions[None].expand(3, -1, -1))
        return layer(
            hidden,
            position_embeddings=embeddings,
            attention_mask=None,
            position_ids=positions,
        )


def _collect_hessians(
    streamer: LayerStreamer,
    layer: nn.Module,
    linears: dict[str, nn.Linear],
    activations: list[torch.Tensor],
) -> dict[str, torch.Tensor]:
    hessians = {
        name: torch.zeros(
            module.in_features,
            module.in_features,
            dtype=torch.float32,
            device=streamer.device,
        )
        for name, module in linears.items()
    }

    def make_hook(name: str):
        def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            flat = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
            hessians[name].addmm_(flat.T, flat)

        return hook

    handles = [
        module.register_forward_pre_hook(make_hook(name))
        for name, module in linears.items()
    ]
    for hidden in activations:
        streamer.forward(layer, hidden)
    for handle in handles:
        handle.remove()
    return hessians


def _quantize_layer(
    index: int,
    streamer: LayerStreamer,
    plan: QuantPlan,
    activations: list[torch.Tensor],
) -> dict[str, tuple[torch.Tensor, torch.Tensor, QuantSpec]]:
    """GPTQ one decoder layer; ``activations`` is updated to its quantized output."""
    prefix = f"{LANGUAGE_LAYER_PREFIX}{index}."
    layer = streamer.load(index)

    linears: dict[str, nn.Linear] = {}
    specs: dict[str, QuantSpec] = {}
    for name, module in layer.named_modules():
        if isinstance(module, nn.Linear):
            spec = plan.spec_for(f"{prefix}{name}.weight", module.weight.shape)
            if spec is not None:
                linears[name], specs[name] = module, spec

    hessians = _collect_hessians(streamer, layer, linears, activations)

    results = {}
    for name, module in linears.items():
        codes, scales = gptq_quantize(module.weight.data, hessians.pop(name), specs[name])
        restored = reconstruct(codes, scales, specs[name])
        module.weight.data = restored.to(module.weight.dtype)
        results[f"{prefix}{name}.weight"] = (codes.cpu(), scales.cpu(), specs[name])

    for position, hidden in enumerate(activations):
        activations[position] = streamer.forward(layer, hidden).cpu()

    streamer.unload(index)
    return results


def _calibrated_language_layers(
    source: Path,
    reader: CheckpointReader,
    plan: QuantPlan,
    options: CompressionOptions,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, QuantSpec]], torch.Tensor]:
    """GPTQ all decoder layers. Also returns the output head's Hessian."""
    tokenizer = AutoTokenizer.from_pretrained(source)
    print(f"[calibration] {options.num_samples} x {options.seq_len} tokens "
          f"from {options.calibration_dataset}", flush=True)
    sequences = load_token_sequences(
        tokenizer,
        options.calibration_dataset,
        options.calibration_file,
        options.num_samples,
        options.seq_len,
        options.seed,
    )
    token_count = sum(sequence.numel() for sequence in sequences)
    print(f"[calibration] {token_count:,} tokens loaded", flush=True)

    embedding = reader.get(EMBEDDING_NAME)
    activations = [embedding[sequence] for sequence in sequences]
    del embedding

    streamer = LayerStreamer(source, reader, options.device)
    results: dict[str, tuple[torch.Tensor, torch.Tensor, QuantSpec]] = {}
    started = time.time()
    for index in range(len(streamer.layers)):
        results.update(_quantize_layer(index, streamer, plan, activations))
        elapsed = time.time() - started
        print(f"[gptq] layer {index + 1}/{len(streamer.layers)} ({elapsed:.0f}s)", flush=True)

    norm = streamer.final_norm(reader.get(f"{LANGUAGE_PREFIX}norm.weight"))
    width = activations[0].shape[-1]
    head_hessian = torch.zeros(width, width, dtype=torch.float32, device=streamer.device)
    with torch.inference_mode():
        for hidden in activations:
            states = norm(hidden[0].to(streamer.device)).float()
            head_hessian.addmm_(states.T, states)
    return results, head_hessian.clone()


def _hot_rows(
    source: Path, plan: QuantPlan, options: CompressionOptions, vocabulary: int
) -> torch.Tensor:
    """Sorted ids of the tokens that math text uses most."""
    tokenizer = AutoTokenizer.from_pretrained(source)
    counts = load_token_counts(
        tokenizer,
        options.calibration_dataset,
        options.calibration_file,
        options.frequency_rows,
        vocabulary,
    )
    # Ties, including tokens never seen, go to lower ids: BPE merges them first.
    ranking = counts.double() - torch.arange(vocabulary, dtype=torch.double) / vocabulary
    hot = torch.topk(ranking, plan.embedding_hot_rows).indices
    covered = counts[hot].sum().item() / counts.sum().item()
    print(f"[embedding] {plan.embedding_hot_rows} hot rows cover {covered:.5%} of tokens", flush=True)
    return hot.sort().values.to(torch.int32)


def _quantize_rows(
    weight: torch.Tensor,
    spec: QuantSpec,
    order: torch.Tensor | None,
    inverse: torch.Tensor | None,
    device: str,
    chunk: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a tall matrix in row chunks. GPTQ treats rows independently."""
    all_codes, all_scales = [], []
    for start in range(0, weight.shape[0], chunk):
        rows = weight[start : start + chunk].to(device)
        if inverse is None:
            codes, scales = rtn_quantize(rows, spec)
        else:
            rotated = rotate(rows.float(), spec.rotation_block)
            codes, scales = gptq_sweep(rotated, spec, order, inverse)
        all_codes.append(codes.cpu())
        all_scales.append(scales.cpu())
    return torch.cat(all_codes), torch.cat(all_scales)


def _quantize_embedding(
    source: Path,
    reader: CheckpointReader,
    plan: QuantPlan,
    options: CompressionOptions,
    head_hessian: torch.Tensor | None,
    output: dict[str, torch.Tensor],
) -> dict:
    """Split the tied embedding into frequent and rare rows at different widths."""
    weight = reader.get(EMBEDDING_NAME)
    cold_spec = plan.spec_for(EMBEDDING_NAME, list(weight.shape))
    hot_spec = QuantSpec(plan.embedding_hot_bits, cold_spec.group_size, cold_spec.rotation_block)

    order = inverse = None
    if head_hessian is not None:
        order, inverse = prepare_hessian(
            head_hessian, cold_spec.rotation_block, options.embedding_damping
        )

    hot = _hot_rows(source, plan, options, weight.shape[0]).long()
    cold_mask = torch.ones(weight.shape[0], dtype=torch.bool)
    cold_mask[hot] = False

    output[f"{EMBEDDING_NAME}.hot_rows"] = hot.to(torch.int32)
    for label, rows, spec in (("hot", weight[hot], hot_spec), ("cold", weight[cold_mask], cold_spec)):
        codes, scales = _quantize_rows(rows, spec, order, inverse, options.device)
        output[f"{EMBEDDING_NAME}.{label}.qweight"] = pack_codes(codes, spec.bits)
        output[f"{EMBEDDING_NAME}.{label}.scales"] = scales.contiguous()
    return {
        "shape": list(weight.shape),
        "kind": "row_split",
        "hot": _spec_fields(hot_spec),
        "cold": _spec_fields(cold_spec),
    }


def _spec_fields(spec: QuantSpec) -> dict:
    return {
        "bits": spec.bits,
        "group_size": spec.group_size,
        "rotation_block": spec.rotation_block,
    }


def compress_checkpoint(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
    plan: QuantPlan,
    options: CompressionOptions,
) -> None:
    source = resolve_checkpoint(checkpoint_path)
    destination = Path(output_path)
    destination.mkdir(parents=True, exist_ok=True)
    reader = CheckpointReader(source)

    calibrated: dict = {}
    head_hessian = None
    if options.method == "gptq":
        calibrated, head_hessian = _calibrated_language_layers(source, reader, plan, options)

    output: dict[str, torch.Tensor] = {}
    entries: dict[str, dict] = {}
    used_bits: set[int] = set()
    used_columns: set[int] = set()
    for name in reader.names:
        shape = reader.shape(name)
        if plan.is_dropped(name):
            dtype = str(reader.get(name).dtype).removeprefix("torch.")
            entries[name] = {"shape": shape, "kind": "zeros", "dtype": dtype}
            continue

        if name == EMBEDDING_NAME:
            entries[name] = _quantize_embedding(source, reader, plan, options, head_hessian, output)
            used_bits |= {entries[name]["hot"]["bits"], entries[name]["cold"]["bits"]}
            used_columns.add(shape[1])
            continue

        spec = plan.spec_for(name, shape)
        if spec is None:
            entries[name] = {"shape": shape, "kind": "raw"}
            output[name] = reader.get(name).contiguous()
            continue

        if name in calibrated:
            codes, scales, _ = calibrated.pop(name)
        else:
            codes, scales = rtn_quantize(reader.get(name).to(options.device), spec)
            codes, scales = codes.cpu(), scales.cpu()
        entries[name] = {"shape": shape, "kind": "quantized", **_spec_fields(spec)}
        output[f"{name}.qweight"] = pack_codes(codes, spec.bits)
        output[f"{name}.scales"] = scales.contiguous()
        used_bits.add(spec.bits)
        if spec.rotation_block:
            used_columns.add(shape[1])

    # Shared tables, so decompression does not depend on regenerating them.
    for bits in used_bits:
        output[f"codebook.{bits}"] = codebook(bits).contiguous()
    for columns in used_columns:
        output[f"rotation.signs.{columns}"] = rotation_signs(columns)

    save_file(output, destination / WEIGHTS_NAME, metadata={"format": FORMAT_NAME})
    del output

    copy_support_files(source, destination)
    manifest = {
        "format": FORMAT_NAME,
        "model_name": model_name,
        "method": options.method,
        "restore_dtype": "float16",
        "tensors": entries,
    }
    (destination / MANIFEST_NAME).write_text(json.dumps(manifest))

    compressed_bytes = directory_bytes(destination)
    fraction = compressed_bytes / reader.total_bytes
    print(f"[size] original weights: {reader.total_bytes:,} bytes")
    print(f"[size] compressed directory: {compressed_bytes:,} bytes")
    print(f"[size] fraction of original: {fraction:.4f} (target {options.target_fraction})")
    if fraction > options.target_fraction:
        print("[size] WARNING: checkpoint is larger than the target")
