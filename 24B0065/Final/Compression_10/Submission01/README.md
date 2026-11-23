# Qwen3.5-4B, Compression target 10%

## Data types

| Stage | dtype |
| --- | --- |
| Base model | `torch.bfloat16` |
| Compressed: language-model linear layers and the tied token embedding | entropy-coded integer codes (rANS, 32-bit words) with one `float16` step and one `uint8` offset per row |
| Compressed: RMSNorm weights | `float16` |
| Compressed: biases, convolutions, DeltaNet gates | unchanged (`bfloat16` / `float32`) |
| Compressed: vision tower and MTP head | not stored; restored as zeros |
| Compressed: `tokenizer.json` | xz-compressed, restored byte for byte |
| Decompressed model | `torch.bfloat16` (the few `float32` base tensors stay `float32`) |

## Setup

Python 3.12 or newer. Dependencies target CUDA 12.6.

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
source .venv/bin/activate
```

With pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install .
```

## Decompress the submitted checkpoint

`--checkpoint_path` accepts a local directory or a Hugging Face repo id. No GPU
or base model is needed; about 12 GB of system RAM and 9.3 GB of disk are used.

```bash
python decompress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <compressed_checkpoint> \
    --output_path <output_path>
```

The output is a standard sharded Hugging Face checkpoint with the same tensor
names as `Qwen/Qwen3.5-4B`, so it loads with the multimodal
`Qwen3_5ForConditionalGeneration` class in Transformers and vLLM.

## Reproduce the compressed checkpoint

`--checkpoint_path` accepts a local directory or `Qwen/Qwen3.5-4B`. A CUDA GPU
with 16 GB of memory and 30 GB of system RAM is enough. Internet access is
needed for the calibration data.

```bash
python compress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <base_checkpoint> \
    --output_path <output_path>
```

All other options have defaults, listed by `python compress.py --help`.

## Checkpoint contents

| File | Purpose |
| --- | --- |
| `model.safetensors`, or `model-0000N-of-0000M.safetensors` above 1.9 GB | Entropy-coded weights, per-row steps, histograms, and unchanged small tensors |
| `compression_config.json` | Per-tensor storage kind, read by `decompress.py` |
| `tokenizer.json.xz` | Tokenizer, restored to `tokenizer.json` by `decompress.py` |
| `config.json`, `preprocessor_config.json`, `video_preprocessor_config.json` | Model configuration |
| `tokenizer_config.json`, `chat_template.jinja` | Tokenizer settings |
