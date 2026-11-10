# Qwen3.5-4B, Compression target 40%

## Data types

| Stage | dtype |
| --- | --- |
| Base model | `torch.bfloat16` |
| Compressed: language-model linear layers | `int6`, group size 128, `float16` scales |
| Compressed: token embedding (tied with the output head) | `int8`, one `float16` scale per row |
| Compressed: vision tower and MTP head linear layers | `int4`, group size 128, `float16` scales |
| Compressed: norms, biases, small gates, convolutions | unchanged (`bfloat16` / `float32`) |
| Decompressed model | `torch.float16` (the few `float32` base tensors stay `float32`) |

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
or base model is needed; about 10 GB of system RAM is used.

```bash
python decompress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <compressed_checkpoint> \
    --output_path <output_path>
```

The output is a standard sharded Hugging Face checkpoint with the same tensor
names as `Qwen/Qwen3.5-4B`, including the vision tower.

## Reproduce the compressed checkpoint

`--checkpoint_path` accepts a local directory or `Qwen/Qwen3.5-4B`. A CUDA GPU
with 8 GB of memory and 16 GB of system RAM is enough; the run takes about 15
minutes on an RTX 4060 Laptop GPU. Internet access is needed for the calibration
data.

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
| `model.safetensors` | Packed weights and scales |
| `compression_config.json` | Per-tensor format, read by `decompress.py` |
| `config.json`, `preprocessor_config.json`, `video_preprocessor_config.json` | Model configuration |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | Tokenizer |
