## Efficient LLM Quantization

A sensitivity-aware model compression pipeline for reducing the storage and memory footprint of large language models while preserving reasoning performance.

### Overview

This project explores low-bit quantization of Qwen3-4B-Instruct-2507 using a custom GPTQ-based compression pipeline. It combines Hessian-aware reconstruction, Hadamard transforms, Lloyd–Max quantization, sensitivity-guided precision allocation, and rANS entropy coding.

### Key Components

- **GPTQ-based quantization:** Hessian-guided weight reconstruction.
- **Hadamard transforms:** Improved weight representation before quantization.
- **Lloyd–Max quantization:** Adaptive quantization level optimization.
- **Sensitivity-aware allocation:** Per-row precision assignment based on reconstruction sensitivity.
- **Entropy coding:** rANS encoding for compact model storage.

### Evaluation

The compressed model is restored to Hugging Face format and evaluated on reasoning and knowledge benchmarks, including GPQA Diamond and MMLU-Pro.

| Compression target | Bits per weight | Agreement |
|---|---:|---:|
| 10% | 1.65 | 88.4% |
| 20% | 3.57 | 97.6% |

### Running Evaluation

```bash
python evaluation/eval_submission.py \
  --submission sample_submission/code.py \
  --model Qwen/Qwen3-4B-Instruct-2507
```

Use `--limit 1` for a smoke test.

### Research Focus

Exploring the trade-off between model compression, reconstruction error, and retained reasoning capability through sensitivity-aware quantization.
