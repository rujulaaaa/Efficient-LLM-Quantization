# Approach and what was actually done — Week01 / Track1 / 10% submission

Reference material for writing the report in your own words. See the note at
the bottom about the No-AI report policy before reusing any of this text.

## Goal for this submission

First, simplest possible Track 1 (pure memory) submission: get the full
pipeline — pruning method, checkpoint packaging, restore, evaluation,
repo/HF submission format — working end to end at a modest 10% memory
reduction target, before attempting any more sophisticated technique
(Wanda, OBD, SparseGPT) taught later in the course.

## 1. Environment setup

- Confirmed the starter codebase (`evaluation/`, `pyproject.toml`,
  `sample_submission/`, `gptq_submission/`) requires Python >=3.12; system
  only had 3.10. Used `uv` to fetch a standalone Python 3.12 and manage the
  venv, avoiding `sudo`/system package changes.
- Verified `torch` (2.13.0+cu130) sees the GPU (`RTX 4060 Laptop`, 8GB VRAM)
  before doing anything model-related.
- Redirected `HF_HOME` to `/var/tmp/rujula_hf_cache` (a second partition
  with 37GB free) instead of `/home` (98% full, 2.6GB free), rather than
  clearing any of the user's existing unrelated caches.

## 2. Confirming the exact model

The Project Spec's informal "Qwen-3.5-4B" was cross-checked against the
starter repo's actual pinned model id: `Qwen/Qwen3-4B-Instruct-2507`
(`evaluation/common.py::DEFAULT_MODEL`). Used this exact id throughout.

## 3. Deciding the pruning scope (documented fully in `SCOPE.md`)

Rather than assuming a scope, loaded the real model architecture (via
`AutoModelForCausalLM.from_config`, which only needs the tiny `config.json`,
not the full weights) and computed actual parameter-bucket percentages:

- MLP linears (gate/up/down_proj): 66.86%
- Attention linears (q/k/v/o_proj): 23.46%
- embed_tokens / lm_head: 9.67%
- Norms: ~0.00%

Checked `config.tie_word_embeddings` and confirmed empirically
(`data_ptr()` equality) that `embed_tokens` and `lm_head` are the literal
same tensor — not two independent decisions.

**Decision**: prune only attention + MLP linears (90.32% of params).
Exclude the tied embedding/lm_head (too much blast radius for a first
baseline) and norms (numerically negligible, but disproportionately
sensitivity-critical).

## 4. Pruning method

Global one-shot **unstructured magnitude pruning** — the simplest technique
from the pruning material covered so far (magnitude thresholding, no
retraining, no calibration data — the baseline before OBD/OBS/IMP add
sensitivity-awareness or retraining).

Two implementation problems specific to doing this at LLM scale had to be
solved, not just the pruning idea itself:

- **Threshold-finding at ~3.6B pooled elements.** Sorting/`torch.quantile`
  over the full pooled scope is infeasible. Implemented a binary search
  over the threshold *value* itself: at each candidate threshold, count how
  many scoped elements fall below it (cheap, per-tensor, no sort needed),
  and narrow the search until the count matches the target pruned count.
  Verified this hits the target sparsity to within 0.01% on synthetic
  tensors before running it on the real 4B-param model.

- **Realizing an actual memory reduction.** Zeroing weights inside a dense
  bf16 tensor does not shrink anything by itself. Implemented a sparse
  storage format: a 1-bit-per-element keep-mask (`numpy.packbits`) plus only
  the surviving values (still bf16). Explicitly worked out why this beats
  the alternatives at the sparsity level involved (~17%): a `torch.bool`
  mask costs 1 byte/element (0.5x the tensor's own bf16 size — more
  overhead than the pruning saves), and COO-style index storage costs
  ~4 bytes per *surviving* element (worse than bitmask below roughly 75%+
  sparsity). The bit-packed mask costs a flat 0.0625x overhead regardless of
  sparsity level.

- **Connecting scope + storage overhead back to the 10% target.** Because
  only 90.32% of params are eligible for pruning, and because the bitmask
  itself has a small storage cost, "prune 10% of the scope" would *not*
  yield a 10% total reduction. Solved the resulting equation in `SCOPE.md`
  for the within-scope sparsity that does: **s ≈ 17.32%**.

## 5. Implementation (`code.py`)

- `convert_from_hf_checkpoint`: loads the model in bf16 on CPU, computes the
  global threshold via the binary search above (restricted to the scoped
  tensors), packs scoped tensors as bitmask+values, leaves excluded tensors
  (embed_tokens/lm_head, norms) untouched, saves via `torch.save`.
- `convert_to_hf_checkpoint`: unpacks each sparse entry back to a dense
  tensor (`numpy.unpackbits`, scatter values into kept positions, reshape),
  reassembles the full `state_dict`, loads it into a freshly instantiated
  model, and writes it out via `save_pretrained` in bf16.
- Unit-tested `_is_prunable`, `_find_global_threshold`, and the
  pack/unpack round trip on small synthetic tensors *before* running
  against the real 8GB model, to catch logic bugs cheaply.

## 6. Evaluation methodology

Since the real leaderboard eval set is hidden (per Project Spec), built a
proxy: MMLU-Pro's `math` category (`evaluation/evaluate_mmlu_pro.py
--split test --categories math`). Full category is 1,351 questions; at
observed 20-90s/example generation time that's >24h, so used a **fixed
30-question subset** (`--limit 30`) for both baseline and pruned model, so
comparisons stay valid across weeks even though it isn't the full category.

Ran `evaluation/eval_submission.py` (the TAs' own reproduction script) to
independently confirm `code.py`'s two functions work end-to-end and to get
the on-disk compressed/restored checkpoint sizes from a script we don't
control, not just our own accounting.

## 7. Results

| | Size | Math accuracy (30 Qs, fixed subset) |
|---|---|---|
| Baseline (unmodified) | 8,044,982,000 bytes (7.49 GiB) | 93.33% (28/30) |
| Pruned (this submission) | 7,232,739,423 bytes (6.74 GiB) | 90.00% (27/30) |
| Change | **-10.10%** (target: -10.00%) | -3.33pp (1 more wrong of 30) |

Achieved compression landed within 0.1 percentage points of the 10% target,
which is a direct validation of the `SCOPE.md` arithmetic (scope dilution +
bitmask overhead correction) rather than a coincidence.

## What deliberately was NOT done at this stage

- No calibration-based saliency (OBD/Wanda/SparseGPT) — not yet covered in
  lecture at the time of this submission; reserved for later weeks.
- No retraining/fine-tuning (IMP-style) — one-shot only, since accuracy
  held up reasonably at this sparsity level without it.
- No attempt at Track 2 (N:M / structured pruning) in this submission —
  unstructured magnitude pruning has no CUDA-speedup story, so it's Track 1
  only by construction.
- Embedding/lm_head and norm weights left untouched — see `SCOPE.md` for
  the reasoning; revisiting this is a natural next step for higher sparsity
  targets in later weeks if 90.32%-of-params scope isn't enough headroom.

---

**Report-writing note**: the Project Spec's report has a strict No-AI
policy (§1.3/§1.7) — this file exists so you have an accurate record of
what was actually tried and why, but the report text itself needs to be
written by you, not copied from here.
