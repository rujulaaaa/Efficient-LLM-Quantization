# Technical log — CS6013 Efficient AI, Week01 Track1 (10% target)

Working reference document for everything done to get from an empty
directory to a submitted Week01/Track1/10% entry. Not the graded report —
see the note at the bottom.

## 1. Environment & tooling setup

- Course requires Python >=3.12; system default was 3.10.12 with no
  `pyenv`/`uv` installed and no 3.12+ package available via `apt` without
  adding a PPA.
- Installed `uv` (no `sudo`, self-contained under the user account), used
  `uv python install 3.12` to get a standalone interpreter, then
  `uv venv --python 3.12 .venv` for the project virtualenv.
- `/home` partition was 98% full (2.6GB free) — not enough for an ~8GB
  model download plus a second restored copy. Found a second partition
  (`/`, 37GB free) and set `HF_HOME=/var/tmp/rujula_hf_cache` so all model
  downloads land there instead, without touching any existing unrelated
  caches (chrome/vscode/pip/uv caches were left alone).
- Verified GPU visibility: `torch 2.13.0+cu130`, `torch.cuda.is_available()
  == True`, device = RTX 4060 Laptop GPU (8GB VRAM).

## 2. Repository setup

- Starter codebase (`evaluation/`, `pyproject.toml`, `sample_submission/`,
  `gptq_submission/`) was originally cloned directly from the shared course
  org template (`skylight-org/efficient_ai_CS6013_2026Fall`) rather than
  created via "Use this template." Fixed by creating a private repo through
  GitHub's template button, named `CS6013` (required — the submission URL
  format `github.com/<user>/CS6013/tree/main/...` bakes the repo name in).
  Confirmed via `git remote -v` → `git@github.com:rujulaaaa/CS6013.git`.
- Added a `.gitignore` (caches, venvs, `__pycache__`, raw scratch eval
  JSONs under `evaluation/results/`) before doing anything that would
  generate large or noisy artifacts.
- Enrollment/week/track/submission folder created inside this repo (not as
  a separate standalone directory) at
  `24B0065/Week01/Track1_10/Submission01/`, per the required path format.

## 3. Model identification

Project Spec PDF refers informally to "Qwen-3.5-4B" — not a real HF id.
Cross-checked against the starter repo's `evaluation/common.py::DEFAULT_MODEL`
and confirmed the actual model is **`Qwen/Qwen3-4B-Instruct-2507`**
(4,022,468,096 params, 36 layers, hidden_size 2560, vocab 151,936,
`tie_word_embeddings=True`).

## 4. Pruning scope decision (full detail in `Submission01/SCOPE.md`)

Computed real parameter-bucket percentages from the model architecture
(via `AutoModelForCausalLM.from_config`, no full-weight download needed for
this step):

| Bucket | % of total params |
|---|---:|
| MLP linears (gate/up/down_proj) | 66.86% |
| Attention linears (q/k/v/o_proj) | 23.46% |
| embed_tokens / lm_head (tied — confirmed via `data_ptr()` equality) | 9.67% |
| Norms | ~0.00% |

**Decision**: prune only attention+MLP linears (90.32% of params). Excluded
the tied embedding/lm_head (too large a blast radius — corrupts both input
representations and output logits) and norms (negligible size, but
disproportionately damaging to prune by raw magnitude).

## 5. Pruning method

Global one-shot **unstructured magnitude pruning** — the simplest technique
from the course material covered to date (magnitude thresholding baseline,
before OBD/OBS add sensitivity-awareness or IMP adds retraining).

Two scale-specific problems solved beyond the textbook idea:
- **Threshold search at ~3.6B pooled elements**: sorting/`torch.quantile`
  isn't feasible at this size. Implemented a binary search directly over
  the threshold value, counting elements below each candidate threshold
  per-tensor (cheap, no sort). Unit-tested to <0.01% error on synthetic
  tensors before running on the real model.
- **Realizing an actual memory reduction**: zeroing weights alone saves
  nothing. Implemented a 1-bit-per-element keep-mask (`numpy.packbits`) +
  surviving bf16 values as the storage format — worked out why this beats
  a `torch.bool` mask (1 byte/element — more overhead than the pruning
  saves) or COO indices (worse than the bitmask below ~75% sparsity) at
  the ~17% sparsity level actually used here.

**Target arithmetic**: since only 90.32% of params are prunable, and the
bitmask itself costs ~6.25% overhead on pruned tensors, hitting a true 10%
*total* checkpoint reduction requires ≈**17.32%** sparsity within the
prunable scope (full derivation in `SCOPE.md`).

## 6. Implementation

`Submission01/code.py` — `convert_from_hf_checkpoint` (load bf16 on CPU,
binary-search the global threshold over scoped tensors, pack pruned
tensors as bitmask+values, leave excluded tensors untouched, `torch.save`)
and `convert_to_hf_checkpoint` (unpack, reassemble `state_dict`, load into
a fresh model instance, `save_pretrained` in bf16). These are the two
functions the evaluation harness and the TAs' reproduction step call
directly by name.

## 7. Evaluation methodology

Real leaderboard eval set is hidden (per Project Spec), so a proxy was
built: MMLU-Pro's `math` category. Full category (1,351 questions) was
infeasible at observed 20-90s/example generation time (>24h projected), so
a **fixed 30-question subset** (`--split test --categories math --limit
30`) was used for both baseline and pruned model, keeping the comparison
valid without needing the full set.

`evaluation/eval_submission.py` (the TAs' own reproduction script) was also
run directly to independently confirm `code.py` works end-to-end and to
get on-disk checkpoint sizes from a script outside our own accounting.
Caught a real trap here: its `--sparsity` CLI flag defaults to 0.5 and
silently overrides `code.py`'s intended 0.1732 unless passed explicitly.

## 8. Results

| | Size | Math accuracy (fixed 30-question subset) |
|---|---|---|
| Baseline (unmodified) | 8,044,982,000 bytes (7.49 GiB) | 93.33% (28/30) |
| Pruned (this submission) | 7,232,739,423 bytes (6.74 GiB) | 90.00% (27/30) |
| Change | **−10.10%** (target −10.00%) | −3.33pp (1 more wrong / 30) |

Achieved compression landed within 0.1pp of target, validating the
scope-dilution + bitmask-overhead arithmetic in `SCOPE.md`.

## 9. Errors encountered

Full chronological list with symptom/cause/fix for all 11 issues (wrong
git remote, Python version mismatch, disk exhaustion, orphaned background
process, the `--sparsity` default trap, the GPQA gated-dataset auth
failure, etc.) is in `Submission01/ERRORS.md` — not duplicated here to
avoid drift between the two documents.

## 10. Submission process

- **GitHub**: repo `rujulaaaa/CS6013` (private, created via template).
  Files staged via `git add` on the 6 real submission files (code.py,
  SCOPE.md, ERRORS.md, APPROACH.md, results/baseline.json,
  results/pruned.json) — `__pycache__` correctly excluded by `.gitignore`.
  Commit/push not yet done as of this log.
- **Hugging Face**: pushed the *compressed* checkpoint
  (`/var/tmp/eval_submission_work/compressed.pt`, the actual artifact
  `code.py`'s `convert_from_hf_checkpoint` produces) to
  `rujulaaaa/24B0065-Week01-Track1-10-Submission01` (private), commit
  `173477f8b09adce61259e7f6885cea83b44b0ee`. Done.
- **Still open**: honor code signature + submitting both URLs through the
  TAs' form; confirming with TAs whether "10% target" means what was
  assumed, whether HF should host the compressed or restored artifact, and
  whether MMLU-Pro `math` is an acceptable proxy for the stated "math
  domain" eval.

---

**Note**: this is a working technical log for personal reference and
repo documentation (covered by the course's Any-AI policy for code/repo
artifacts). The submitted PDF report is a separate, required deliverable
that must be written independently — the No-AI policy applies there, not
here.
