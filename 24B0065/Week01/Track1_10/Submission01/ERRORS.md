# Error log — Week01 / Track1 / 10% submission

Chronological, including setup issues that predate this submission's code but
were part of getting to a working pipeline. Reference material only — do not
paste into the report verbatim (see note in APPROACH.md).

---

### 1. Wrong git remote — clone pointed at the org's shared template, not a private repo
**Symptom**: `git remote -v` on the first clone showed
`origin  git@github.com:skylight-org/efficient_ai_CS6013_2026Fall.git`.
**Cause**: the starter codebase had been cloned directly rather than created via
GitHub's "Use this template" button, so it was still pointing at the shared
course template repo.
**Fix**: created a new private repo via "Use this template," named `CS6013`
(required — see error 6), re-cloned. Confirmed fixed: `origin` now
`git@github.com:rujulaaaa/CS6013.git`.
**Why it mattered**: pushing submission work to the shared template repo would
have exposed it to other students, a direct honor-code violation risk.

### 2. Disconnected directory scaffold
**Symptom**: an empty `CS6013/24B0065/Week01/Track1_10/Submission01/` scaffold
existed as a sibling of the actual starter-code checkout
(`efficient_ai_CS6013_2026Fall/`), not inside it.
**Cause**: scaffold was created before the correct repo situation (error 1) was
sorted out.
**Fix**: consolidated — enrollment folder now lives inside the same repo as
`evaluation/`, `pyproject.toml`, etc., since the required submission URL format
(`github.com/<user>/CS6013/tree/main/<enrollment>/Week.../...`) requires both
to be in one repo.

### 3. Wrong assumed model name
**Symptom**: Project Spec PDF refers informally to "Qwen-3.5-4B," which does
not match any real Hugging Face model id.
**Cause**: the PDF's naming is informal/approximate, not the literal HF id.
**Fix**: found the actual id, `Qwen/Qwen3-4B-Instruct-2507`, hardcoded as
`DEFAULT_MODEL` in `evaluation/common.py` and used throughout
`sample_submission/` and `gptq_submission/` in the starter repo.

### 4. `pip install -e .` — Python version mismatch
**Symptom**:
```
ERROR: Package 'efficient-ai-cs6013' requires a different Python: 3.10.12 not in '>=3.12'
```
**Cause**: system default `python3` is 3.10.12 (Ubuntu 22.04 base); no 3.12+
interpreter, no `pyenv`, no `uv` installed yet.
**Fix**: installed `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`),
used `uv python install 3.12` to fetch a standalone interpreter without
touching system packages or needing `sudo`.

### 5. `.venv/bin/pip` does not exist
**Symptom**: `.venv/bin/pip list` → `No such file or directory`, even though
packages were clearly installed.
**Cause**: `uv venv` does not seed `pip` into the venv by default (uv manages
packages itself).
**Fix**: used `uv pip list --python .venv/bin/python` instead of a direct
`pip` invocation.

### 6. Disk space exhausted on `/home`
**Symptom**: `/home` (`/dev/nvme0n1p7`) at 98% full, only 2.6GB free — a bf16
4B-param model (~8GB) plus a second restored copy would not fit.
**Cause**: unrelated large local directories/caches (`~/.cache` alone was
33GB: 19GB VS Code C++ IntelliSense cache, 6.4GB uv cache, 3GB pip cache,
3GB Chrome cache).
**Fix**: found a second partition (`/`, `nvme0n1p6`, 37GB free) and redirected
`HF_HOME=/var/tmp/rujula_hf_cache` so all model downloads land there instead.
Did not delete any of the user's existing caches — this was a redirect, not a
cleanup.

### 7. Orphaned background process from double-backgrounding
**Symptom**: a background eval command showed `[exited with code 0]`
almost instantly, with no output captured, despite the actual work clearly
not having run yet.
**Cause**: the command was launched with a manual trailing `&` *inside* an
already-backgrounded tool call. The tool's own job tracker captured only the
`echo "started PID $!"` line and considered the job "done"; the real Python
process (`run_eval.py`, PID 7541) kept running fully orphaned/untracked.
**Fix**: verified the process was still alive via `ps aux | grep 7541`, then
attached a proper (non-double-backgrounded) wait loop
(`while kill -0 7541; do sleep 5; done`) to get a real completion signal.
No data was lost, but it cost one extra round trip.

### 8. `eval_submission.py --sparsity` default silently overrides submission code's default
**Symptom**: none yet observed directly — caught by reading the script before
running it.
**Cause**: `evaluation/eval_submission.py` defines `--sparsity` with
`default=0.5` and always passes it through to
`convert_from_hf_checkpoint(..., sparsity=args.sparsity)`. Since the CLI
default is always passed explicitly, it overrides `code.py`'s own
`DEFAULT_SPARSITY = 0.1732` unless `--sparsity 0.1732` is passed on the
command line.
**Fix**: always invoke with `--sparsity 0.1732` explicitly. If missed, the
submission would have pruned ~50% of the scoped weights instead of the
intended ~17.3%, wildly overshooting the 10% memory target.
**Why it's worth flagging**: this is an easy silent-failure trap — the run
would have completed "successfully" with a wrong compression ratio and no
error message.

### 9. `count_total_size()` undercounts a custom sparse checkpoint format
**Symptom**: `eval_submission.py`'s own "compressed state_dict" size report
showed only `778,108,416` params / `1,556,216,832` bytes — much smaller than
the real compressed file.
**Cause**: `count_total_size()` iterates `state_dict.values()` and only counts
entries that are plain `torch.Tensor`. This submission's pruned tensors are
stored as nested dicts (`{"__sparse__": True, "packed_mask": ..., "values":
...}`) to hold the bitmask + values pair, so they're silently skipped by that
aggregate — only the untouched (embed_tokens, norms) passthrough tensors get
counted.
**Fix**: not a bug in the submission — the reliable number is the "on-disk"
byte count (`checkpoint_path.stat().st_size`), which correctly reflects the
real file size regardless of internal structure, and was used for all actual
compression-ratio reporting. Documented here so the discrepancy between the
two printed numbers in `eval_submission.py`'s own output isn't mistaken for a
bug in the pruning logic.

### 10. GPQA Diamond dataset is gated — crashes the harness's built-in validation eval
**Symptom**:
```
datasets.exceptions.DatasetNotFoundError: Dataset 'Idavidrein/gpqa' is a
gated dataset on the Hub. You must be authenticated to access it.
```
raised from `evaluation/evaluate_gpqa.py`'s `load_dataset("Idavidrein/gpqa",
"gpqa_diamond", split="train")`, which crashed
`eval_submission.py`'s step [3/3] (`run_eval.py --benchmarks gpqa mmlu_pro`).
**Cause**: no Hugging Face token configured on this machine at all — confirmed
separately via `huggingface_hub.whoami()` raising
`LocalTokenNotFoundError: Token is required ... no token found.`
GPQA Diamond requires accepting gated-dataset terms and an authenticated
request even to read it.
**Fix applied for this submission**: bypassed by running the math-specific
comparison eval (`evaluate_mmlu_pro.py --categories math`) directly on the
restored checkpoint, which never touches GPQA.
**Still unresolved**: `eval_submission.py`'s default validation flow (as the
TAs' own reproduction path may use it) will fail the same way for anyone
without a token that has accepted GPQA's gated terms. This needs an HF login
(`huggingface-cli login`) with GPQA access granted before that exact script
can run clean end-to-end — flagged for the user to resolve, not something
fixable from the submission code side.

### 11. Full MMLU-Pro math category infeasible in the available time/hardware budget
**Symptom**: n/a — a constraint identified before it caused a failed run.
**Cause**: default `--max-new-tokens 4096` and observed per-example generation
time of 20–90s on the RTX 4060 Laptop (8GB VRAM). MMLU-Pro's `math` category
has 1,351 test questions → projected >24h for a single full run.
**Fix**: deliberately used a fixed 30-question subset (`--limit 30`, same
`--split test --categories math`, no shuffling/seed involved in MMLU-Pro
filtering) for both baseline and pruned evaluation, so the comparison stays
apples-to-apples across weeks even though it isn't the full category.
This is a scope decision, not a bug — documented here and in
`results/baseline.json` / `results/pruned.json` so it's traceable later.
