# Pruning scope decision — Week01 / Track1 / 10% target

## Method
Global one-shot unstructured magnitude pruning, no retraining, no calibration data
(L2: magnitude pruning / Han et al. baseline).

## Parameter-bucket breakdown (Qwen/Qwen3-4B-Instruct-2507, real architecture)

Computed from `model.named_parameters()` on the actual model config (36 layers,
hidden_size=2560, intermediate_size=9728, vocab_size=151936).

| Bucket        | Params        | % of total |
|---------------|---------------|-----------:|
| mlp_linear    | 2,689,597,440 |     66.86% |
| attn_linear   |   943,718,400 |     23.46% |
| embed_tokens  |   388,956,160 |      9.67% |
| norm          |       196,096 |      0.00% |
| **TOTAL**     | 4,022,468,096 |    100.00% |

`mlp_linear` = gate_proj/up_proj/down_proj across all 36 layers.
`attn_linear` = q_proj/k_proj/v_proj/o_proj across all 36 layers.

## Weight tying finding

`config.tie_word_embeddings = True`, confirmed empirically:
`model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()`
→ **True**.

`embed_tokens` and `lm_head` are the same physical tensor, not two separate ones.
There is no independent "lm_head" bucket to decide about — pruning the embedding
would simultaneously prune the output projection, corrupting every logit the
model produces. This makes excluding it from pruning an easy call, not just a
conservative default.

## Scope decision

**Prune only `attn_linear` + `mlp_linear` (90.32% of total params). Exclude
`embed_tokens`/`lm_head` (tied, 9.67%) and all `norm` weights (0.00%, but
extremely sensitivity-critical per L2/L3 — norms are 1-D gain vectors, pruning
them tends to break the whole downstream layer).**

Rationale:
- embed_tokens/lm_head being tied removes any argument for pruning them at this
  stage — the blast radius (input token representations *and* output logits)
  is too large for a first, simplest baseline.
- norm weights are numerically negligible for memory (0.00% of params) so
  excluding them costs nothing, while including them risks disproportionate
  accuracy damage taught in L2/L3 (OBD/OBS exist specifically because raw
  magnitude misjudges saliency for small-but-critical weights like these).
- attn_linear + mlp_linear are large (90.32%), homogeneous 2-D weight
  matrices — the natural target for the simplest magnitude-threshold approach.

## Sparsity arithmetic: hitting a true 10% total checkpoint-size reduction

Two corrections are needed before "prune 10% of scope" would actually yield
"10% smaller checkpoint":

**(1) Scope dilution.** Only 90.32% of total params are eligible for pruning.
Pruning fraction *s* of the scope removes `s × 0.9032` of total params, not
`s` of total params. Naively "s = 10%" would only yield an ~9.03% total
reduction.

**(2) Sparse-storage overhead.** Zeroing weights in a dense bf16 tensor saves
no memory by itself. To realize an actual reduction, the pruned tensors are
stored as: (a) a 1-bit-per-element bitmask (via `numpy.packbits`) recording
which entries survived, plus (b) only the surviving values, still bf16
(2 bytes each). A bf16 element costs 16 bits; the bitmask costs 1 bit/element
regardless of sparsity, i.e. a fixed **0.0625× overhead** relative to the
original tensor size. (A dense `torch.bool` mask, at 1 byte/element, would cost
0.5× — more than the savings from ~17% sparsity — so it is not used; a
COO index format was also rejected since at low sparsity (~17%) storing a
4-byte index per *surviving* element is far more expensive than a flat
1-bit-per-element mask.)

Solving for the within-scope sparsity `s` that yields exactly a 10% reduction
in total checkpoint bytes, accounting for both effects:

```
excluded_fraction = 1 - 0.90324 = 0.09676   (embed_tokens + norms, untouched)
scope_fraction    = 0.90324                 (attn_linear + mlp_linear)

new_total_bytes/total_bytes
  = excluded_fraction + scope_fraction * [(1 - s) + 0.0625]
  = 0.09676 + 0.90324 * (1.0625 - s)

Set equal to 0.90 (target: 90% of original size, i.e. 10% reduction):

0.09676 + 0.90324 * (1.0625 - s) = 0.90
1.0625 - s = 0.80324 / 0.90324 = 0.88928
s = 0.17322
```

**Target within-scope sparsity: s ≈ 17.32%** (of attn_linear + mlp_linear
parameters, by global magnitude threshold) to achieve a true ~10.0% reduction
in total checkpoint size, after accounting for bitmask storage overhead.

## What "10% compression target" is assumed to mean

Interpreted as: restored/compressed checkpoint is ~90% of the original bf16
checkpoint's size (i.e. a 10% reduction), not "compress down to 10% of
original size." This assumption is not stated explicitly in either the
Project Spec or Guidelines PDF and should be confirmed with the TAs; the
arithmetic above is easy to redo for the opposite interpretation if needed.
