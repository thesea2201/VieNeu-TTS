# Next MLX optimizations — implementation brief

Context: RTF ~0.018 on M1 (batch 64, fp16 KV cache). Bottleneck analysis validated
by measurement; everything needed to continue without re-surveying is here.

## Measured facts (M1, batch 64)

- Per frame wall time split: semantic step ~50%, acoustic 16-slot loop ~50%.
- `put_along_axis` into the padded KV cache copies the whole tensor: ~0.5 ms at
  L=256, ~1.1 ms at L=1024 (bandwidth bound, 35-60 GB/s). 24 copies per semantic
  step (k+v × 12 layers) — the single largest structural cost.
- Kernel dispatch floor ~14 us/launch; concurrency across streams does NOT help
  (host dispatch serializes; measured 1.19x inflation, zero overlap).
- fp16 KV cache shipped: temp-0 output corr 1.0000 vs fp32. fp16 backbone compute
  is dead (slower + numerically broken). mx.compile: no gain. Speculative acoustic
  decoding with previous-frame drafts: dead (acceptance ~0.1%).
- Thermal throttling makes back-to-back benchmarks unreliable on this machine —
  always interleave A/B and cool between rounds.

## Highest-value remaining lever: eliminate KV cache copies

Two-part attention, exact math, no custom kernels needed:

1. Split cache into immutable PROMPT prefix (written once at prefill, never
   copied) + generated tail (small concat-copy per step, cost O(tail) not
   O(max_len)).
2. Attention per step: `s1 = q @ K_prefix.T`, `s2 = q @ K_tail.T` (two reads, no
   copies of the constant prefix), concat scores (cheap), single softmax, split
   probs, `out = p1 @ V_prefix + p2 @ V_tail`. Bit-exact same result as sdpa over
   the full cache with the existing padding mask — validate at temp 0 corr ~1.0.
3. Expected saving: prefix is ~150-250 positions of a ~300-450 max_len cache;
   eliminates most of the ~10-15 ms/frame copy cost. Extra kernel launches
   (~10/layer) cost ~1-2 ms — net win estimated 20-35% of generation time.

Implementation sites: `make_batched_semantic_cache`, `decode_step_batched`,
`subset_batched_semantic_cache` in `src/vieneu/_v3_turbo_engine/mlx_model.py`.

## Alternative/additional: fused Metal cache-write kernel

`mx.fast.metal_kernel` can mutate a preallocated cache buffer in place (write
k/v at position t without copying). Breaks MLX immutability contract but works
if the buffer is never aliased — validated pattern in some MLX forks. Combine
with sdpa over the padded cache (already implemented). Higher risk, bigger win
(zero copies at all). Prototype on one layer first; validate bitwise vs fp32.

## Second lever: acoustic loop kernel-count reduction

15 sequential single-slot steps x ~20 kernels. Fuse SwiGLU (silu*mul) and fold
position-emb add into embedding gather where possible; combine ff_gate+ff_up
into one GEMM (weights concatenated offline). Modest ~15-25% of acoustic time.

## Validation protocol (required before shipping)

- temp=0 deterministic short+medium inputs: corr vs fp32-KV baseline >= 0.999
  per segment; duration ratio ~1.0.
- 10k-char end-to-end RTF, machine cool, best-of-3.
- RSS across 6 repeated jobs stays flat (mx.clear_cache already shipped).
