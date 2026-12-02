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


## Result of this implementation round (2026-12-02): NEGATIVE, do not enable

Two-part attention was implemented exactly as designed in
`src/vieneu/_v3_turbo_engine/mlx_model.py`, but it is **opt-in only**
(`VIENEU_MLX_TWO_PART_KV=1`); the default remains the padded fp16 KV cache.

Correctness passed the required protocol:

- temp=0 short input, 3/3 segments: waveform corr ~1.0 vs fp32-KV padded baseline,
  duration ratio 1.0 for both fp32-KV and fp16-KV two-part runs.
- temp=0 medium input, 6/6 segments: waveform corr 0.9999999999999998-1.0,
  duration ratio 1.0 for both fp32-KV and fp16-KV two-part runs.
- Final smoke after making the path opt-in: corr 1.0, duration ratio 1.0.

Performance did **not** reproduce the estimated win:

- 10k chars, batch 64, production fp16 KV, interleaved A/B with 45 s cooling,
  best-of-3 RTF: padded 0.019143 vs two-part 0.019037 (only 0.55% better,
  within thermal/noise). Means were padded 0.019909 vs two-part 0.021313
  (~7% worse). Raw RTFs: padded [0.020835, 0.019143, 0.019749];
  two-part [0.021030, 0.019037, 0.023872].
- Controlled generation-only test (batch 64, prompt rows length 302, fixed 160
  frames, temp=0): steady rounds put semantic time at ~2.40-2.51 s padded vs
  ~3.61-3.71 s two-part over 159 semantic steps (about +7 ms per batch step).
  Total generation was ~6.60-7.30 s padded vs ~8.22-8.46 s two-part.
- Keeping softmax probabilities in fp32 made the fp16 path even worse because
  the following probability×V matmuls became mixed-precision. Casting probs back
  to the cache dtype improved the microbenchmark but did not make the real loop win.
- RSS stayed flat across the six interleaved 10k jobs: end RSS roughly
  0.343-0.354 GB for every run; steady peaks were ~0.46-0.50 GB.

Interpretation: the isolated copy benchmark overestimates the win at the lengths
used in production (max_len commonly ~450-600, not 1024), while the exact
score-space two-part attention adds many small ops/kernel launches per layer.
The generation loop is host-dispatch/kernel-launch bound, so those extra launches
cost more than the fp16 copy bandwidth saved. Dynamic tail shapes also increase
shape-specialization pressure. This lever should not be pursued further in pure
MLX graph form; the fused Metal cache-write kernel remains the only plausible
zero-copy variant. Acoustic SwiGLU/gate-up fusion was not tested because the
two-part prerequisite failed.


---

## Original hypothesis (now measured negative): eliminate KV cache copies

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

## Remaining alternative: fused Metal cache-write kernel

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
