# MLX Backend for Apple Silicon (v3 Turbo)

This fork adds a greenfield **MLX backend** for VieNeu-TTS v3 Turbo that runs the
entire pipeline — language model **and** audio codec — on the Apple GPU. It is not a
patch of the CUDA-oriented PyTorch/MPS path; the inference engine is written directly
against MLX primitives.

Measured on a MacBook **M1** (the slowest Apple Silicon chip), 10,000 characters of
Vietnamese text (~63 chunks, ~9 minutes of audio):

| Configuration | RTF | Speed |
|---|---:|---:|
| ONNX / CPU fp32 (upstream default) | 0.265 | ~3.8x realtime |
| **MLX full pipeline, batch 64** | **0.018** | **~54x realtime** |

RTF = processing time / audio duration. Peak process RAM stays around **0.8 GB**.

---

## Requirements

- macOS on Apple Silicon (M1 or newer). Linux/Windows/CUDA are unaffected — the MLX
  backend is additive and only activates when explicitly selected.
- Python 3.10+
- Dependencies: `mlx>=0.32`, `mlx-lm>=0.32` (installed automatically by the `[mlx]`
  extra on macOS, see below)

## Installation

```bash
git clone https://github.com/thesea2201/VieNeu-TTS.git
cd VieNeu-TTS
git checkout feat/apple-silicon-mlx
pip install -e ".[mlx]"
```

Model weights download from Hugging Face on first use (same artifacts as upstream —
no separate MLX weights are needed; safetensors are loaded directly).

## Quickstart

```python
from vieneu import Vieneu

tts = Vieneu(
    mode="v3turbo",
    backend="mlx",      # <-- the only required change
    device="mps",
    max_batch_size=64,  # important: see "Batch size" below
)

wav = tts.infer("Xin chào, đây là thử nghiệm MLX trên Apple Silicon.", voice="Hải Đăng")

import soundfile as sf
sf.write("out.wav", wav, 48000)
```

`infer` returns a float32 numpy array at 48 kHz. All upstream features work the same:
voice presets, voice cloning from a reference clip, streaming API, batch inference,
babble detection/retry, repetition penalty.

### Batch / long-text inference

```python
wavs = tts.infer_batch(
    ["Câu thứ nhất.", "Câu thứ hai dài hơn một chút."],
    voice="Hải Đăng",
)
```

Long text is chunked automatically exactly as upstream; chunks are grouped into
batches of `max_batch_size` and generated together.

## Configuration reference

| Knob | Where | Default | Notes |
|---|---|---|---|
| `backend` | `Vieneu(...)` | `onnx` | use `"mlx"` |
| `max_batch_size` | `Vieneu(...)` | upstream default | **set 64** on Apple Silicon, see below |
| `dtype` | `Vieneu(...)` | `"float32"` | fp16/bf16 accepted but measured *not faster* — the loop is kernel-launch bound |
| `VIENEU_MLX_CODEC_BACKEND` | env | `mlx` | `onnx` restores the CPU ONNX codec path |
| `VIENEU_MLX_CODEC_DTYPE` | env | `fp16` | codec activations; `fp32` for bit-exact parity (~4e-6 vs PyTorch reference) |
| `VIENEU_MLX_CODEC_WORKERS` / `VIENEU_MLX_CODEC_THREADS` | env | 4 / 2 | only relevant for the ONNX fallback path |

## Why batch size 64 matters

The generation hot loop on Apple GPUs is **kernel-launch bound, not compute bound**:
each acoustic step is ~20 small kernel launches whose cost is nearly independent of
batch size. Therefore throughput scales almost linearly with batch size until the GPU
is saturated. Measured on M1, 10k chars:

| `max_batch_size` | RTF |
|---|---:|
| 16 | ~0.04–0.05 |
| 32 | ~0.029 |
| 64 | **~0.018** |

fp16 weights, `mx.compile`, and other classic GPU optimizations were benchmarked and
do **not** help for the same reason. Memory cost of batch 64 is modest (peak RSS
~0.8 GB on M1 16 GB); larger batches give little extra benefit for typical inputs.

## Architecture notes

```
src/vieneu/_v3_turbo_engine/
├── mlx_model.py     Qwen3-style semantic backbone + acoustic decoder in MLX
├── mlx_runtime.py   batched generation engine (grouped, EOS-aware)
└── mlx_codec.py     MLX port of the MOSS Audio Tokenizer Nano decoder
```

Key design decisions, all validated by measurement:

1. **Device-side acoustic sampling** — top-k/top-p sampling with repetition penalty
   runs on the GPU; no per-frame GPU↔CPU synchronization in the 15-iteration
   acoustic loop.
2. **Batched padded semantic KV cache** — chunks in a group advance together;
   finished rows are evicted exactly.
3. **Codec fully ported to MLX** — 16× LFQ dequant, 4 causal RoPE transformers with
   finite context windows, patch upsampling, stereo deinterleave. fp32 parity vs the
   PyTorch reference is max diff **4.3e-06**.
4. **Exact sliding-window attention** in the codec via query chunking — cost linear
   in sequence length instead of quadratic (dense attention made the codec 16x
   slower at realistic lengths).
5. **Right-padded, length-sorted codec batching** — exact because the decoder is
   fully causal; padded lengths snap to a fixed grid so MLX kernel/mask caches stay
   hot.
6. **Codec decode runs serially after each generation group** — sharing the GPU
   concurrently with the latency-bound generation chain was measured ~3x slower
   end-to-end than either workload alone.
7. **fp16 codec activations** — same speed as fp32 (latency-bound), half the memory;
   waveform diff ~1e-3 (-57 dB), far below the MP3 noise floor.

## Validation

- Deterministic batch output matches sequential generation with waveform correlation ~1.0.
- fp32 codec parity vs the PyTorch reference: max abs diff 4.3e-06 across all stages.
- Padded-batch vs single-row codec decode: max abs diff 1.6e-06.
- 10k-char end-to-end output verified non-degenerate (peak amplitude ~1.05, correct duration).

To re-verify codec parity on your machine:

```bash
VIENEU_MLX_CODEC_DTYPE=fp32 python - <<'PY'
import sys; sys.path.insert(0, "src")
import numpy as np
from vieneu._v3_turbo_engine.mlx_codec import MlxCodecDecoder
dec = MlxCodecDecoder()
codes = np.random.randint(0, 1024, (68, 16))  # (frames, quantizers)
wav = dec.decode(codes)
print("decoded", wav.shape, "peak", float(np.abs(wav).max()))
PY
```

## Known limitations

- First use in a process compiles Metal kernels per shape — the first long job is a
  few seconds slower than steady state.
- `infer_stream` currently yields the final waveform in one chunk (API-compatible
  but not yet true incremental streaming).
- Beyond RTF ~0.018 the remaining bottleneck is per-step kernel-launch count in the
  acoustic loop; further speedup requires custom fused Metal kernels
  (`mx.fast.metal_kernel`) — deliberately left out of scope.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ImportError: mlx` | `pip install -e ".[mlx]"` — the extra only installs on macOS |
| Falls back to ONNX codec | check `VIENEU_MLX_CODEC_BACKEND` is unset or `mlx`; see logs at import |
| First job slow | Metal kernel compilation warm-up; subsequent jobs are fast |
| Memory pressure with huge batches | lower `max_batch_size`; 32 is safe everywhere |

## Integrating into a service

The backend is a drop-in `Vieneu` constructor change. A reference integration
(FastAPI service with job queue, MP3 encoding, per-plan character limits) lives in
the companion project `vie-voice`; the essential pattern is:

```python
tts = Vieneu(mode="v3turbo", backend="mlx", device="mps", max_batch_size=64)
# keep one instance per process; uvicorn workers=1; control concurrency in your job queue
```
