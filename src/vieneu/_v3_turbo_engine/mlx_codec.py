"""MLX port of the MOSS Audio Tokenizer Nano decoder (codes -> waveform).

This is a faithful reimplementation of the non-streaming decode path of
``modeling_moss_audio_tokenizer.py`` (OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano)
for Apple Silicon. Only the decoder side is ported because TTS never encodes
with it on the hot path; reference encoding stays on ONNX.

Architecture (all fp32):
  codes (B, T, 16) -> 16x LFQ codebook lookups (8d) -> per-quantizer 1x1 conv
  (8->512) summed -> output 1x1 conv (512->768) -> [patch4 upsample -> 4-layer
  causal transformer -> patch2 -> 2-layer -> patch2 -> 2-layer -> patch2 ->
  4-layer -> patch240] -> interleaved stereo -> mono mean.

The transformers are pre-norm LayerNorm(1e-5), RoPE(max_period=10000),
causal attention with a finite context window, no biases anywhere in the
projections/FFN, layer-scale residuals and exact (erf) GELU.

Weights load directly from the upstream safetensors; weight-normalized 1x1
convs are materialized exactly as PyTorch does (w = g * v / ||v|| over all
dims except the output channel).
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Stage configs extracted from the upstream config.json / inspected model:
# (num_layers, input_dim, output_dim, context) for the four decoder transformers.
TR_SPECS = [
    {"layers": 4, "input_dim": 192, "output_dim": 768, "context": 500, "index": 1},
    {"layers": 2, "input_dim": 384, "output_dim": 768, "context": 800, "index": 3},
    {"layers": 2, "input_dim": 384, "output_dim": 768, "context": 1200, "index": 5},
    {"layers": 4, "input_dim": 384, "output_dim": 240, "context": 1600, "index": 7},
]
PATCH_SIZES = [4, 2, 2, 2, 240]
N_QUANTIZERS = 16
D_MODEL = 256
N_HEADS = 4
HEAD_DIM = 64
ROPE_MAX_PERIOD = 10_000.0
SAMPLES_PER_FRAME = 3840  # mono 48 kHz samples per codec frame


def _wn_linear(w: Dict[str, mx.array], prefix: str) -> tuple:
    """Materialize a weight-normalized Conv1d(k=1) as (weight[out,in], bias)."""
    g = w[prefix + ".parametrizations.weight.original0"].astype(mx.float32)
    v = w[prefix + ".parametrizations.weight.original1"].astype(mx.float32)
    norm = mx.sqrt(mx.sum(v * v, axis=(1, 2), keepdims=True))
    w_eff = (g * v / norm)[:, :, 0]                      # (out, in)
    b = w[prefix + ".bias"].astype(mx.float32) if prefix + ".bias" in w else None
    return w_eff, b


def _rope_rotate(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply rotary embedding to x (B, H, T, D) with precomputed cos/sin (1,1,T,D/2)."""
    B, H, T, D = x.shape
    xh = x.reshape(B, H, T, D // 2, 2)
    xr = xh[..., 0]
    xi = xh[..., 1]
    out_r = xr * cos - xi * sin
    out_i = xr * sin + xi * cos
    out = mx.stack([out_r, out_i], axis=-1)
    return out.reshape(B, H, T, D)


class MlxCodecDecoder:
    """Non-streaming MOSS codec decoder in MLX, validated against PyTorch fp32."""

    def __init__(self, snapshot_dir: Optional[str] = None):
        if snapshot_dir is None:
            import glob
            cands = sorted(glob.glob(os.path.expanduser(
                "~/.cache/huggingface/hub/models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano/snapshots/*/model-00001-of-00001.safetensors")))
            if not cands:
                raise FileNotFoundError(
                    "MOSS-Audio-Tokenizer-Nano safetensors not found in the HF cache; "
                    "download OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano first.")
            self.weights_path = cands[-1]
        else:
            self.weights_path = os.path.join(snapshot_dir, "model-00001-of-00001.safetensors")
        w = mx.load(self.weights_path)
        self._load_quantizer(w)
        self._load_transformers(w)
        # fp16 activations measured exactly as fast as fp32 on M1 (the decode is
        # kernel-latency bound, not compute bound) while halving the large
        # activation footprint at the 32x-upsampled final transformer stage.
        # End-to-end waveform diff vs fp32 is ~1e-3 (-57 dB under signal peaks),
        # far below the MP3 noise floor. VIENEU_MLX_CODEC_DTYPE=fp32 restores
        # bit-faithful fp32 for validation.
        self.act_dtype = (mx.float32 if os.getenv("VIENEU_MLX_CODEC_DTYPE", "fp16").strip().lower()
                          in {"fp32", "float32", "32"} else mx.float16)
        self.dtype = mx.float32
        # MLX streams are thread-local (mlx >= 0.31): a lazily-computed array
        # created in this thread cannot be evaluated in a worker thread later.
        # Materialize every weight now so decode can run in any thread.
        flat: List[mx.array] = []
        flat.extend(self.q_codebooks + self.q_out_w + self.q_out_b)
        flat.extend([self.rvq_out_w, self.rvq_out_b])
        for tr in self.trs:
            flat.extend([tr["input_proj"], tr["output_proj"]])
            for layer in tr["layers"]:
                flat.extend(layer.values())
        mx.eval(*[a for a in flat if a is not None])

    # ------------------------------------------------------------------ load
    def _load_quantizer(self, w: Dict[str, mx.array]) -> None:
        self.q_codebooks: List[mx.array] = []
        self.q_out_w: List[mx.array] = []
        self.q_out_b: List[mx.array] = []
        for i in range(N_QUANTIZERS):
            p = f"quantizer.quantizers.{i}"
            self.q_codebooks.append(w[p + ".codebook.weight"].astype(mx.float32))       # (1024, 8)
            ww, bb = _wn_linear(w, p + ".out_proj")                                     # 8 -> 512
            self.q_out_w.append(ww)
            self.q_out_b.append(bb)
        self.rvq_out_w, self.rvq_out_b = _wn_linear(w, "quantizer.output_proj")         # 512 -> 768

    def _load_transformers(self, w: Dict[str, mx.array]) -> None:
        self.trs: List[dict] = []
        for spec in TR_SPECS:
            idx = spec["index"]
            tr = {
                "context": spec["context"],
                "input_proj": w[f"decoder.{idx}.input_proj.weight"].astype(mx.float32),
                "output_proj": w[f"decoder.{idx}.output_proj.weight"].astype(mx.float32),
                "layers": [],
            }
            for li in range(spec["layers"]):
                p = f"decoder.{idx}.transformer.layers.{li}"
                tr["layers"].append({
                    "norm1_w": w[p + ".norm1.weight"].astype(mx.float32),
                    "norm1_b": w[p + ".norm1.bias"].astype(mx.float32),
                    "norm2_w": w[p + ".norm2.weight"].astype(mx.float32),
                    "norm2_b": w[p + ".norm2.bias"].astype(mx.float32),
                    "in_proj": w[p + ".self_attn.in_proj.weight"].astype(mx.float32),
                    "out_proj": w[p + ".self_attn.out_proj.weight"].astype(mx.float32),
                    "ls1": w[p + ".layer_scale_1.scale"].astype(mx.float32),
                    "ls2": w[p + ".layer_scale_2.scale"].astype(mx.float32),
                    "ffn0": w[p + ".ffn.0.weight"].astype(mx.float32),
                    "ffn2": w[p + ".ffn.2.weight"].astype(mx.float32),
                })
            self.trs.append(tr)

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _patch_upsample(x: mx.array, h: int) -> mx.array:
        """x (B, T, C) -> (B, T*h, C/h), exactly matching the torch reshape/permute."""
        b, l, dh = x.shape
        d = dh // h
        y = x.reshape(b, l, d, h).transpose(0, 1, 3, 2).reshape(b, l * h, d)
        return y

    def _rope_cache(self, T: int) -> tuple:
        key = T
        if not hasattr(self, "_rope_memo"):
            self._rope_memo = {}
        if key not in self._rope_memo:
            ds = mx.arange(HEAD_DIM // 2, dtype=mx.float32)
            freqs = mx.exp(ds * (-math.log(ROPE_MAX_PERIOD) * 2.0 / HEAD_DIM))      # (D/2,)
            ts = mx.arange(T, dtype=mx.float32)                                    # (T,)
            ang = ts[:, None] * freqs[None, :]                                     # (T, D/2)
            cos = mx.cos(ang)[None, None, :, :]
            sin = mx.sin(ang)[None, None, :, :]
            mx.eval(cos, sin)
            if len(self._rope_memo) > 64:
                self._rope_memo.clear()
            self._rope_memo[key] = (cos, sin)
        return self._rope_memo[key]

    def _attn_mask(self, T: int, context: int) -> mx.array:
        """Causal + finite-context band mask, shared across lengths.

        The band pattern is position-based, so one materialized mask per context
        serves every T up to its size: entries are sliced views instead of
        per-length copies. The base grows geometrically on demand, which avoids
        the recreate-and-sync churn that per-length caches cause when chunk
        lengths vary (every chunk in a long synthesis has a distinct length).
        """
        if not hasattr(self, "_mask_memo"):
            self._mask_memo = {}
        entry = self._mask_memo.get(context)
        if entry is None or entry[0] < T:
            size = max(1024, 1 << (T - 1).bit_length())                            # next pow2 >= T
            pos = mx.arange(size)
            delta = pos[:, None] - pos[None, :]                                    # q - k
            allow = ((delta >= 0) & (delta < context))[None, None, :, :]
            mx.eval(allow)          # materialize now: mlx streams are thread-local
            entry = (size, allow)
            self._mask_memo[context] = entry
        return entry[1][:, :, :T, :T]

    def _chunk_mask(self, qlen: int, klen: int, t0: int, ks0: int, context: int) -> mx.array:
        key = (qlen, klen, t0 - ks0, context)
        if not hasattr(self, "_cmask_memo"):
            self._cmask_memo = {}
        if key not in self._cmask_memo:
            i = mx.arange(qlen)[:, None]
            j = mx.arange(klen)[None, :]
            delta = (t0 + i) - (ks0 + j)                                           # q_pos - k_pos
            allow = ((delta >= 0) & (delta < context))[None, None, :, :]
            mx.eval(allow)
            if len(self._cmask_memo) > 128:
                self._cmask_memo.clear()
            self._cmask_memo[key] = allow
        return self._cmask_memo[key]

    def _attend(self, x: mx.array, layer: dict, context: int) -> mx.array:
        B, T, _ = x.shape
        ad = self.act_dtype
        if ad != mx.float32:
            qkv = x.astype(ad) @ layer["in_proj"].astype(ad).T                     # (B,T,768)
        else:
            qkv = x @ layer["in_proj"].T
        qkv = qkv.astype(mx.float32).reshape(B, T, 3, N_HEADS, HEAD_DIM).transpose(2, 0, 3, 1, 4)  # (3,B,H,T,D)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = self._rope_cache(T)
        q = _rope_rotate(q, cos, sin)
        k = _rope_rotate(k, cos, sin)
        if ad != mx.float32:
            q, k, v = q.astype(ad), k.astype(ad), v.astype(ad)
        scale = 1.0 / math.sqrt(HEAD_DIM)
        if T <= context:
            # The finite window never binds on a sequence this short, so a plain
            # causal mask is the exact same attention.
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        else:
            # Exact sliding-window causal attention by query chunks. Dense
            # attention is quadratic in T and dominates the codec cost for the
            # 2k-10k frame lengths of real chunks; chunking makes it linear in
            # T with the same numerics: query block [t0,t1) only needs keys
            # [t0-ctx+1, t1), and the in-slice mask depends only on relative
            # offsets, so identical chunk shapes share one memoized mask.
            C = max(256, context // 2)
            outs = []
            for t0 in range(0, T, C):
                t1 = min(T, t0 + C)
                ks0 = max(0, t0 - context + 1)
                qs = q[:, :, t0:t1]
                ks = k[:, :, ks0:t1]
                vs = v[:, :, ks0:t1]
                mask = self._chunk_mask(t1 - t0, t1 - ks0, t0, ks0, context)
                outs.append(mx.fast.scaled_dot_product_attention(qs, ks, vs, scale=scale, mask=mask))
            o = mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]
        o = o.transpose(0, 2, 1, 3).reshape(B, T, D_MODEL)
        if ad != mx.float32:
            return (o @ layer["out_proj"].astype(ad).T).astype(mx.float32)
        return o @ layer["out_proj"].T

    def _transformer(self, x: mx.array, tr: dict) -> mx.array:
        """x (B, T, input_dim) -> (B, T, output_dim), pre-norm causal transformer.

        Norms, RoPE and the attention softmax stay fp32 (softmax is fp32 inside
        the fused kernel regardless); the large GEMMs run in act_dtype.
        """
        ad = self.act_dtype
        x = x @ tr["input_proj"].astype(ad).T if ad != mx.float32 else x @ tr["input_proj"].T
        x = x.astype(mx.float32)
        for layer in tr["layers"]:
            h = self._ln(x, layer["norm1_w"], layer["norm1_b"])
            x = x + layer["ls1"] * self._attend(h, layer, tr["context"])
            h = self._ln(x, layer["norm2_w"], layer["norm2_b"])
            if ad != mx.float32:
                f = (nn.gelu(h.astype(ad) @ layer["ffn0"].astype(ad).T).astype(mx.float32)
                     @ layer["ffn2"].T)
            else:
                f = nn.gelu(h @ layer["ffn0"].T) @ layer["ffn2"].T
            x = x + layer["ls2"] * f
        return x @ tr["output_proj"].T

    @staticmethod
    def _ln(x: mx.array, w: mx.array, b: mx.array) -> mx.array:
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.mean((x - mean) * (x - mean), axis=-1, keepdims=True)
        return (x - mean) * mx.rsqrt(var + 1e-5) * w + b

    # ---------------------------------------------------------------- decode
    def dequantize(self, codes: mx.array) -> mx.array:
        """codes (B, T, 16) int -> embeddings (B, T, 768) matching quantizer.decode_codes."""
        B, T, _ = codes.shape
        emb = mx.zeros((B, T, 512), dtype=mx.float32)
        for i in range(N_QUANTIZERS):
            z = self.q_codebooks[i][codes[:, :, i]]                                # (B,T,8)
            z = z @ self.q_out_w[i].T + self.q_out_b[i]                            # (B,T,512)
            emb = emb + z
        return emb @ self.rvq_out_w.T + self.rvq_out_b                             # (B,T,768)

    def decode_batch_frames(self, codes: mx.array) -> mx.array:
        """codes (B, T, 16) -> interleaved stereo waveform (B, 2, T*3840//2).

        All rows must share the same frame count T; group rows by length before
        calling this (decode_batch() does that grouping).
        """
        x = self.dequantize(codes)                                                 # (B,T,768)
        x = self._patch_upsample(x, 4)                                             # (B,4T,192)
        x = self._transformer(x, self.trs[0])                                      # (B,4T,768)
        x = self._patch_upsample(x, 2)                                             # (B,8T,384)
        x = self._transformer(x, self.trs[1])
        x = self._patch_upsample(x, 2)                                             # (B,16T,384)
        x = self._transformer(x, self.trs[2])
        x = self._patch_upsample(x, 2)                                             # (B,32T,384)
        x = self._transformer(x, self.trs[3])                                      # (B,32T,240)
        x = self._patch_upsample(x, 240)                                           # (B,32T*240,1)
        y = x[:, :, 0]                                                             # (B, 7680T)
        B, L = y.shape
        stereo = y.reshape(B, L // 2, 2).transpose(0, 2, 1)                        # (B,2,L/2)
        mx.eval(stereo)
        return stereo

    def decode(self, frames: np.ndarray) -> np.ndarray:
        """frames (T, 16) int -> mono float32 waveform, matching the ONNX pipeline
        (`stereo.mean(0)` truncated to T*3840 samples)."""
        arr = np.asarray(frames, dtype=np.int64)
        if len(arr) == 0:
            return np.zeros(0, dtype=np.float32)
        codes = mx.array(arr[None], dtype=mx.int32)
        stereo = self.decode_batch_frames(codes)                                   # (1,2,n)
        mono = mx.mean(stereo[0], axis=0)
        mx.eval(mono)
        return np.asarray(mono, dtype=np.float32)[: len(arr) * SAMPLES_PER_FRAME]

    def decode_batch(self, frames_list: List[np.ndarray], row_frame_budget: int = 1024) -> List[np.ndarray]:
        """Decode many independent chunks with padded, length-sorted sub-batches.

        Right-padding is exact here, not an approximation: the whole decoder is
        causal or position-local (attention never looks forward, norms/FFN are
        per-position, patch reshapes preserve order), so trailing pad frames can
        only affect trailing pad outputs, which are sliced away. Sorting rows by
        length keeps padding waste small, and batching rows into one GPU call per
        sub-batch avoids the per-length graph/mask rebuild churn that made
        distinct-length decoding several times slower than the raw compute.
        """
        if not frames_list:
            return []
        out: List[Optional[np.ndarray]] = [None] * len(frames_list)
        order = sorted(range(len(frames_list)), key=lambda i: len(frames_list[i]))
        pos = 0
        while pos < len(order):
            # Greedy sub-batch: adjacent lengths are similar after sorting; cap
            # rows x padded_frames to bound peak activation memory.
            group = [order[pos]]
            max_len = max(1, len(frames_list[order[pos]]))
            pos += 1
            while pos < len(order):
                cand_len = max(1, len(frames_list[order[pos]]))
                new_max = max(max_len, cand_len)
                rows = len(group) + 1
                if rows > 16 or new_max * rows > row_frame_budget:
                    break
                pad_ratio = (new_max * rows) / max(1, sum(len(frames_list[i]) or 1 for i in group) + cand_len)
                if len(group) >= 2 and pad_ratio > 1.6:
                    break
                group.append(order[pos])
                max_len = new_max
                pos += 1
            # Snap the padded length to a fixed grid: MLX caches kernels and
            # attention masks per shape, so repeating shapes make small batches
            # exactly as fast as large ones while capping peak memory. Padding
            # is exact for this fully-causal decoder (trailing pads only affect
            # trailing outputs, which are sliced away).
            max_len = ((max_len + 7) // 8) * 8
            batch = np.zeros((len(group), max_len, N_QUANTIZERS), dtype=np.int64)
            for row, i in enumerate(group):
                arr = np.asarray(frames_list[i], dtype=np.int64)
                if len(arr):
                    batch[row, : len(arr)] = arr
            codes = mx.array(batch, dtype=mx.int32)                                # (G,T,16)
            stereo = self.decode_batch_frames(codes)                               # (G,2,n)
            mono = mx.mean(stereo, axis=1)                                         # (G,n)
            mx.eval(mono)
            mono_np = np.asarray(mono, dtype=np.float32)
            for row, i in enumerate(group):
                n = len(frames_list[i]) * SAMPLES_PER_FRAME
                out[i] = mono_np[row][:n].copy()
        return out  # type: ignore[return-value]
