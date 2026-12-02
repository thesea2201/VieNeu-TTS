"""Apple Silicon MLX implementation of the VieNeu v3 Turbo LM.

This module intentionally does not use PyTorch.  It reproduces the custom
VieNeu topology (Qwen3-style semantic backbone + cached 17-slot acoustic
decoder) with MLX arrays and the official MLX LM cache/attention primitives.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

try:
    from mlx_lm.models.cache import KVCache
    from mlx_lm.models.qwen3 import ModelArgs as Qwen3ModelArgs
    from mlx_lm.models.qwen3 import Qwen3Model
except Exception as exc:  # pragma: no cover - exercised only without mlx-lm
    raise ImportError(
        "The MLX v3 Turbo backend requires `mlx` and `mlx-lm` on macOS/Apple Silicon."
    ) from exc


class AcousticAttention(nn.Module):
    """Multi-head self attention for the slot-position acoustic decoder."""

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        inner = num_heads * head_dim
        self.qkv = nn.Linear(hidden_size, 3 * inner, bias=False)
        self.o_proj = nn.Linear(inner, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps)

    def __call__(self, x: mx.array, mask=None, cache: Optional[KVCache] = None) -> mx.array:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        queries = qkv[:, :, 0]
        keys = qkv[:, :, 1]
        values = qkv[:, :, 2]

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        out = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1)
        return self.o_proj(out)


class AcousticDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, head_dim: int,
                 intermediate_size: int, eps: float):
        super().__init__()
        self.attn = AcousticAttention(hidden_size, num_heads, head_dim, eps)
        self.ff_gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.ff_up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.ff_down = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.norm1 = nn.RMSNorm(hidden_size, eps=eps)
        self.norm2 = nn.RMSNorm(hidden_size, eps=eps)

    def __call__(self, x: mx.array, mask=None, cache: Optional[KVCache] = None) -> mx.array:
        x = x + self.attn(self.norm1(x), mask=mask, cache=cache)
        h = self.norm2(x)
        x = x + self.ff_down(nn.silu(self.ff_gate(h)) * self.ff_up(h))
        return x


class AcousticDecoder(nn.Module):
    """Cached acoustic transformer. Unlike the semantic backbone it uses a
    learned embedding for the 17 logical positions/slots rather than RoPE."""

    def __init__(self, hidden_size: int, num_layers: int, num_heads: int, head_dim: int,
                 intermediate_size: int, eps: float, n_slots: int = 17):
        super().__init__()
        self.layers = [
            AcousticDecoderLayer(hidden_size, num_heads, head_dim, intermediate_size, eps)
            for _ in range(num_layers)
        ]
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.slot_pos_emb = nn.Embedding(n_slots, hidden_size)

    def __call__(self, token_emb: mx.array, positions: Sequence[int], cache: List[KVCache]) -> mx.array:
        pos = mx.array(list(positions), dtype=mx.int32)
        x = token_emb + self.slot_pos_emb(pos)[None, :, :]
        mask = "causal" if x.shape[1] > 1 else None
        for layer, layer_cache in zip(self.layers, cache):
            x = layer(x, mask=mask, cache=layer_cache)
        return self.norm(x)


class VieNeuV3TurboMLX(nn.Module):
    """Torch-free VieNeu v3 Turbo language model in MLX.

    The module tree deliberately mirrors the upstream safetensors key names so
    the original BF16 checkpoint can be loaded without manual tensor surgery.
    The text and audio LM heads are tied to their embedding tables, exactly as
    in upstream (which is why those head weights are absent from the file).
    """

    def __init__(self, config: Dict, dtype=mx.float32):
        super().__init__()
        self.config = dict(config)
        self.dtype = dtype

        self.hidden_size = int(config["hidden_size"])
        self.n_vq = int(config["n_vq"])
        self.audio_vocab_size = int(config["audio_vocab_size"])
        self.text_vocab_size = int(config["text_vocab_size"])
        self.audio_pad_token_id = int(config["audio_pad_token_id"])
        self.speech_generation_start_token_id = int(config["speech_generation_start_token_id"])
        self.speech_generation_end_token_id = int(config.get("speech_generation_end_token_id", 6))
        self.eos_token_id = int(config.get("eos_token_id", 2))
        self.default_style_token_id = int(config.get("default_style_token_id", 16))
        self.text_prompt_start_token_id = int(config.get("text_prompt_start_token_id", 3))
        self.text_prompt_end_token_id = int(config.get("text_prompt_end_token_id", 4))
        self.audio_ref_slot_token_id = int(config.get("audio_ref_slot_token_id", 7))
        self.num_hidden_layers = int(config["num_hidden_layers"])
        self.local_num_hidden_layers = int(config.get("local_num_hidden_layers", 1))

        eps = float(config.get("rms_norm_eps", 1e-6))
        self.text_embeddings = nn.Embedding(self.text_vocab_size, self.hidden_size)
        self.audio_embeddings = [
            nn.Embedding(self.audio_vocab_size, self.hidden_size)
            for _ in range(self.n_vq)
        ]

        qargs = Qwen3ModelArgs(
            model_type="qwen3",
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            intermediate_size=int(config["intermediate_size"]),
            num_attention_heads=int(config["num_attention_heads"]),
            rms_norm_eps=eps,
            vocab_size=self.text_vocab_size,
            num_key_value_heads=int(config["num_key_value_heads"]),
            max_position_embeddings=int(config.get("max_position_embeddings", 1024)),
            head_dim=int(config.get("head_dim", 64)),
            tie_word_embeddings=False,
            rope_theta=float(config.get("rope_theta", 10000.0)),
        )
        self.semantic_backbone = Qwen3Model(qargs)
        # Upstream ties the prompt token table to the input embedding table.
        self.semantic_backbone.embed_tokens = self.text_embeddings

        local_heads = int(config["local_num_attention_heads"])
        local_head_dim = self.hidden_size // local_heads
        self.acoustic_decoder = AcousticDecoder(
            hidden_size=self.hidden_size,
            num_layers=self.local_num_hidden_layers,
            num_heads=local_heads,
            head_dim=local_head_dim,
            intermediate_size=int(config["local_intermediate_size"]),
            eps=eps,
            n_slots=self.n_vq + 1,
        )

        speaker_dim = int(config.get("speaker_embedding_dim", 192))
        self.xvec_proj = [nn.Linear(speaker_dim, self.hidden_size, bias=True), nn.LayerNorm(self.hidden_size)]

    # ── weight loading ───────────────────────────────────────────────────────
    @classmethod
    def from_pretrained(cls, model_dir: os.PathLike | str, dtype=mx.float32) -> "VieNeuV3TurboMLX":
        import json

        model_dir = Path(model_dir)
        with open(model_dir / "config.json", "r", encoding="utf-8") as f:
            config = json.load(f)
        model = cls(config, dtype=dtype)
        weights = mx.load(str(model_dir / "model.safetensors"))
        if dtype is not None:
            weights = {k: v.astype(dtype) for k, v in weights.items()}
        model.load_weights(list(weights.items()), strict=False)
        mx.eval(model.parameters())
        # Sampling is inherently host-serialized (each sampled code selects the
        # next embedding), so keep fp32 CPU copies of the small tied head tables.
        # Computing these tiny logits in numpy avoids 16 extra GPU matmul
        # dispatches and a full-vocab device→host copy per frame.
        model._audio_emb_np = [np.asarray(emb.weight.astype(mx.float32)) for emb in model.audio_embeddings]
        model._text_emb_np = np.asarray(model.text_embeddings.weight.astype(mx.float32))
        return model

    # ── prompt / input construction ──────────────────────────────────────────
    def speaker_anchor(self, speaker_emb) -> mx.array:
        emb = mx.asarray(speaker_emb, dtype=self.dtype)
        if emb.ndim == 1:
            emb = emb[None, :]
        return self.xvec_proj[1](self.xvec_proj[0](emb))[0]

    def build_inputs_embeds(self, rows: np.ndarray, speaker_anchor: Optional[mx.array]) -> mx.array:
        """MLX equivalent of upstream ``_build_inputs_embeds``.

        ``rows`` is a numpy integer array ``(T, n_vq + 1)`` in the same packed
        row format used by the ONNX lite engine: column 0 is the text token and
        columns 1..16 are audio codes (or ``audio_pad_token_id``).
        """
        ids = mx.asarray(np.asarray(rows, dtype=np.int32), dtype=mx.int32)[None, :, :]
        embeds = self.text_embeddings(ids[:, :, 0])
        for ch in range(self.n_vq):
            code_ids = ids[:, :, ch + 1]
            valid = code_ids != self.audio_pad_token_id
            safe_ids = mx.where(valid, code_ids, mx.zeros_like(code_ids))
            embeds = embeds + self.audio_embeddings[ch](safe_ids) * valid[:, :, None].astype(self.dtype)
        if speaker_anchor is not None:
            embeds = embeds + speaker_anchor[None, None, :].astype(self.dtype)
        return embeds.astype(self.dtype)

    # ── semantic backbone ────────────────────────────────────────────────────
    def make_semantic_cache(self) -> List[KVCache]:
        return [KVCache() for _ in range(self.num_hidden_layers)]

    def prefill(self, inputs_embeds: mx.array) -> Tuple[mx.array, List[KVCache]]:
        cache = self.make_semantic_cache()
        hidden = self.semantic_backbone(None, cache=cache, input_embeddings=inputs_embeds)
        mx.eval(hidden)
        return hidden[:, -1], cache

    def decode_step(self, input_embeds: mx.array, cache: List[KVCache]) -> mx.array:
        hidden = self.semantic_backbone(None, cache=cache, input_embeddings=input_embeds)
        mx.eval(hidden)
        return hidden[:, -1]


    # ── batched semantic decode (one token per sequence) ─────────────────────
    def make_batched_semantic_cache(self, caches: List[List[KVCache]], max_len: int) -> Dict:
        """Pack per-sequence semantic KV caches for batched one-token decode.

        The default layout is the padded full cache. An opt-in two-part layout
        (immutable prompt prefix plus a generated tail, combined in attention
        score space) is available via VIENEU_MLX_TWO_PART_KV=1; end-to-end
        measurement on M1 did not beat the padded full-cache layout.
        """
        batch = len(caches)
        lengths = np.array([caches[b][0].offset for b in range(batch)], dtype=np.int32)
        packed_layers = []
        n_kv = int(self.config["num_key_value_heads"])
        head_dim = int(self.config.get("head_dim", 64))
        # KV cache is kept in fp16 regardless of the compute dtype: every decode
        # step rewrites the padded cache through a full-tensor copy whose cost is
        # pure memory bandwidth, so halving the bytes halves the dominant
        # per-step cost. fp16 caches are standard practice (llama.cpp default);
        # attention reads cast back to the compute dtype inside the same fused
        # kernel pipeline. VIENEU_MLX_KV_FP32 restores fp32 for validation.
        import os as _os
        kv_dtype = self.dtype if _os.getenv("VIENEU_MLX_KV_FP32") else mx.float16
        two_part = _os.getenv("VIENEU_MLX_TWO_PART_KV", "0").strip().lower() not in {"0", "false", "off", "no"}

        if two_part:
            prefix_len = int(lengths.max()) if batch else 0
            prefix_positions = mx.arange(prefix_len, dtype=mx.int32)
            lengths_mx = mx.array(lengths, dtype=mx.int32)
            if batch and int(lengths.min()) == prefix_len:
                prefix_mask = None
            else:
                prefix_valid = prefix_positions[None, :] < lengths_mx[:, None]
                mask_shape = (batch, 1, 1, 1, prefix_len)
                prefix_mask = mx.where(
                    prefix_valid.reshape(batch, 1, 1, 1, prefix_len),
                    mx.zeros(mask_shape, dtype=kv_dtype),
                    mx.full(mask_shape, -1.0e9, dtype=kv_dtype),
                )
            for layer_idx in range(self.num_hidden_layers):
                k_prefix = mx.zeros((batch, n_kv, prefix_len, head_dim), dtype=kv_dtype)
                v_prefix = mx.zeros((batch, n_kv, prefix_len, head_dim), dtype=kv_dtype)
                for b in range(batch):
                    keys, values = caches[b][layer_idx].keys_and_values()
                    t = int(keys.shape[2])
                    k_prefix[b:b + 1, :, :t, :] = keys.astype(kv_dtype)
                    v_prefix[b:b + 1, :, :t, :] = values.astype(kv_dtype)
                packed_layers.append({
                    "k_prefix": k_prefix, "v_prefix": v_prefix,
                    "k_tail": None, "v_tail": None,
                })
            return {
                "layers": packed_layers,
                "positions": lengths_mx,
                "prefix_lengths": lengths_mx,
                "prefix_mask": prefix_mask,
                "max_len": int(max_len),
            }

        for layer_idx in range(self.num_hidden_layers):
            k = mx.zeros((batch, n_kv, int(max_len), head_dim), dtype=kv_dtype)
            v = mx.zeros((batch, n_kv, int(max_len), head_dim), dtype=kv_dtype)
            for b in range(batch):
                keys, values = caches[b][layer_idx].keys_and_values()
                t = int(keys.shape[2])
                k[b:b + 1, :, :t, :] = keys.astype(k.dtype)
                v[b:b + 1, :, :t, :] = values.astype(v.dtype)
            packed_layers.append({"k": k, "v": v})
        return {"layers": packed_layers, "positions": mx.array(lengths, dtype=mx.int32), "max_len": int(max_len)}


    @staticmethod
    def subset_batched_semantic_cache(state: Dict, indices: List[int]) -> Dict:
        """Select active rows from a packed semantic cache."""
        idx = mx.array(indices, dtype=mx.int32)
        layers = []
        for layer in state["layers"]:
            layers.append({
                name: (None if value is None else value[idx])
                for name, value in layer.items()
            })
        out = {
            "layers": layers,
            "positions": state["positions"][idx],
            "max_len": state["max_len"],
        }
        for name in ("prefix_lengths", "prefix_mask"):
            if name in state:
                out[name] = None if state[name] is None else state[name][idx]
        return out

    @staticmethod
    def _append_two_part_kv(packed: Dict, keys: mx.array, values: mx.array) -> None:
        dtype = packed["k_prefix"].dtype
        keys = keys.astype(dtype)
        values = values.astype(dtype)
        if packed["k_tail"] is None:
            packed["k_tail"] = keys
            packed["v_tail"] = values
        else:
            packed["k_tail"] = mx.concatenate([packed["k_tail"], keys], axis=2)
            packed["v_tail"] = mx.concatenate([packed["v_tail"], values], axis=2)

    @staticmethod
    def _two_part_attention(attn, queries: mx.array, packed: Dict, prefix_mask: mx.array) -> mx.array:
        k_prefix = packed["k_prefix"]
        v_prefix = packed["v_prefix"]
        k_tail = packed["k_tail"]
        v_tail = packed["v_tail"]
        cache_dtype = k_prefix.dtype
        q = queries.astype(cache_dtype) if queries.dtype != cache_dtype else queries
        batch, n_heads, _, head_dim = q.shape
        n_kv = k_prefix.shape[1]
        group = n_heads // n_kv
        qg = q.reshape(batch, n_kv, group, 1, head_dim)

        s_prefix = (qg @ k_prefix.transpose(0, 1, 3, 2)[:, :, None, :, :]) * attn.scale
        if prefix_mask is not None:
            s_prefix = s_prefix + prefix_mask
        s_tail = (qg @ k_tail.transpose(0, 1, 3, 2)[:, :, None, :, :]) * attn.scale
        scores = mx.concatenate([s_prefix, s_tail], axis=-1)
        probs = mx.softmax(scores.astype(mx.float32), axis=-1)
        if probs.dtype != cache_dtype:
            probs = probs.astype(cache_dtype)

        prefix_len = int(k_prefix.shape[2])
        out = probs[..., :prefix_len] @ v_prefix[:, :, None, :, :]
        out = out + probs[..., prefix_len:] @ v_tail[:, :, None, :, :]
        out = out.reshape(batch, n_heads, 1, head_dim)
        return out.astype(queries.dtype) if out.dtype != queries.dtype else out

    def decode_step_batched(self, input_embeds: mx.array, state: Dict) -> mx.array:
        """One semantic decode token for a batch of sequences.

        This reproduces the Qwen3 layer math over either the two-part cache or
        the legacy padded cache. Batching amortizes the large projection/MLP
        kernel launches across chunks even when their prompt lengths differ.
        """
        x = input_embeds.astype(self.dtype)
        batch, seq_len, _ = x.shape
        if seq_len != 1:
            raise ValueError("decode_step_batched expects one token per sequence")
        positions = state["positions"]
        max_len = int(state["max_len"])
        two_part = "prefix_mask" in state
        attn_bias = None
        if not two_part:
            cache_positions = mx.arange(max_len, dtype=mx.int32)
            # Valid cache slots are 0..position inclusive: the current token is
            # inserted at exactly its zero-based sequence position before attention.
            valid = cache_positions[None, :] <= positions[:, None]              # (B, Lmax)
            attn_bias = mx.where(valid, mx.zeros_like(valid, dtype=self.dtype),
                                 mx.full_like(valid, -1.0e9, dtype=self.dtype))[:, None, None, :]

        fused = getattr(self, "_fused_decode_weights", None)
        # Fused qkv/gate-up GEMMs measured no faster on M1 (the skinny single-token
        # GEMM shape dominates, not launch count), so fusion is opt-in for
        # experimentation only.
        if not os.getenv("VIENEU_MLX_FUSION"):
            fused = []
        if fused is None:
            # q/k/v projections concatenated into one GEMM and gate/up into one
            # GEMM. The decode step is dominated by kernel-launch cost, so three
            # projections per layer become one and two MLP projections become one.
            fused = []
            for layer in self.semantic_backbone.layers:
                attn = layer.self_attn
                wqkv = mx.concatenate([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], axis=0)
                wgu = mx.concatenate([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], axis=0)
                fused.append({"wqkv": wqkv, "wgu": wgu})
            mx.eval(*[t for f in fused for t in f.values()])
            self._fused_decode_weights = fused

        if not fused:
            for layer, packed in zip(self.semantic_backbone.layers, state["layers"]):
                attn = layer.self_attn
                h = layer.input_layernorm(x)
                queries = attn.q_norm(attn.q_proj(h).reshape(batch, 1, attn.n_heads, -1)).transpose(0, 2, 1, 3)
                keys = attn.k_norm(attn.k_proj(h).reshape(batch, 1, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
                values = attn.v_proj(h).reshape(batch, 1, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
                queries = attn.rope(queries, offset=positions)
                keys = attn.rope(keys, offset=positions)
                if two_part:
                    self._append_two_part_kv(packed, keys, values)
                    att_out = self._two_part_attention(attn, queries, packed, state["prefix_mask"])
                else:
                    cache_indices = mx.broadcast_to(
                        positions.reshape(batch, 1, 1, 1),
                        (batch, attn.n_kv_heads, 1, keys.shape[-1]),
                    )
                    packed["k"] = mx.put_along_axis(packed["k"], cache_indices, keys.astype(packed["k"].dtype), axis=2)
                    packed["v"] = mx.put_along_axis(packed["v"], cache_indices, values.astype(packed["v"].dtype), axis=2)
                    if packed["k"].dtype != queries.dtype:
                        att_out = mx.fast.scaled_dot_product_attention(
                            queries.astype(packed["k"].dtype), packed["k"], packed["v"],
                            scale=attn.scale, mask=attn_bias.astype(packed["k"].dtype) if attn_bias.dtype != packed["k"].dtype else attn_bias,
                        ).astype(queries.dtype)
                    else:
                        att_out = mx.fast.scaled_dot_product_attention(
                            queries, packed["k"], packed["v"], scale=attn.scale, mask=attn_bias
                        )
                att_out = att_out.transpose(0, 2, 1, 3).reshape(batch, 1, -1)
                x = x + attn.o_proj(att_out)
                h2 = layer.post_attention_layernorm(x)
                x = x + layer.mlp.down_proj(nn.silu(layer.mlp.gate_proj(h2)) * layer.mlp.up_proj(h2))
            state["positions"] = positions + 1
            out = self.semantic_backbone.norm(x)
            mx.eval(out)
            return out[:, -1]
        for layer, packed, fw in zip(self.semantic_backbone.layers, state["layers"], fused):
            attn = layer.self_attn
            h = layer.input_layernorm(x)
            qkv = h @ fw["wqkv"].T
            qsize = attn.n_heads * attn.head_dim if hasattr(attn, "head_dim") else qkv.shape[-1] - 2 * (attn.n_kv_heads * 64)
            ksize = attn.n_kv_heads * 64
            q_flat = qkv[:, :, :qsize]
            k_flat = qkv[:, :, qsize:qsize + ksize]
            v_flat = qkv[:, :, qsize + ksize:]
            queries = attn.q_norm(q_flat.reshape(batch, 1, attn.n_heads, -1)).transpose(0, 2, 1, 3)
            keys = attn.k_norm(k_flat.reshape(batch, 1, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
            values = v_flat.reshape(batch, 1, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            queries = attn.rope(queries, offset=positions)
            keys = attn.rope(keys, offset=positions)

            if two_part:
                self._append_two_part_kv(packed, keys, values)
                att_out = self._two_part_attention(attn, queries, packed, state["prefix_mask"])
            else:
                cache_indices = mx.broadcast_to(
                    positions.reshape(batch, 1, 1, 1),
                    (batch, attn.n_kv_heads, 1, keys.shape[-1]),
                )
                packed["k"] = mx.put_along_axis(packed["k"], cache_indices, keys.astype(packed["k"].dtype), axis=2)
                packed["v"] = mx.put_along_axis(packed["v"], cache_indices, values.astype(packed["v"].dtype), axis=2)

                if packed["k"].dtype != queries.dtype:
                    # fp16 cache: run attention in fp16 (softmax accumulates fp32 inside
                    # the fused kernel) instead of casting the whole cache back to fp32,
                    # which would re-introduce the full-cache copy this avoids.
                    att_out = mx.fast.scaled_dot_product_attention(
                        queries.astype(packed["k"].dtype), packed["k"], packed["v"],
                        scale=attn.scale, mask=attn_bias.astype(packed["k"].dtype) if attn_bias.dtype != packed["k"].dtype else attn_bias,
                    ).astype(queries.dtype)
                else:
                    att_out = mx.fast.scaled_dot_product_attention(
                        queries, packed["k"], packed["v"], scale=attn.scale, mask=attn_bias
                    )
            att_out = att_out.transpose(0, 2, 1, 3).reshape(batch, 1, -1)
            x = x + attn.o_proj(att_out)
            h2 = layer.post_attention_layernorm(x)
            gateup = h2 @ fw["wgu"].T
            half = gateup.shape[-1] // 2
            x = x + layer.mlp.down_proj(nn.silu(gateup[:, :, :half]) * gateup[:, :, half:])

        state["positions"] = positions + 1
        out = self.semantic_backbone.norm(x)
        mx.eval(out)
        return out[:, -1]

    # ── acoustic decoder / sampling ──────────────────────────────────────────
    def make_acoustic_cache(self) -> List[KVCache]:
        return [KVCache() for _ in range(self.local_num_hidden_layers)]

    def _logits_np(self, hidden_vec: mx.array, table: np.ndarray) -> np.ndarray:
        vec = np.asarray(hidden_vec, dtype=np.float32).reshape(-1)
        return vec @ table.T

    @staticmethod
    def _sample_np(logits: np.ndarray, temperature: float, top_k: int, top_p: float,
                   repetition_penalty: float, previous=None) -> int:
        logits = np.asarray(logits, dtype=np.float32)
        if not math.isclose(float(repetition_penalty), 1.0) and previous:
            idx = np.fromiter(previous, dtype=np.int64, count=len(previous))
            sel = logits[idx]
            logits = logits.copy()
            logits[idx] = np.where(sel < 0, sel * repetition_penalty, sel / repetition_penalty)
        if not (temperature and temperature > 0):
            return int(logits.argmax())
        logits = logits / float(temperature)
        vocab = logits.shape[-1]
        if top_k and 0 < int(top_k) < vocab:
            k = int(top_k)
            candidates = np.argpartition(logits, -k)[-k:]
        else:
            candidates = np.arange(vocab)
        cand_scores = logits[candidates]
        order = np.argsort(cand_scores)[::-1]
        candidates = candidates[order]
        sorted_scores = cand_scores[order]
        probs = np.exp(sorted_scores - sorted_scores.max())
        probs = probs / probs.sum()
        if top_p and top_p < 1.0:
            keep = (np.cumsum(probs) - probs) < float(top_p)
            probs = probs * keep
            total = probs.sum()
            if total <= 0:
                probs = np.exp(sorted_scores - sorted_scores.max())
                probs = probs / probs.sum()
            else:
                probs = probs / total
        return int(candidates[np.random.choice(candidates.shape[-1], p=probs)])

    def sample_audio_code(self, hidden_vec: mx.array, channel: int, temperature: float,
                          top_k: int, top_p: float, repetition_penalty: float,
                          history=None) -> int:
        logits = self._logits_np(hidden_vec, self._audio_emb_np[channel])
        previous = history[channel] if history is not None else None
        code = self._sample_np(logits, temperature, top_k, top_p, repetition_penalty, previous)
        if history is not None:
            history[channel].add(code)
        return code

    def decode_one_frame(self, hidden_vec: mx.array, temperature: float = 0.8,
                         top_k: int = 25, top_p: float = 0.95,
                         repetition_penalty: float = 1.2, history=None):
        """Generate one 16-codebook acoustic frame from a semantic hidden state."""
        cond = hidden_vec[0] if hidden_vec.ndim == 2 else hidden_vec
        txt = self.text_embeddings(mx.array([self.speech_generation_start_token_id], dtype=mx.int32))[0]
        token_emb = mx.stack([cond.astype(self.dtype), txt.astype(self.dtype)])[None, :, :]
        cache = self.make_acoustic_cache()
        hidden = self.acoustic_decoder(token_emb, [0, 1], cache)
        mx.eval(hidden)
        slot0 = hidden[0, 0]

        codes: List[int] = [
            self.sample_audio_code(hidden[0, 1], 0, temperature, top_k, top_p, repetition_penalty, history)
        ]
        for ch in range(1, self.n_vq):
            emb = self.audio_embeddings[ch - 1](mx.array([codes[-1]], dtype=mx.int32))[0]
            hidden = self.acoustic_decoder(emb.reshape(1, 1, self.hidden_size), [ch + 1], cache)
            mx.eval(hidden)
            codes.append(
                self.sample_audio_code(hidden[0, 0], ch, temperature, top_k, top_p, repetition_penalty, history)
            )

        text_logits = self._logits_np(slot0, self._text_emb_np)
        eos = int(text_logits.argmax()) == self.speech_generation_end_token_id
        return codes, eos, slot0

    # ── device-side acoustic sampling ────────────────────────────────────────
    def _acoustic_prefill_device(self, token_emb: mx.array):
        """Two-slot acoustic prefill without the KVCache/Python dispatch path."""
        layer = self.acoustic_decoder.layers[0]
        x = token_emb + self.acoustic_decoder.slot_pos_emb.weight[:2][None, :, :]
        batch, slots, _ = x.shape
        h = layer.norm1(x)
        qkv = layer.attn.qkv(h).reshape(batch, slots, 3, layer.attn.num_heads, layer.attn.head_dim)
        q = layer.attn.q_norm(qkv[:, :, 0]).transpose(0, 2, 1, 3)
        k = layer.attn.k_norm(qkv[:, :, 1]).transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=layer.attn.scale, mask="causal")
        out = out.transpose(0, 2, 1, 3).reshape(batch, slots, -1)
        x = x + layer.attn.o_proj(out)
        h2 = layer.norm2(x)
        gate = layer.ff_gate(h2)
        x = x + layer.ff_down((gate * mx.sigmoid(gate)) * layer.ff_up(h2))
        return self.acoustic_decoder.norm(x), k, v

    def _acoustic_step_device(self, token_emb: mx.array, position: int, k: mx.array, v: mx.array):
        """One cached acoustic slot; ``position`` is a Python constant of the unrolled frame."""
        layer = self.acoustic_decoder.layers[0]
        x = token_emb + self.acoustic_decoder.slot_pos_emb.weight[position:position + 1][None, :, :]
        batch = x.shape[0]
        h = layer.norm1(x)
        qkv = layer.attn.qkv(h).reshape(batch, 1, 3, layer.attn.num_heads, layer.attn.head_dim)
        q = layer.attn.q_norm(qkv[:, :, 0]).transpose(0, 2, 1, 3)
        knew = layer.attn.k_norm(qkv[:, :, 1]).transpose(0, 2, 1, 3)
        vnew = qkv[:, :, 2].transpose(0, 2, 1, 3)
        k = mx.concatenate([k, knew], axis=2)
        v = mx.concatenate([v, vnew], axis=2)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=layer.attn.scale)
        out = out.transpose(0, 2, 1, 3).reshape(batch, 1, -1)
        x = x + layer.attn.o_proj(out)
        h2 = layer.norm2(x)
        gate = layer.ff_gate(h2)
        x = x + layer.ff_down((gate * mx.sigmoid(gate)) * layer.ff_up(h2))
        return self.acoustic_decoder.norm(x), k, v

    @staticmethod
    def _sample_logits_mx(logits: mx.array, key: mx.array, temperature: float,
                          top_k: int, top_p: float) -> mx.array:
        """Vectorized top-k/top-p categorical sampling, matching the NumPy sampler."""
        if not (temperature and temperature > 0):
            return mx.argmax(logits, axis=-1).astype(mx.int32)
        z = logits / float(temperature)
        vocab = z.shape[-1]
        if top_k and 0 < int(top_k) < vocab:
            k = int(top_k)
            candidates = mx.argpartition(z, -k, axis=-1)[:, -k:]
            candidate_values = mx.take_along_axis(z, candidates, axis=-1)
            order = mx.argsort(-candidate_values, axis=-1)
            indices = mx.take_along_axis(candidates, order, axis=-1)
        else:
            indices = mx.argsort(-z, axis=-1)
        values = mx.take_along_axis(z, indices, axis=-1)
        probs = mx.exp(values - mx.max(values, axis=-1, keepdims=True))
        probs = probs / mx.sum(probs, axis=-1, keepdims=True)
        if top_p and float(top_p) < 1.0:
            cumulative = mx.cumsum(probs, axis=-1)
            keep = (cumulative - probs) < float(top_p)
            values = mx.where(keep, values, mx.full_like(values, -1.0e20))
        choice = mx.random.categorical(values, axis=-1, key=key).astype(mx.int32)
        return mx.take_along_axis(indices, choice[:, None], axis=-1)[:, 0].astype(mx.int32)

    def _repetition_mask_np(self, histories) -> Optional[np.ndarray]:
        """Dense per-channel presence mask for the current active rows."""
        if histories is None:
            return None
        batch = len(histories)
        mask = np.zeros((batch, self.n_vq, self.audio_vocab_size), dtype=np.bool_)
        for row, hist in enumerate(histories):
            if hist is None:
                continue
            for ch in range(self.n_vq):
                previous = hist[ch]
                if previous:
                    idx = np.fromiter(previous, dtype=np.int64, count=len(previous))
                    mask[row, ch, idx] = True
        return mask

    def _decode_one_frame_batched_device(self, hidden_batch: mx.array, key: mx.array,
                                         rep_mask: Optional[mx.array], temperature: float,
                                         top_k: int, top_p: float,
                                         repetition_penalty: float):
        """Generate a full acoustic frame with no per-codebook host round trip.

        The old implementation downloaded every slot hidden state and sampled it in
        NumPy before uploading the selected embedding again: 15 GPU synchronizations
        per frame. This version keeps sampling and the next-code embedding on the
        Apple GPU, synchronizing once per frame to return the 16 codes and EOS bit.
        """
        if hidden_batch.ndim == 3:
            hidden_batch = hidden_batch[:, 0, :]
        batch = int(hidden_batch.shape[0])
        txt = self.text_embeddings.weight[self.speech_generation_start_token_id].astype(self.dtype)
        txt = mx.broadcast_to(txt[None, None, :], (batch, 1, self.hidden_size))
        token_emb = mx.concatenate([hidden_batch[:, None, :].astype(self.dtype), txt], axis=1)
        hidden, k, v = self._acoustic_prefill_device(token_emb)
        slot0 = hidden[:, 0, :]
        vec = hidden[:, 1, :]
        keys = mx.random.split(key, self.n_vq)
        codes = []
        for ch in range(self.n_vq):
            if ch > 0:
                emb = self.audio_embeddings[ch - 1].weight[codes[-1]].astype(self.dtype)
                stepped, k, v = self._acoustic_step_device(emb[:, None, :], ch + 1, k, v)
                vec = stepped[:, 0, :]
            logits = vec @ self.audio_embeddings[ch].weight.T
            if rep_mask is not None and not math.isclose(float(repetition_penalty), 1.0):
                seen = rep_mask[:, ch, :]
                logits = mx.where(
                    seen,
                    mx.where(logits < 0, logits * float(repetition_penalty),
                             logits / float(repetition_penalty)),
                    logits,
                )
            codes.append(self._sample_logits_mx(logits, keys[ch], temperature, top_k, top_p))
        out_codes = mx.stack(codes, axis=1)
        text_logits = slot0 @ self.text_embeddings.weight.T
        eos = mx.argmax(text_logits, axis=-1) == self.speech_generation_end_token_id
        return out_codes, eos, slot0

    def decode_one_frame_batched(self, hidden_batch: mx.array, temperature: float = 0.8,
                                 top_k: int = 25, top_p: float = 0.95,
                                 repetition_penalty: float = 1.2, histories=None):
        """Batched acoustic frame generation.

        Uses device-side sampling for the normal one-layer acoustic decoder. The
        host implementation remains as a fallback/debug path because it is easier
        to inspect and bit-compare against the reference implementation.
        """
        if (self.local_num_hidden_layers != 1 or
                os.getenv("VIENEU_MLX_DEVICE_SAMPLE", "1") == "0"):
            return self._decode_one_frame_batched_host(
                hidden_batch, temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty, histories=histories)

        batch = int(hidden_batch.shape[0])
        rep_mask_np = self._repetition_mask_np(histories)
        rep_mask = mx.array(rep_mask_np) if rep_mask_np is not None else None
        seed = int(np.random.randint(0, np.iinfo(np.uint32).max, dtype=np.uint32))
        key = mx.random.key(seed)
        codes_mx, eos_mx, slot0 = self._decode_one_frame_batched_device(
            hidden_batch, key, rep_mask, temperature, top_k, top_p, repetition_penalty)
        mx.eval(codes_mx, eos_mx, slot0)
        codes_np = np.asarray(codes_mx, dtype=np.int64)
        eos_flags = np.asarray(eos_mx).tolist()
        if histories is not None:
            for row in range(batch):
                if histories[row] is not None:
                    for ch in range(self.n_vq):
                        histories[row][ch].add(int(codes_np[row, ch]))
        return codes_np.tolist(), eos_flags, slot0

    def _decode_one_frame_batched_host(self, hidden_batch: mx.array, temperature: float = 0.8,
                                 top_k: int = 25, top_p: float = 0.95,
                                 repetition_penalty: float = 1.2, histories=None):
        """Batched acoustic frame generation.

        Unlike the semantic backbone, every sequence in a batch has exactly the
        same acoustic cache length at each of the 17 slots. That makes the
        acoustic decoder naturally batchable even when the text prompts have
        different lengths — and this decoder is the hot loop (16 cached steps
        per frame).
        """
        if hidden_batch.ndim == 3:
            hidden_batch = hidden_batch[:, 0, :]
        batch = int(hidden_batch.shape[0])
        txt = self.text_embeddings(mx.array([self.speech_generation_start_token_id], dtype=mx.int32))[0]
        txt = mx.broadcast_to(txt[None, None, :], (batch, 1, self.hidden_size))
        token_emb = mx.concatenate([hidden_batch[:, None, :].astype(self.dtype), txt.astype(self.dtype)], axis=1)
        cache = self.make_acoustic_cache()
        hidden = self.acoustic_decoder(token_emb, [0, 1], cache)
        mx.eval(hidden)
        slot0 = hidden[:, 0, :]

        def sample_rows(vecs_np: np.ndarray, ch: int) -> List[int]:
            logits_all = vecs_np @ self._audio_emb_np[ch].T
            out: List[int] = []
            for row in range(batch):
                prev = histories[row][ch] if histories is not None else None
                code = self._sample_np(logits_all[row], temperature, top_k, top_p, repetition_penalty, prev)
                if histories is not None:
                    histories[row][ch].add(code)
                out.append(code)
            return out

        prev_codes = sample_rows(np.asarray(hidden[:, 1, :], dtype=np.float32), 0)
        all_codes: List[List[int]] = [[c] for c in prev_codes]
        for ch in range(1, self.n_vq):
            ids = mx.array(prev_codes, dtype=mx.int32)
            emb = self.audio_embeddings[ch - 1](ids).astype(self.dtype)
            hidden = self.acoustic_decoder(emb[:, None, :], [ch + 1], cache)
            mx.eval(hidden)
            prev_codes = sample_rows(np.asarray(hidden[:, 0, :], dtype=np.float32), ch)
            for row, code in enumerate(prev_codes):
                all_codes[row].append(code)

        text_logits = np.asarray(slot0, dtype=np.float32) @ self._text_emb_np.T
        eos_flags = (text_logits.argmax(axis=1) == self.speech_generation_end_token_id).tolist()
        return all_codes, eos_flags, slot0
