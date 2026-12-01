"""Torch-free Apple Silicon engine for VieNeu-TTS v3 Turbo.

The autoregressive language-model half (semantic backbone + acoustic decoder)
runs in MLX on the Apple GPU. The MOSS codec, speaker encoder and denoiser are
already portable ONNX graphs and remain on ONNX Runtime/CPU for this first
backend; they are outside the per-frame autoregressive hot loop.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Generator, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from .mlx_model import VieNeuV3TurboMLX
from .onnx_runtime_lite import OnnxV3LiteEngine, _CODEC_FILES, _CODEC_REPO, _V3_REPO
from .rep_history import DEFAULT_REP_WINDOW, RepetitionHistory
from vieneu_utils.core_utils import BABBLE_MAX_RETRIES, babble_suspect, babble_prefer, babble_log_line
import logging


class _MlxDev:
    type = "mps"


class MlxV3Engine(OnnxV3LiteEngine):
    """Drop-in v3 Turbo engine using MLX for the per-frame LM hot loop."""

    SAMPLE_RATE = 48_000

    def __init__(
        self,
        checkpoint_path: str = _V3_REPO,
        model_subfolder: str = "update",
        codec_repo: str = _CODEC_REPO,
        codec_dir: Optional[str] = None,
        dtype: str = "float32",
        threads: int = 0,
        **_kw,
    ):
        import onnxruntime as ort

        self._lock = threading.RLock()
        self.device = _MlxDev()
        self.checkpoint_path = checkpoint_path
        self.model_subfolder = model_subfolder

        model_dir = self._resolve_model_dir(checkpoint_path, model_subfolder)
        cd = Path(codec_dir) if codec_dir else self._fetch(codec_repo, _CODEC_FILES, None)

        c = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.cfg = c
        self.n_vq = int(c["n_vq"])
        self.hidden = int(c["hidden_size"])
        self.L = int(c["num_hidden_layers"])
        self.L_loc = int(c.get("local_num_hidden_layers", 1))
        self.nH_loc = int(c.get("local_num_attention_heads", 8))
        self.hd_loc = self.hidden // self.nH_loc
        self.audio_pad = int(c["audio_pad_token_id"])
        self.tps = int(c["text_prompt_start_token_id"])
        self.tpe = int(c["text_prompt_end_token_id"])
        self.sgs = int(c["speech_generation_start_token_id"])
        self.eos_speech = int(c["speech_generation_end_token_id"])
        self.ref_slot = int(c["audio_ref_slot_token_id"])
        self.text_vocab = int(c["text_vocab_size"])
        self.default_style_id = int(c.get("default_style_token_id", 16))
        self.style_labels = dict(c.get("style_labels", {}))
        self.use_speaker_embedding = bool(c.get("use_speaker_embedding", False))
        self.speaker_embedding_dim = int(c.get("speaker_embedding_dim", 192))
        self.speaker_encoder_filename = c.get("speaker_encoder_filename", "speaker_encoder.onnx")

        self.mlx_dtype = {"float32": mx.float32, "fp32": mx.float32,
                          "float16": mx.float16, "fp16": mx.float16,
                          "bfloat16": mx.bfloat16, "bf16": mx.bfloat16}.get(str(dtype).lower())
        if self.mlx_dtype is None:
            raise ValueError(f"Unsupported MLX dtype: {dtype}")
        self.model = VieNeuV3TurboMLX.from_pretrained(model_dir, dtype=self.mlx_dtype)

        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

        # Codec/denoiser/speaker-encoder ONNX sessions. These are not in the
        # autoregressive hot loop, so CPU ORT is a deliberate boundary for now.
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if threads and threads > 0:
            intra = int(threads)
        else:
            intra = min(max((os.cpu_count() or 8) // 2, 1), 8)
        so.intra_op_num_threads = intra
        self.ort_intra_op_threads = intra
        self._so = so
        prov = ["CPUExecutionProvider"]
        self.sess_codec_dec = ort.InferenceSession(
            str(cd / "moss_audio_tokenizer_decode_full.onnx"), so, providers=prov)
        self._codec_enc_path = str(cd / "moss_audio_tokenizer_encode.onnx")
        self._sess_codec_enc = None
        self.sess_codec_step = None
        self._codec_stream_spec = None
        try:
            meta = json.loads((cd / "codec_browser_onnx_meta.json").read_text(encoding="utf-8"))
            self._codec_stream_spec = meta.get("streaming_decode")
            step_so = ort.SessionOptions()
            step_so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            step_so.inter_op_num_threads = 1
            step_so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            # Two intra-op threads per shared streaming-codec session is the
            # safer end-to-end default on M1: four threads decode faster in an
            # isolated codec benchmark but contend with the MLX host loop enough
            # that end-to-end RTF does not improve. Override for other CPUs.
            codec_threads = int(os.getenv("VIENEU_MLX_CODEC_THREADS", "2"))
            step_so.intra_op_num_threads = max(1, min(codec_threads, max(1, (os.cpu_count() or 4) // 2)))
            self.sess_codec_step = ort.InferenceSession(
                str(cd / "moss_audio_tokenizer_decode_step.onnx"), step_so, providers=prov)
            self._codec_step_out_names = [o.name for o in self.sess_codec_step.get_outputs()]
            workers = int(os.getenv("VIENEU_MLX_CODEC_WORKERS", "4"))
            self.codec_decode_workers = max(1, min(workers, max(1, (os.cpu_count() or 4) // 2)))
            self._codec_pool = ThreadPoolExecutor(max_workers=self.codec_decode_workers)
        except Exception:
            self.sess_codec_step = None

        # MLX codec decoder: a faithful Apple-GPU port of the MOSS decoder.
        # Validated at maxdiff ~4e-6 vs the PyTorch fp32 reference and ~15x
        # faster per chunk than the ONNX streaming CPU path on M1. It is the
        # default decode backend; VIENEU_MLX_CODEC_BACKEND=onnx restores the
        # ONNX streaming implementation for debugging or fallback.
        self.mlx_codec = None
        if os.getenv("VIENEU_MLX_CODEC_BACKEND", "mlx").strip().lower() not in {"onnx", "off", "0"}:
            try:
                from .mlx_codec import MlxCodecDecoder
                self.mlx_codec = MlxCodecDecoder()
            except Exception:
                self.mlx_codec = None
        self._codec_mlx_lock = threading.Lock()

        self.speaker_encoder = None
        self.denoiser = self._load_denoiser()

    @staticmethod
    def _resolve_model_dir(checkpoint_path: str, model_subfolder: str) -> Path:
        p = Path(checkpoint_path)
        if p.is_dir():
            cand = p / model_subfolder
            if (cand / "model.safetensors").is_file():
                return cand
            if (p / "model.safetensors").is_file():
                return p
            raise FileNotFoundError(f"No model.safetensors under {p} or {cand}")
        from huggingface_hub import hf_hub_download
        last = None
        for fn in ("config.json", "model.safetensors", "tokenizer.json"):
            last = hf_hub_download(checkpoint_path, fn, repo_type="model", subfolder=model_subfolder)
        return Path(last).parent

    def _speaker_anchor_mlx(self, speaker_emb: Optional[np.ndarray]) -> mx.array:
        if not self.use_speaker_embedding:
            return None
        if speaker_emb is None:
            raise ValueError("This model needs a speaker anchor: pass `speaker_emb` (see prepare_reference).")
        v = np.asarray(speaker_emb, dtype=np.float32).reshape(-1)
        if not v.any():
            raise ValueError("speaker_emb is all-zero — not a valid speaker anchor.")
        return self.model.speaker_anchor(v)


    def _generated_slot_embed(self, codes: List[int], anchor_np: Optional[np.ndarray]) -> mx.array:
        """Build the one generated slot embedding without a dozen tiny GPU ops.

        This is done every sequence/frame, so performing the 16 embedding table
        lookups as MLX operations costs far more in dispatch overhead than the
        lookup itself. The tables are small and already mirrored in numpy for
        sampling; gather them there and upload one compact embedding instead.
        """
        emb = self.model._text_emb_np[self.sgs].copy()
        for ch, code in enumerate(codes):
            emb += self.model._audio_emb_np[ch][int(code)]
        if anchor_np is not None:
            emb += anchor_np
        return mx.array(emb.reshape(1, 1, self.hidden).astype(np.float32), dtype=self.mlx_dtype)

    def _generated_slot_embeds_batch(self, codes_batch: List[np.ndarray],
                                     anchors_np: List[Optional[np.ndarray]]) -> mx.array:
        """Vectorized generated-slot embeddings for all surviving rows.

        The per-row loop used to do 16 tiny lookups and one MLX upload for every
        sequence/frame. Vectorizing it keeps more CPU time available for the
        parallel codec workers while the GPU is generating.
        """
        codes = np.asarray(codes_batch, dtype=np.int64)
        emb = np.broadcast_to(
            self.model._text_emb_np[self.sgs].astype(np.float32, copy=False),
            (codes.shape[0], self.hidden),
        ).copy()
        for ch in range(self.n_vq):
            emb += self.model._audio_emb_np[ch][codes[:, ch]]
        if any(a is not None for a in anchors_np):
            zero = np.zeros(self.hidden, dtype=np.float32)
            emb += np.stack([a if a is not None else zero for a in anchors_np])
        return mx.array(emb[:, None, :].astype(np.float32), dtype=self.mlx_dtype)

    def _generate_frames(self, prompt_rows: np.ndarray, anchor: mx.array,
                         temperature: float, top_k: int, top_p: float,
                         max_new_frames: int, repetition_penalty: float,
                         repetition_window: int) -> List[np.ndarray]:
        prompt_embeds = self.model.build_inputs_embeds(prompt_rows, anchor)
        anchor_np = np.asarray(anchor, dtype=np.float32) if anchor is not None else None
        h, cache = self.model.prefill(prompt_embeds)
        hist = RepetitionHistory(self.n_vq, repetition_window) if not math.isclose(repetition_penalty, 1.0) else None
        frames: List[np.ndarray] = []
        for _ in range(max_new_frames):
            codes, eos, _slot0 = self.model.decode_one_frame(
                h, temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty, history=hist)
            frames.append(np.asarray(codes, dtype=np.int64))
            if eos:
                break
            slot = np.full((1, self.n_vq + 1), self.audio_pad, dtype=np.int64)
            slot[0, 0] = self.sgs
            slot[0, 1:] = codes
            slot_embed = self._generated_slot_embed(codes, anchor_np)
            h = self.model.decode_step(slot_embed, cache)
        return frames




    def _decode_codes(self, codes: np.ndarray) -> np.ndarray:
        """Decode RVQ frames with the streaming MOSS codec when available.

        The full-codec ONNX graph recomputes its transformer context and scales
        poorly with frame count. The streaming decode_step graph is bit-exact
        (verified maxdiff ~4e-6) and linear/cache-based, making it several times
        faster for the 100-300 frame chunks used by v3 Turbo.
        """
        arr = np.asarray(codes, dtype=np.int64)
        if len(arr) == 0:
            return np.zeros(0, dtype=np.float32)
        if self.mlx_codec is not None:
            with self._codec_mlx_lock:
                return self.mlx_codec.decode(arr)
        if self.sess_codec_step is None or self._codec_stream_spec is None:
            return super()._decode_codes(arr)
        state = self._stream_new_state()
        outs: List[np.ndarray] = []
        chunk = 25
        for pos in range(0, len(arr), chunk):
            outs.append(self._stream_decode(arr[pos:pos + chunk], state))
        return np.concatenate(outs) if outs else np.zeros(0, dtype=np.float32)

    def _decode_codes_batch(self, frames_list: List[np.ndarray]) -> List[np.ndarray]:
        """Decode frame matrices concurrently through the streaming MOSS codec.

        The ONNX streaming graph is fixed at batch=1, but every chunk owns an
        explicit codec state, so independent chunks can safely run as separate
        calls. One shared session is used; benchmarked on M1 this is faster
        and much lighter than loading one codec session per worker.
        """
        if not frames_list:
            return []
        if self.mlx_codec is not None:
            # GPU codec: decode synchronously in the caller's thread. Sharing the
            # Apple GPU concurrently with the latency-bound generation loop was
            # measured 3x slower end-to-end than either workload alone (kernel
            # interleaving inflates the serial generation chain), so the engine
            # deliberately serializes generation and codec instead.
            with self._codec_mlx_lock:
                return self.mlx_codec.decode_batch(frames_list)
        workers = min(len(frames_list), int(getattr(self, "codec_decode_workers", 1)))
        if workers <= 1 or not hasattr(self, "_codec_pool"):
            return [self._decode_codes(frames) for frames in frames_list]
        return list(self._codec_pool.map(self._decode_codes, frames_list))

    def decode_frames_batch(self, frames_list: List[np.ndarray]) -> List[np.ndarray]:
        """Public frames→waveforms step split out so callers can pipeline it
        with the GPU-side generation of the next batch group."""
        if any(len(f) == 0 for f in frames_list):
            return [np.zeros(0, dtype=np.float32) if len(frames) == 0 else self._decode_codes(frames)
                    for frames in frames_list]
        return self._decode_codes_batch(frames_list)

    def decode_frames_async(self, frames: np.ndarray):
        """Submit one completed sequence to the shared codec worker pool."""
        if hasattr(self, "_codec_pool"):
            return self._codec_pool.submit(self._decode_codes, frames)
        from concurrent.futures import Future
        fut = Future()
        try:
            fut.set_result(self._decode_codes(frames))
        except Exception as exc:
            fut.set_exception(exc)
        return fut

    def generate_frames_batch(self, reqs: List[dict], temperature: float = 0.8, top_k: int = 25,
                              top_p: float = 0.95, max_new_frames: int = 300,
                              repetition_penalty: float = 1.2,
                              repetition_window: int = DEFAULT_REP_WINDOW,
                              on_sequence_done=None, **_kw) -> List[np.ndarray]:
        """Generate RVQ frames for several independent chunks.

        This is split from codec decoding so the caller can decode one group on
        CPU while the next group is still being generated on the Apple GPU.
        """
        if not reqs:
            return []
        if len(reqs) == 1:
            r = reqs[0]
            phonemes = r.get("phonemes")
            if phonemes is None:
                from vieneu_utils.phonemize_text import phonemize_text_with_emotions
                phonemes = phonemize_text_with_emotions(r.get("text", ""))
            ref_codes = r.get("ref_codes") if r.get("use_ref_codes", True) else None
            anchor = self._speaker_anchor_mlx(r.get("speaker_emb"))
            rows = self._build_rows(phonemes, ref_codes, self._resolve_style_id())
            with self._lock:
                return [self._generate_frames(rows, anchor, temperature, top_k, top_p,
                                              max_new_frames, repetition_penalty, repetition_window)]

        return self._generate_frames_group_impl(reqs, temperature, top_k, top_p,
                                                max_new_frames, repetition_penalty,
                                                repetition_window,
                                                on_sequence_done=on_sequence_done)

    def _generate_frames_group_impl(self, reqs: List[dict], temperature: float, top_k: int,
                                    top_p: float, max_new_frames: int,
                                    repetition_penalty: float,
                                    repetition_window: int,
                                    on_sequence_done=None) -> List[np.ndarray]:
        """Generate several independent chunks with a batched acoustic hot loop.

        Semantic prefill is still per-sequence because prompt lengths differ;
        the decode hot loop is batched. The expensive part — 16 acoustic
        decoder steps for every frame — has identical cache shapes across
        sequences and is batched, while one-token semantic steps use a padded
        KV batch. On M1 this is where the Apple GPU is actually useful:
        kernel-launch cost is amortized over the batch instead of being paid
        16 times per sequence-frame.
        """
        with self._lock:
            states = []
            style_id = self._resolve_style_id()
            for req in reqs:
                phonemes = req.get("phonemes")
                if phonemes is None:
                    from vieneu_utils.phonemize_text import phonemize_text_with_emotions
                    phonemes = phonemize_text_with_emotions(req.get("text", ""))
                ref_codes = req.get("ref_codes") if req.get("use_ref_codes", True) else None
                anchor = self._speaker_anchor_mlx(req.get("speaker_emb"))
                rows = self._build_rows(phonemes, ref_codes, style_id)
                prompt_embeds = self.model.build_inputs_embeds(rows, anchor)
                h, cache = self.model.prefill(prompt_embeds)
                hist = (RepetitionHistory(self.n_vq, repetition_window)
                        if not math.isclose(repetition_penalty, 1.0) else None)
                states.append({
                    "anchor": anchor, "anchor_np": np.asarray(anchor, dtype=np.float32) if anchor is not None else None,
                    "cache": cache, "h": h, "hist": hist,
                    "frames": [], "rows": rows,
                })

            max_len = max(st["rows"].shape[0] for st in states) + int(max_new_frames) + 2
            max_len = min(max_len, int(self.cfg.get("max_position_embeddings", 1024)))
            sem_state = self.model.make_batched_semantic_cache([st["cache"] for st in states], max_len)
            active = list(range(len(states)))
            while active:
                hbatch = mx.concatenate([states[i]["h"] for i in active], axis=0)
                histories = [states[i]["hist"] for i in active] if states[active[0]]["hist"] is not None else None
                codes_batch, eos_flags, _ = self.model.decode_one_frame_batched(
                    hbatch, temperature=temperature, top_k=top_k, top_p=top_p,
                    repetition_penalty=repetition_penalty, histories=histories)

                survivor_rows: List[int] = []
                survivor_state_idxs: List[int] = []
                survivor_codes: List[np.ndarray] = []
                survivor_anchors: List[Optional[np.ndarray]] = []
                for row, state_idx in enumerate(active):
                    st = states[state_idx]
                    codes = np.asarray(codes_batch[row], dtype=np.int64)
                    st["frames"].append(codes)
                    if eos_flags[row] or len(st["frames"]) >= max_new_frames:
                        if on_sequence_done is not None and st["frames"]:
                            on_sequence_done(state_idx, np.stack(st["frames"]))
                        continue
                    survivor_codes.append(codes)
                    survivor_anchors.append(st["anchor_np"])
                    survivor_rows.append(row)
                    survivor_state_idxs.append(state_idx)

                if not survivor_rows:
                    break
                if len(survivor_rows) != len(active):
                    sem_state = self.model.subset_batched_semantic_cache(sem_state, survivor_rows)
                step_embeds = self._generated_slot_embeds_batch(survivor_codes, survivor_anchors)
                hnew = self.model.decode_step_batched(step_embeds, sem_state)
                for row, state_idx in enumerate(survivor_state_idxs):
                    states[state_idx]["h"] = hnew[row:row + 1]
                active = survivor_state_idxs

            return [np.stack(st["frames"]) if st["frames"] else np.zeros((0, self.n_vq), dtype=np.int64)
                    for st in states]

    def generate_batch(self, reqs: List[dict], temperature: float = 0.8, top_k: int = 25,
                       top_p: float = 0.95, max_new_frames: int = 300,
                       repetition_penalty: float = 1.2,
                       repetition_window: int = DEFAULT_REP_WINDOW, **kw) -> List[np.ndarray]:
        """Generate chunks and decode them to waveforms (the non-pipelined API)."""
        frames_list = self.generate_frames_batch(
            reqs, temperature=temperature, top_k=top_k, top_p=top_p,
            max_new_frames=max_new_frames, repetition_penalty=repetition_penalty,
            repetition_window=repetition_window, **kw)
        return self.decode_frames_batch(frames_list)

    def infer(self, phonemes: Optional[str] = None, text: str = "", ref_codes=None,
              speaker_emb=None, style=None,
              use_ref_codes: bool = True,
              ref_audio=None, ref_text=None, ref_phonemes=None,
              temperature: float = 0.8, top_k: int = 25, top_p: float = 0.95,
              max_new_frames: int = 300, repetition_penalty: float = 1.2,
              repetition_window: int = DEFAULT_REP_WINDOW, frame_cap: bool = True, **_kw):
        if ref_codes is None and ref_audio is not None:
            speaker_emb, ref_codes = self.prepare_reference(ref_audio, use_ref_codes=use_ref_codes)
        if phonemes is None:
            from vieneu_utils.phonemize_text import phonemize_text_with_emotions
            phonemes = phonemize_text_with_emotions(text)
        if frame_cap:
            from vieneu_utils.core_utils import max_expected_frames
            max_new_frames = min(max_new_frames, max_expected_frames(phonemes))
        if not use_ref_codes:
            ref_codes = None
        style_id = self._resolve_style_id()
        anchor = self._speaker_anchor_mlx(speaker_emb)
        rows = self._build_rows(phonemes, ref_codes, style_id)

        def _gen_once() -> List[np.ndarray]:
            with self._lock:
                return self._generate_frames(rows, anchor, temperature, top_k, top_p,
                                             max_new_frames, repetition_penalty, repetition_window)

        frames = _gen_once()
        if not frames:
            return np.zeros(0, dtype=np.float32)
        wav = self._decode_codes(np.stack(frames))
        retries = int(getattr(self, "babble_retries", BABBLE_MAX_RETRIES))
        if retries > 0 and frame_cap:
            sr = int(getattr(self, "sample_rate", 48_000))
            best = babble_suspect(wav, sr, phonemes, max_new_frames, len(frames))
            tries = 0
            while best[0] and tries < retries:
                f2 = _gen_once()
                tries += 1
                if not f2:
                    continue
                w2 = self._decode_codes(np.stack(f2))
                cand = babble_suspect(w2, sr, phonemes, max_new_frames, len(f2))
                if babble_prefer(cand, best):
                    frames, wav, best = f2, w2, cand
            if tries:
                logging.getLogger("Vieneu.V3Turbo.MLX").info("🔁 " + babble_log_line(best, tries, max_new_frames))
        return wav

    def infer_stream(self, *args, **kwargs) -> Generator[np.ndarray, None, None]:
        """Correctness-first streaming fallback.

        Frame-level streaming can reuse the same codec state machinery as the
        ONNX engine, but the first MLX milestone prioritizes the non-streaming
        hot loop. Yielding one final chunk keeps the public API compatible.
        """
        yield self.infer(*args, **kwargs)
