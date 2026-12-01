# Backend MLX cho Apple Silicon (v3 Turbo)

Fork này thêm **backend MLX viết mới hoàn toàn** cho VieNeu-TTS v3 Turbo, chạy toàn bộ
pipeline — cả language model lẫn audio codec — trên GPU Apple. Đây không phải bản vá của
đường PyTorch/MPS vốn hướng tới CUDA; engine inference được viết trực tiếp trên MLX.

Đo trên MacBook **M1** (chip Apple Silicon chậm nhất), với 10.000 ký tự tiếng Việt
(~63 chunk, ~9 phút audio):

| Cấu hình | RTF | Tốc độ |
|---|---:|---:|
| ONNX / CPU fp32 (mặc định upstream) | 0,265 | ~3,8x realtime |
| **MLX full pipeline, batch 64** | **0,018** | **~54x realtime** |

RTF = thời gian xử lý / thời lượng audio. RAM peak của process chỉ khoảng **0,8 GB**.

---

## Yêu cầu

- macOS trên Apple Silicon (M1 trở lên). Linux/Windows/CUDA không bị ảnh hưởng —
  backend MLX là bổ sung, chỉ kích hoạt khi chọn explicit.
- Python 3.10+
- `mlx>=0.32`, `mlx-lm>=0.32` (tự cài qua extra `[mlx]` trên macOS)

## Cài đặt

```bash
git clone https://github.com/thesea2201/VieNeu-TTS.git
cd VieNeu-TTS
git checkout feat/apple-silicon-mlx
pip install -e ".[mlx]"
```

Weights tải từ Hugging Face lần đầu (dùng chung artifact với upstream — không cần
bộ weight MLX riêng, safetensors được load trực tiếp).

## Sử dụng nhanh

```python
from vieneu import Vieneu

tts = Vieneu(
    mode="v3turbo",
    backend="mlx",      # <-- thay đổi bắt buộc duy nhất
    device="mps",
    max_batch_size=64,  # quan trọng: xem mục "Batch size"
)

wav = tts.infer("Xin chào, đây là thử nghiệm MLX trên Apple Silicon.", voice="Hải Đăng")

import soundfile as sf
sf.write("out.wav", wav, 48000)
```

`infer` trả về numpy float32 ở 48 kHz. Mọi tính năng upstream hoạt động nguyên vẹn:
preset voice, clone giọng từ audio mẫu, streaming API, batch inference,
babble detection/retry, repetition penalty.

### Batch / text dài

```python
wavs = tts.infer_batch(
    ["Câu thứ nhất.", "Câu thứ hai dài hơn một chút."],
    voice="Hải Đăng",
)
```

Text dài được chia chunk tự động như upstream; các chunk được nhóm thành batch
`max_batch_size` và generate cùng nhau.

## Tham chiếu cấu hình

| Tùy chọn | Vị trí | Mặc định | Ghi chú |
|---|---|---|---|
| `backend` | `Vieneu(...)` | `onnx` | dùng `"mlx"` |
| `max_batch_size` | `Vieneu(...)` | mặc định upstream | **đặt 64** trên Apple Silicon |
| `dtype` | `Vieneu(...)` | `"float32"` | fp16/bf16 chạy được nhưng đo **không nhanh hơn** — loop bị kernel-launch bound |
| `VIENEU_MLX_CODEC_BACKEND` | env | `mlx` | `onnx` để quay lại codec CPU ONNX |
| `VIENEU_MLX_CODEC_DTYPE` | env | `fp16` | activation codec; `fp32` nếu cần bit-exact (~4e-6 so với PyTorch reference) |
| `VIENEU_MLX_CODEC_WORKERS` / `VIENEU_MLX_CODEC_THREADS` | env | 4 / 2 | chỉ liên quan đường fallback ONNX |

## Vì sao batch size 64 quan trọng

Hot loop generation trên GPU Apple bị **kernel-launch bound chứ không compute bound**:
mỗi acoustic step là ~20 kernel launch nhỏ có cost gần như không đổi theo batch size.
Vì vậy throughput tăng gần tuyến tính theo batch size tới khi GPU bão hòa.
Đo trên M1 với input 10k ký tự:

| `max_batch_size` | RTF |
|---|---:|
| 16 | ~0,04–0,05 |
| 32 | ~0,029 |
| 64 | **~0,018** |

fp16 weights, `mx.compile` và các tối ưu GPU kinh điển khác đã được benchmark và
**không** giúp ích vì cùng lý do. Chi phí memory ở batch 64 khiêm tốn (peak RSS
~0,8 GB trên M1 16 GB); batch lớn hơn không thêm lợi ích cho input thông thường.

## Ghi chú kiến trúc

```
src/vieneu/_v3_turbo_engine/
├── mlx_model.py     backbone semantic kiểu Qwen3 + acoustic decoder bằng MLX
├── mlx_runtime.py   engine generation batched (theo group, xử lý EOS từng row)
└── mlx_codec.py     port MLX của MOSS Audio Tokenizer Nano decoder
```

Các quyết định thiết kế chính, tất cả đều đã validate bằng đo thực tế:

1. **Sampling acoustic chạy trên device** — top-k/top-p với repetition penalty chạy
   trên GPU; không còn đồng bộ GPU↔CPU 15 lần mỗi frame.
2. **Semantic KV cache batched có padding** — các chunk trong group tiến cùng nhau;
   row xong trước được eviction chính xác.
3. **Codec port hoàn toàn sang MLX** — 16× LFQ dequant, 4 causal RoPE transformer với
   context window hữu hạn, patch upsampling, stereo deinterleave. Parity fp32 so với
   PyTorch reference: max diff **4,3e-06**.
4. **Sliding-window attention exact** trong codec theo query chunking — cost tuyến tính
   thay vì quadratic (dense attention làm codec chậm gấp 16x ở độ dài thực tế).
5. **Codec batching right-padded, sort theo độ dài** — exact vì decoder hoàn toàn causal;
   độ dài pad snap theo lưới cố định để kernel/mask cache của MLX luôn nóng.
6. **Codec decode chạy serial sau mỗi generation group** — dùng GPU đồng thời với
   generation chain vốn latency-critical đo chậm hơn ~3x so với chạy riêng.
7. **fp16 activations cho codec** — cùng tốc độ fp32 (latency-bound), nửa memory;
   waveform diff ~1e-3 (-57 dB), thấp xa noise floor của MP3.

## Kiểm chứng

- Output deterministic của batch trùng sequential với correlation waveform ~1.0.
- Parity codec fp32 vs PyTorch reference: max abs diff 4,3e-06 qua mọi stage.
- Codec padded-batch vs single-row: max abs diff 1,6e-06.
- Output end-to-end 10k ký tự không degenerate (peak amplitude ~1,05, đúng duration).

## Giới hạn đã biết

- Lần chạy đầu trong process phải compile Metal kernel theo shape — job dài đầu tiên
  chậm hơn vài giây so với steady state.
- `infer_stream` hiện yield waveform cuối một lần (tương thích API nhưng chưa streaming
  incremental thật).
- Dưới RTF ~0,018 bottleneck còn lại là số kernel launch mỗi acoustic step; muốn nhanh
  hơn cần custom fused Metal kernel (`mx.fast.metal_kernel`) — cố ý để ngoài phạm vi.

## Xử lý sự cố

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| `ImportError: mlx` | `pip install -e ".[mlx]"` — extra chỉ cài trên macOS |
| Codec fallback về ONNX | kiểm tra `VIENEU_MLX_CODEC_BACKEND`; xem log lúc import |
| Job đầu tiên chậm | warm-up compile Metal kernel; các job sau nhanh |
| Áp lực memory với batch quá lớn | giảm `max_batch_size`; 32 an toàn mọi nơi |

## Tích hợp vào service

Backend là thay đổi drop-in ở constructor `Vieneu`. Một integration tham chiếu
(service FastAPI có job queue, encode MP3, giới hạn ký tự theo plan) nằm ở project
companion `vie-voice`; pattern tối thiểu:

```python
tts = Vieneu(mode="v3turbo", backend="mlx", device="mps", max_batch_size=64)
# một instance mỗi process; uvicorn workers=1; kiểm soát concurrency ở job queue
```
