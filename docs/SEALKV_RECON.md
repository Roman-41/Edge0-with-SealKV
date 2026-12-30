# Разведка перед правкой (шаг 0.1)

Дата: 2026-12-22. Цель: Edge0-AI/Edge0 `edge0-strata` (форк Strata, merge-base `c62d5e3a`).

## edge0-strata

| Роль | Путь | Сигнатура / заметка |
|---|---|---|
| INT8 KV | `src/kernels/cuda/kv_q8.cu`, `include/strata/kernels/kv_q8.hpp` | `kv_append_q8_step`, scale на 64 |
| Q4_0 KV | `src/kernels/cuda/kv_q4.cu`, `include/strata/kernels/kv_q4.hpp` | `fwht256_inplace_cuda`, 144 B/head |
| page_size | `include/strata/kernels/qsa.hpp` `qsa_real_shapes()` | **page_size = 4** |
| QSA kernels | `src/kernels/cuda/qsa.cu`, `qsa_decode_attn.cu`, `qsa_pattn.cu`, `qsa_prompt_attn.cu` | |
| Indexer | `QsaState::idx_pooled` **FP32**, `idx_raw` FP32 dim 128 | не INT8 в этом форке; не квантовать |
| Состояние слоя | `include/strata/core/layer.hpp` `QsaState` | |
| Decode | `src/core/layer.cpp` `qsa_layer` | RoPE затем append |
| Verify / MTP | `src/core/verify.cpp` | `kv_append_*`, `qsa_decode_attn_batch` |
| Prefill | `src/prefill/prefill.cpp` | chunk append + prompt attn |
| Snapshot | `src/core/conversation_snapshot.cpp` | |
| CLI | `src/program/generate.cpp` `--kv` | default в коде: `fp16` (не менять) |
| CONTRACT | `edge0/CONTRACT` | **5** |
| GDN | `src/kernels/cuda/gdn.cu`, `fused_gdn.cu`, `native_gdn.cu`, `src/prefill/kernels.cu` `gdn_chunk_scan_kernel`, `gdn_tc_prep_kernel` | state FP32; conv_state FP32 |
| Elastic | `ElasticVmmKvPool` / `--kv-grow` | для SealKV выключается |

`kv_q8.cu` / `kv_q4.cu` не переименовывались относительно Strata.

## Донор trellis-kv / qwentin

- Кодек: `vendor/trellis-kv/cuda/kv_trellis_cuda/trellis.cu`, эталон `trellis_kv/reference.py`
- Кодбук: `lloyd_kv12a.f32`, 4096 fp32; LUT fp16 8 KiB
- `kCodebookStd` (RMS fp16 LUT) = **1.097915888** (не константа SealKV L=10)
- Упаковка qwentin: 128 B символов little-endian + prefix byte `n0 | n1<<4`
- Позиции t=254,255: окно 12 бит остаётся внутри 258-nibble потока `[prefix|symbols]`; **wrap mod 1024 нет**, отдельный tail кроме prefix не нужен
- Hadamard: FWHT-256 / 16, знаки RHT задаются SealKV-обвязкой (после partial RoPE)

## SealKV

- `Dao-AILab/sealkv-kv-quant-inference`: sink P=128, window W=256, block B=16
- В этом PR Δ=128 (не paper SEAL_DISTANCE=226)
- BMS: вычитать **деквантованное** среднее

## Железо этой машины

- GPU: NVIDIA GeForce RTX 5080, 16303 MiB
- CUDA: 13.4, cmake 4.2.1, ninja 1.13.2
