# Edge0 with SealKV

This repository is a fork of [Edge0-AI/Edge0](https://github.com/Edge0-AI/Edge0) at commit `42bc83fc72d2d858e7b63bf41aabd157147bb260` (2026-12-24), the latest `main` at the time of the fork. The `edge0-strata` engine is supplemented with SealKV: trellis KV-cache quantization (`--kv sealkv_k4v4`) and optional FP16 stochastic-rounding GDN state (`--dstate fp16sr`).

Default `--kv` and the Edge0 launch contract are unchanged. SealKV is opt-in.

## What was added

- Codec and packing: `edge0-strata/src/kernels/cuda/kv_sealkv_codec.cu`, `kv_sealkv.cu`
- Split-KV attention: `edge0-strata/src/kernels/cuda/qsa_sealkv_k4v4_attn.cu`
- Engine wiring: QSA layer, prefill, verify, conversation snapshot, CLI `--kv sealkv_k4v4` and `--sealkv-mean-bits`
- GDN `fp16sr`: `edge0-strata/src/kernels/cuda/gdn_fp16sr.cu`
- Unit tests: `test_sealkv_codec`, `test_qsa_sealkv_parity`, `test_sealkv_snapshot`, `test_sealkv_codec_stats`, `test_gdn_fp16sr`, `test_qsa_index_fp32`

Build the engine as in [edge0-strata/EDGE0.md](edge0-strata/EDGE0.md). After a CUDA build, the SealKV tests are ordinary CTest targets.

Example decode flags used in the reports:

```
--kv sealkv_k4v4 --sealkv-mean-bits 8 --dstate fp32
```

## Reports

| Document | Contents |
|---|---|
| [docs/SEALKV_RECON.md](docs/SEALKV_RECON.md) | Source map of Edge0 KV, QSA, GDN and the trellis donor |
| [docs/SEALKV_IMPL.md](docs/SEALKV_IMPL.md) | Implementation notes and unit-test results |
| [docs/GATE34_REPORT.md](docs/GATE34_REPORT.md) | Gate 3–4 quality and speed on Edge0-145B, RTX 5080 |
| [docs/NEW_CHECKS_REPORT.md](docs/NEW_CHECKS_REPORT.md) | Follow-up checks: 256K agentic decode, serve, VRAM, spec windows |
| [docs/prefill_cpp_sealkv_diff.txt](docs/prefill_cpp_sealkv_diff.txt) | Prefill path changes for SealKV subchunks |

The measurements were taken on an NVIDIA GeForce RTX 5080 with Edge0-145B-NVFP4. They are not a substitute for a run on another card.

RTX 30-series (SM-86), RTX 40-series (SM-89) and RTX 50-series (SM-120) use the same SealKV kernels. Split-KV reads the device SM count, so decode fills that card: 28 SMs on an RTX 3060, 76 on an RTX 4080, 128 on an RTX 4090, 84 on an RTX 5080, 170 on an RTX 5090. Build the card with `-DCMAKE_CUDA_ARCHITECTURES=86`, `89` or `120`, then run:

```
python edge0-strata/tools/run_sealkv_rtx_tests.py
```

The script checks that the GPU is a GeForce RTX 30, 40 or 50 card, builds the SealKV tests for that architecture, and writes `sealkv_rtx_report.txt`. The RTX 4080 entry point remains `python edge0-strata/tools/run_sealkv_rtx4080_tests.py`.
