This fork adds SealKV trellis KV quantization to edge0-strata. See [SEALKV.md](https://github.com/Roman-41/Edge0-with-SealKV/blob/main/SEALKV.md) and the reports under [docs/](https://github.com/Roman-41/Edge0-with-SealKV/blob/main/docs/SEALKV_IMPL.md).

This repository is a fork of [Edge0-AI/Edge0](https://github.com/Edge0-AI/Edge0). This is not the original Edge0 repository.

The CUDA kernels are implemented for SM-86 (NVIDIA RTX 30-series), SM-89 (NVIDIA RTX 40-series) and SM-120 (NVIDIA RTX 50-series). SM-120 was measured on Edge0-145B NVFP4. Unit tests for another RTX 30, 40 or 50 card are run with `edge0-strata/tools/run_sealkv_rtx_tests.py` on that machine.

The measured peak on that card used SealKV K4V4, mean bits 8, FP32 GDN state, no MTP, `--spec 2` with suffix draft 3, expert cache 1600, VRAM reserve 256 MiB, PCIe fraction 0.50, resident budget 44 GiB, adaptive cache 4/96/0.7, and `STRATA_EXCHANGE_ROTATE=1`. Those values are in `edge0-strata/edge0/models/edge0-145b.json`. `--expert-cache 1600` with reserve 256 MiB reached 1536 slots and a 3072-token prefill chunk. Serve keeps the adaptive cache: a static cache was slower across turns.

```powershell
$env:EDGE0_145B = "C:\path\to\Edge0-145B-NVFP4"
.\edge0-infer\build\windows\bin\edge0-infer.exe serve --model $env:EDGE0_145B --context 262144
```
