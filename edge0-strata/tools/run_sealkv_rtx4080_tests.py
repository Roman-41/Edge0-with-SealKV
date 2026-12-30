#!/usr/bin/env python3
"""Build and run the SealKV unit tests on an NVIDIA GeForce RTX 4080 (SM-89).

The RTX 5080 measurements in this repository do not cover this card. Run this
script on the RTX 4080 machine after cloning the repository:

    python edge0-strata/tools/run_sealkv_rtx4080_tests.py

The script refuses any GPU that is not an RTX 4080 with compute capability 8.9.
It configures CMake for SM-89, builds the SealKV tests, runs them, and writes
sealkv_rtx4080_report.txt in the repository root.

On Windows, run it from the x64 Native Tools Command Prompt for VS 2022 so
`cl.exe`, `cmake`, `ninja` and `nvcc` are on PATH.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

LLAMA_COMMIT = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
LLAMA_URL = (
    "https://github.com/ggml-org/llama.cpp/archive/"
    f"{LLAMA_COMMIT}.tar.gz"
)
TEST_TARGETS = (
    "test_sealkv_codec",
    "test_qsa_sealkv_parity",
    "test_sealkv_snapshot",
    "test_sealkv_codec_stats",
    "test_qsa_index_fp32",
    "test_gdn_fp16sr",
)
# RTX 4080 has 76 SMs. Split-KV uses max_splits = SM/2 = 38 for n_q = 1.
RTX4080_SM_COUNT = 76


def repo_paths() -> tuple[Path, Path]:
    script = Path(__file__).resolve()
    strata = script.parents[1]
    root = strata.parent
    return root, strata


def run(cmd: list[str], cwd: Path, log: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    log.append("$ " + " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.stdout:
        log.append(proc.stdout.rstrip())
    log.append(f"[exit {proc.returncode}]")
    return proc


def query_gpu() -> dict[str, str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        raise SystemExit("nvidia-smi was not found. Install the NVIDIA driver and put nvidia-smi on PATH.")
    proc = subprocess.run(
        [
            smi,
            "--query-gpu=index,name,compute_cap,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.strip() or "nvidia-smi failed")
    rows = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not rows:
        raise SystemExit("nvidia-smi reported no GPU")
    chosen = None
    for row in rows:
        parts = [p.strip() for p in row.split(",")]
        if len(parts) < 5:
            continue
        name = parts[1]
        cap = parts[2]
        if "4080" in name and cap == "8.9":
            chosen = {
                "index": parts[0],
                "name": name,
                "compute_cap": cap,
                "memory": parts[3],
                "driver": parts[4],
            }
            break
    if chosen is None:
        raise SystemExit(
            "This script requires an NVIDIA GeForce RTX 4080 with compute capability 8.9.\n"
            "Detected GPUs:\n  " + "\n  ".join(rows)
        )
    return chosen


def find_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"{name} was not found on PATH")
    return path


def ensure_llama(strata: Path, log: list[str]) -> Path:
    dest = strata / "third_party" / "llama.cpp"
    marker = dest / "CMakeLists.txt"
    if marker.is_file():
        log.append(f"ggml source already present: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    archive = dest.parent / "llama-source.tar.gz"
    log.append(f"downloading {LLAMA_URL}")
    urllib.request.urlretrieve(LLAMA_URL, archive)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        prefix = members[0].name.split("/")[0] + "/"
        for member in members:
            if not member.name.startswith(prefix):
                continue
            member.name = member.name[len(prefix) :]
            if member.name:
                if sys.version_info >= (3, 12):
                    tar.extract(member, dest, filter="data")
                else:
                    tar.extract(member, dest)
    if not marker.is_file():
        raise SystemExit(f"llama.cpp unpack failed: {marker} is missing")
    log.append(f"unpacked ggml source into {dest}")
    return dest


def test_exe(build: Path, name: str) -> Path:
    exe = build / (name + (".exe" if os.name == "nt" else ""))
    if exe.is_file():
        return exe
    nested = build / "Release" / exe.name
    if nested.is_file():
        return nested
    raise SystemExit(f"built test was not found: {exe}")


def expected_splits(sm: int, n_q: int, n_head_kv: int = 2) -> int:
    total = n_q * n_head_kv
    max_splits = sm // 2
    if max_splits < 2 or total >= max_splits:
        return 1
    splits = (sm + total - 1) // total
    if splits > max_splits:
        splits = max_splits
    if splits < 2:
        splits = 1
    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build-sm89", help="CMake build directory under edge0-strata")
    parser.add_argument("--skip-build", action="store_true", help="run tests from an existing SM-89 build")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    args = parser.parse_args()

    root, strata = repo_paths()
    report_path = root / "sealkv_rtx4080_report.txt"
    log: list[str] = []
    started = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    log.append(f"SealKV RTX 4080 test run started {started}")

    gpu = query_gpu()
    log.append(
        f"GPU {gpu['index']}: {gpu['name']}, compute capability {gpu['compute_cap']}, "
        f"{gpu['memory']}, driver {gpu['driver']}"
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["index"]

    for n_q in (1, 2, 3, 4, 5):
        log.append(
            f"expected split-KV for {RTX4080_SM_COUNT} SMs, n_q={n_q}: "
            f"{expected_splits(RTX4080_SM_COUNT, n_q)}"
        )

    for golden in ("build_z.npy", "build_codes.npy"):
        if not (strata / golden).is_file():
            raise SystemExit(f"missing donor golden {strata / golden}")

    build = strata / args.build_dir
    if not args.skip_build:
        if os.name == "nt" and not shutil.which("cl"):
            raise SystemExit(
                "cl.exe was not found. Open the x64 Native Tools Command Prompt for VS 2022 and run this script again."
            )
        cmake = find_tool("cmake")
        ninja = find_tool("ninja")
        nvcc = shutil.which("nvcc")
        if not nvcc:
            cuda_path = os.environ.get("CUDA_PATH")
            if cuda_path:
                candidate = Path(cuda_path) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
                if candidate.is_file():
                    nvcc = str(candidate)
        if not nvcc:
            raise SystemExit("nvcc was not found. Install CUDA 13 and put its bin directory on PATH.")
        llama = ensure_llama(strata, log)
        configure = [
            cmake,
            "-S",
            str(strata),
            "-B",
            str(build),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_COMPILER={nvcc}",
            "-DCMAKE_CUDA_ARCHITECTURES=89",
            "-DSTRATA_ENABLE_CUDA=ON",
            f"-DSTRATA_GGML_DIR={llama}",
            "-DSTRATA_BUILD_TESTS=ON",
        ]
        if run(configure, strata, log).returncode != 0:
            report_path.write_text("\n".join(log) + "\n", encoding="utf-8")
            print(f"CMake configure failed. Report: {report_path}")
            return 1
        build_cmd = [cmake, "--build", str(build), "--target", *TEST_TARGETS, "-j", str(args.jobs)]
        if run(build_cmd, strata, log).returncode != 0:
            report_path.write_text("\n".join(log) + "\n", encoding="utf-8")
            print(f"Build failed. Report: {report_path}")
            return 1
        log.append(f"ninja: {ninja}")

    failures = 0
    for name in TEST_TARGETS:
        exe = test_exe(build, name)
        proc = run([str(exe)], strata, log)
        text = proc.stdout or ""
        passed = proc.returncode == 0 and "ALL PASSED" in text
        if name == "test_qsa_sealkv_parity" and "sm=76" not in text:
            log.append("FAIL test_qsa_sealkv_parity: prepare did not report sm=76")
            failures += 1
            continue
        if not passed:
            failures += 1
            log.append(f"FAIL {name}")
        else:
            log.append(f"PASS {name}")

    log.append("FAILED" if failures else "ALL SEALKV RTX 4080 TESTS PASSED")
    report_path.write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log[-20:]))
    print(f"Report: {report_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
