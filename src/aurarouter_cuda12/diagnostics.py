"""Diagnostics for the AuraRouter CUDA 12.4 backend."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import get_bin_dir


def _stdlib_run_cuda_diagnostic(bin_dir: Path, cuda_major: int = 12) -> dict[str, Any]:
    gpu_present = False
    driver_version = "Unknown"
    vram_total_mb = 0
    vram_free_mb = 0
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        parts = [p.strip() for p in smi.strip().splitlines()[0].split(",")]
        if len(parts) >= 3:
            gpu_present = True
            driver_version = parts[0]
            vram_total_mb = max(0, int(parts[1]))
            vram_free_mb = max(0, int(parts[2]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass

    results: dict[str, Any] = {
        "gpu_present": gpu_present,
        "driver_version": driver_version,
        "dll_load_status": "Not Tested",
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
    }
    if sys.platform == "win32":
        lib_name = f"cudart64_{cuda_major}.dll"
        loader = getattr(ctypes, "WinDLL", ctypes.CDLL)
    elif sys.platform == "linux":
        lib_name = f"libcudart.so.{cuda_major}"
        loader = ctypes.CDLL
    else:
        results["dll_load_status"] = f"Unsupported platform: {sys.platform}"
        return results

    lib_path = bin_dir / lib_name
    if not lib_path.exists():
        results["dll_load_status"] = f"Missing: {lib_name}"
        return results
    try:
        loader(str(lib_path))
        results["dll_load_status"] = "Success"
    except OSError as exc:
        results["dll_load_status"] = f"Error: {exc}"
    return results


def run_diagnostic() -> dict[str, Any]:
    """Verify that the NVIDIA GPU and CUDA 12 runtime library are available."""
    bin_dir = get_bin_dir()
    try:
        from aurarouter.backend_runtime import run_cuda_diagnostic

        return run_cuda_diagnostic(bin_dir, cuda_major=12)
    except ImportError:
        return _stdlib_run_cuda_diagnostic(bin_dir, cuda_major=12)
