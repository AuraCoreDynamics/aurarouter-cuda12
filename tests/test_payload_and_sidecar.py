#!/usr/bin/env python3
"""Unit and branch-payload integrity tests for aurarouter-cuda12."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aurarouter_cuda12 import metadata, payload  # noqa: E402


def test_pack_unpack_verify_and_determinism(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    (stage / exe_name).write_bytes(b"SERVER_BIN" * 500)
    (stage / "ggml-cuda.dll").write_bytes(b"CUDA_KERNEL" * 600)
    (stage / "cublasLt64_12.dll").write_bytes(b"CUBLAS_LT" * 700)
    # Bloat file should be excluded automatically
    (stage / "llama-cli-impl.dll").write_bytes(b"BLOAT_CLI" * 200)

    bin_a = tmp_path / "bin_a"
    bin_b = tmp_path / "bin_b"
    m_a = payload.pack_directory(
        stage,
        bin_a,
        platform_id="win-x64",
        flavor="CUDA 12.4 (sm_86)",
        llama_cpp_build="b13171",
        chunk_size=2048,
    )
    m_b = payload.pack_directory(
        stage,
        bin_b,
        platform_id="win-x64",
        flavor="CUDA 12.4 (sm_86)",
        llama_cpp_build="b13171",
        chunk_size=2048,
    )

    assert m_a["bundle_sha256"] == m_b["bundle_sha256"]
    layer_names = [layer["name"] for layer in m_a["layers"]]
    assert layer_names == ["cuda-runtime", "engine"]
    all_packed_files = [f["name"] for lyr in m_a["layers"] for f in lyr["files"]]
    assert "llama-cli-impl.dll" not in all_packed_files
    assert "cublasLt64_12.dll" in all_packed_files

    res = payload.verify_payload(bin_a, payload.PACKAGE_NAME, "win-x64", verify_hashes=True)
    assert res["status"] == "ok"
    assert res["verified_files"] == 3
    assert (bin_a / exe_name).is_file()

    # Corrupt one chunk and ensure verify_payload rejects it
    first_chunk = bin_a / m_a["layers"][0]["chunks"][0]["file"]
    first_chunk.write_bytes(b"tampered-bytes")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        payload.verify_payload(bin_a, payload.PACKAGE_NAME, "win-x64", verify_hashes=True)


def test_example_profiles_valid_yaml() -> None:
    for name in ("auraconfig.single-gpu.yaml", "auraconfig.cpu-fallback.yaml"):
        cfg = yaml.safe_load((REPO_ROOT / "examples" / name).read_text(encoding="utf-8"))
        assert "models" in cfg and "roles" in cfg
        assert set(["router", "coding", "reasoning", "reviewer"]).issubset(cfg["roles"].keys())


def _has_cuda_driver() -> bool:
    try:
        if sys.platform == "win32":
            ctypes.WinDLL("nvcuda.dll")
        elif sys.platform.startswith("linux"):
            ctypes.CDLL("libcuda.so.1")
        return True
    except OSError:
        return False


def _verify_non_driver_libs_loadable(extracted_dir: Path, cuda_major: int = 12) -> None:
    if sys.platform == "win32":
        lib_names = [
            f"cudart64_{cuda_major}.dll",
            f"cublasLt64_{cuda_major}.dll",
            f"cublas64_{cuda_major}.dll",
            "ggml-base.dll",
            "ggml-cpu.dll",
        ]
    elif sys.platform.startswith("linux"):
        lib_names = [
            f"libcudart.so.{cuda_major}",
            f"libcublasLt.so.{cuda_major}",
            f"libcublas.so.{cuda_major}",
            "libggml-base.so",
        ]
    else:
        return

    for name in lib_names:
        candidates = sorted(extracted_dir.glob(f"{name}*"))
        if not candidates:
            continue
        target = next((c for c in candidates if c.name == name), candidates[0])
        if sys.platform == "win32":
            ctypes.WinDLL(str(target))
        else:
            ctypes.CDLL(str(target))


def test_cli_info_and_branch_binary_smoke() -> None:
    plat = payload.detect_platform()
    bin_dir = REPO_ROOT / "src" / "aurarouter_cuda12" / "bin" / plat
    manifest_file = bin_dir / "payload.manifest.json"
    if not manifest_file.is_file():
        pytest.skip(f"No bundled payload on this branch for {plat} (expected on main)")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["format_version"] == 2
    assert manifest["compression"] == "xz"

    verified = payload.verify_payload(bin_dir, payload.PACKAGE_NAME, plat, verify_hashes=True)
    assert verified["status"] == "ok"

    extracted_dir = Path(verified["extracted_dir"])
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    exe_path = extracted_dir / exe_name
    payload.setup_backend_runtime_environment(extracted_dir)
    _verify_non_driver_libs_loadable(extracted_dir, cuda_major=12)

    proc = subprocess.run([str(exe_path), "--version"], capture_output=True, text=True, timeout=20)
    if _has_cuda_driver():
        assert proc.returncode == 0, proc.stderr
    else:
        if sys.platform == "win32":
            assert proc.returncode in (0, 3221225781, -1073741515), proc.stderr
        else:
            assert proc.returncode == 0 or (
                proc.returncode == 127 and "libcuda.so" in (proc.stderr or "")
            ), proc.stderr
    assert metadata.METADATA["package_name"] == "aurarouter-cuda12"
