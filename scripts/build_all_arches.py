#!/usr/bin/env python3
"""Deterministic multi-architecture CUDA build & branch-update script for aurarouter-cuda12.

1. Checks GitHub for the latest ggml-org/llama.cpp `bXXXX` release tag.
2. Compares against `llama_cpp_build` in `src/aurarouter_cuda12/metadata.py`.
3. If newer (or `--force`), compiles `llama-server` for each target CUDA architecture
   (cross-compiling via `CMAKE_CUDA_ARCHITECTURES` — no target GPU hardware required),
   packages + splits `payload.tar.gz` into <95 MB chunks, updates `pyproject.toml`,
   `recipe/meta.yaml`, and `metadata.py` on each `sm_<arch>` branch, commits, and pushes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_NAME = "aurarouter-cuda12"
PKG_MOD = "aurarouter_cuda12"
ARCHES = ["75", "80", "86", "89", "90"]
CHUNK_SIZE = 95 * 1024 * 1024


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def get_latest_llamacpp_tag() -> str:
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers={"User-Agent": PKG_NAME},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
    for rel in releases:
        tag = rel.get("tag_name", "")
        if re.fullmatch(r"b\d+", tag):
            return tag
    raise RuntimeError("Could not find a bXXXX release tag in ggml-org/llama.cpp")


def get_current_build() -> str:
    meta_text = (REPO_ROOT / "src" / PKG_MOD / "metadata.py").read_text(encoding="utf-8")
    m = re.search(r'"llama_cpp_build"\s*:\s*"([^"]+)"', meta_text)
    return m.group(1) if m else ""


def update_version_files(tag: str, arch: str) -> None:
    build_num = tag.lstrip("b")
    version = f"0.5.{build_num}"

    pyproject = REPO_ROOT / "pyproject.toml"
    pyproject.write_text(
        re.sub(r'version\s*=\s*"[^"]+"', f'version = "{version}"', pyproject.read_text(encoding="utf-8")),
        encoding="utf-8",
    )

    recipe = REPO_ROOT / "recipe" / "meta.yaml"
    recipe.write_text(
        re.sub(r'\{% set version = "[^"]+" %\}', f'{{% set version = "{version}" %}}', recipe.read_text(encoding="utf-8")),
        encoding="utf-8",
    )

    meta = REPO_ROOT / "src" / PKG_MOD / "metadata.py"
    text = meta.read_text(encoding="utf-8")
    text = re.sub(r'"llama_cpp_build"\s*:\s*"[^"]+"', f'"llama_cpp_build": "{tag}"', text)
    text = re.sub(r'"flavor"\s*:\s*"[^"]+"', f'"flavor": "CUDA 12.4 (sm_{arch})"', text)
    meta.write_text(text, encoding="utf-8")


def package_and_split(stage_dir: Path, bin_dir: Path) -> None:
    if bin_dir.exists():
        shutil.rmtree(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)

    archive = bin_dir / "payload.tar.gz"
    files = [f for f in stage_dir.iterdir() if f.is_file()]
    with tarfile.open(archive, "w:gz", compresslevel=9) as tf:
        for f in files:
            tf.add(f, arcname=f.name)

    data = archive.read_bytes()
    if len(data) > CHUNK_SIZE:
        for i in range(0, len(data), CHUNK_SIZE):
            (bin_dir / f"payload.tar.gz.{i // CHUNK_SIZE:02d}").write_bytes(data[i : i + CHUNK_SIZE])
        archive.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Build all CUDA arch branches for {PKG_NAME}")
    parser.add_argument("--tag", help="Explicit llama.cpp tag (e.g. b13171)")
    parser.add_argument("--arches", nargs="+", default=ARCHES, help="CUDA architectures to build")
    parser.add_argument("--force", action="store_true", help="Build even if tag matches metadata.py")
    parser.add_argument("--dry-run", action="store_true", help="Skip git commit/push")
    args = parser.parse_args()

    target_tag = args.tag or get_latest_llamacpp_tag()
    current_tag = get_current_build()
    print(f"Current build: {current_tag} | Target tag: {target_tag}")

    if target_tag == current_tag and not args.force:
        print("Already up to date. Use --force to rebuild.")
        return 0

    plat = "win-x64" if sys.platform == "win32" else "linux-x64"
    cuda_path = Path(os.environ.get("CUDA_PATH", ""))

    with tempfile.TemporaryDirectory(prefix="llamacpp_build_") as tmp:
        src_dir = Path(tmp) / "llama.cpp"
        run(["git", "clone", "--depth", "1", "--branch", target_tag, "https://github.com/ggml-org/llama.cpp.git", str(src_dir)])

        for arch in args.arches:
            branch = f"sm_{arch}"
            build_dir = Path(tmp) / f"build_{branch}"
            stage_dir = Path(tmp) / f"stage_{branch}"
            stage_dir.mkdir(parents=True, exist_ok=True)

            run([
                "cmake", "-S", str(src_dir), "-B", str(build_dir),
                "-DGGML_CUDA=ON",
                f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
                "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
                "-DBUILD_SHARED_LIBS=ON",
            ])
            run(["cmake", "--build", str(build_dir), "--target", "llama-server", "--config", "Release", "-j"])

            for pattern in ("llama-server.exe", "llama-server", "*.dll", "*.so*"):
                for f in build_dir.rglob(pattern):
                    if f.is_file() and not any(x in f.name for x in ("cli-impl", "bench-impl", "perplexity-impl", "quantize-impl", "completion-impl", "fit-params-impl")):
                        shutil.copy2(f, stage_dir / f.name)

            if sys.platform == "win32" and (cuda_path / "bin").exists():
                for dll in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"):
                    src_dll = cuda_path / "bin" / dll
                    if src_dll.exists():
                        shutil.copy2(src_dll, stage_dir / dll)

            if not args.dry_run:
                run(["git", "-C", str(REPO_ROOT), "checkout", "-B", branch, "main"])
                package_and_split(stage_dir, REPO_ROOT / "src" / PKG_MOD / "bin" / plat)
                update_version_files(target_tag, arch)
                run(["git", "-C", str(REPO_ROOT), "add", "-A"])
                run(["git", "-C", str(REPO_ROOT), "commit", "-m", f"Build {target_tag} for {branch}"])
                run(["git", "-C", str(REPO_ROOT), "push", "-u", "origin", branch])

        if not args.dry_run:
            run(["git", "-C", str(REPO_ROOT), "checkout", "main"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

