#!/usr/bin/env python3
"""Deterministic multi-architecture CUDA build & branch-update script for aurarouter-cuda12.

1. Resolves the target ggml-org/llama.cpp `bXXXX` release tag (explicit `--tag` or GitHub API).
2. Compares against `llama_cpp_build` in `src/aurarouter_cuda12/metadata.py`.
3. In `--dry-run` mode, validates prerequisites (`git`, `cmake`, `nvcc`/CUDA toolkit),
   target branches, and planned metadata updates without cloning, compiling, or pushing.
4. Otherwise, builds `llama-server` per architecture, validates all required runtime
   artifacts are staged, streams `payload.tar.gz` into <95 MB chunks, updates metadata on
   each `sm_<arch>` branch, commits only build/metadata paths, and restores `main`.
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
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from aurarouter_cuda12.payload import pack_directory  # noqa: E402
PKG_NAME = "aurarouter-cuda12"
PKG_MOD = "aurarouter_cuda12"
CUDA_MAJOR = 12
CUDA_LABEL = "CUDA 12.4"
ARCHES = ["75", "80", "86", "89", "90"]
CHUNK_SIZE = 95 * 1024 * 1024
EXCLUDED_SUBSTRINGS = (
    "cli-impl",
    "bench-impl",
    "perplexity-impl",
    "quantize-impl",
    "completion-impl",
    "fit-params-impl",
)


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def normalize_arch(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned.startswith("sm_"):
        cleaned = cleaned[3:]
    if not cleaned.isdigit():
        raise ValueError(f"Invalid CUDA architecture '{raw}'. Expected numeric e.g. '86' or 'sm_86'.")
    return cleaned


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


def compute_metadata_updates(tag: str, arch: str) -> dict[str, tuple[str, str]]:
    build_num = tag.lstrip("b")
    version = f"0.5.{build_num}"
    pyproject_old = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    pyproject_new = re.sub(
        r'version\s*=\s*"[^"]+"', f'version = "{version}"', pyproject_old, count=1
    )

    recipe_old = (REPO_ROOT / "recipe" / "meta.yaml").read_text(encoding="utf-8")
    recipe_new = re.sub(
        r'\{% set version = "[^"]+" %\}',
        f'{{% set version = "{version}" %}}',
        recipe_old,
        count=1,
    )

    meta_old = (REPO_ROOT / "src" / PKG_MOD / "metadata.py").read_text(encoding="utf-8")
    meta_new = re.sub(r'"llama_cpp_build"\s*:\s*"[^"]+"', f'"llama_cpp_build": "{tag}"', meta_old)
    meta_new = re.sub(
        r'"flavor"\s*:\s*"[^"]+"',
        f'"flavor": "{CUDA_LABEL} (sm_{arch})"',
        meta_new,
    )
    return {
        "pyproject.toml": (pyproject_old, pyproject_new),
        "recipe/meta.yaml": (recipe_old, recipe_new),
        f"src/{PKG_MOD}/metadata.py": (meta_old, meta_new),
    }


def update_version_files(tag: str, arch: str) -> None:
    for rel_path, (_, new_text) in compute_metadata_updates(tag, arch).items():
        (REPO_ROOT / rel_path).write_text(new_text, encoding="utf-8")


def package_and_split(
    stage_dir: Path,
    bin_dir: Path,
    *,
    plat: str,
    arch: str,
    target_tag: str,
) -> None:
    """Pack staged binaries into v2 layered XZ payload in bin_dir."""
    pack_directory(
        stage_dir,
        bin_dir,
        platform_id=plat,
        flavor=f"{CUDA_LABEL} (sm_{arch})",
        llama_cpp_build=target_tag,
    )


def required_artifacts() -> list[str]:
    if sys.platform == "win32":
        return [
            "llama-server.exe",
            "ggml-cuda.dll",
            f"cudart64_{CUDA_MAJOR}.dll",
            f"cublas64_{CUDA_MAJOR}.dll",
            f"cublasLt64_{CUDA_MAJOR}.dll",
        ]
    return [
        "llama-server",
        "libggml-cuda.so",
        f"libcudart.so.{CUDA_MAJOR}",
        f"libcublas.so.{CUDA_MAJOR}",
        f"libcublasLt.so.{CUDA_MAJOR}",
    ]


def validate_staged_artifacts(stage_dir: Path) -> None:
    present = {f.name for f in stage_dir.iterdir() if f.is_file()}
    missing = [
        name
        for name in required_artifacts()
        if not any(p == name or p.startswith(f"{name}.") for p in present)
    ]
    if missing:
        raise RuntimeError(
            f"Missing required runtime artifacts in {stage_dir}: {', '.join(missing)}"
        )


def stage_cuda_runtime_libs(cuda_path: Path, stage_dir: Path) -> None:
    if sys.platform == "win32":
        search_dirs = [
            cuda_path / "bin" / "x64",
            cuda_path / "bin",
            cuda_path / "Library" / "bin",
            cuda_path.parent / "Library" / "bin",
        ]
        names = (
            f"cudart64_{CUDA_MAJOR}.dll",
            f"cublas64_{CUDA_MAJOR}.dll",
            f"cublasLt64_{CUDA_MAJOR}.dll",
        )
        lib_dir = next(
            (d for d in search_dirs if d.exists() and any(d.glob(f"{names[0]}*"))),
            next((d for d in search_dirs if d.exists()), search_dirs[0]),
        )
    else:
        search_dirs = [
            cuda_path / "lib64",
            cuda_path / "targets" / "x86_64-linux" / "lib",
            cuda_path / "lib",
        ]
        names = (
            f"libcudart.so.{CUDA_MAJOR}",
            f"libcublas.so.{CUDA_MAJOR}",
            f"libcublasLt.so.{CUDA_MAJOR}",
        )
        lib_dir = next(
            (d for d in search_dirs if d.exists() and any(d.glob(f"{names[0]}*"))),
            next((d for d in search_dirs if d.exists()), search_dirs[0]),
        )

    if not lib_dir.exists():
        raise RuntimeError(f"CUDA runtime directory not found: {lib_dir}")

    for name in names:
        candidates = sorted(lib_dir.glob(f"{name}*"))
        if not candidates:
            raise RuntimeError(f"Required CUDA runtime library not found: {lib_dir / name}")
        for candidate in candidates:
            dest = stage_dir / candidate.name
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            if sys.platform != "win32" and candidate.is_symlink():
                os.symlink(os.readlink(candidate), dest)
            elif candidate.is_file():
                shutil.copy2(candidate, dest, follow_symlinks=(sys.platform == "win32"))


def check_prerequisites(cuda_path: Path) -> dict[str, str]:
    git_bin = shutil.which("git")
    cmake_bin = shutil.which("cmake")
    nvcc_bin = shutil.which("nvcc")
    if not nvcc_bin and cuda_path:
        candidate = cuda_path / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
        if candidate.exists():
            nvcc_bin = str(candidate)
    return {
        "git": git_bin or "MISSING",
        "cmake": cmake_bin or "MISSING",
        "nvcc": nvcc_bin or "MISSING",
        "CUDA_PATH": str(cuda_path) if str(cuda_path) not in ("", ".") else "UNSET",
    }


def _git_output(args: list[str]) -> str:
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Build all CUDA arch branches for {PKG_NAME}")
    parser.add_argument("--tag", help="Explicit llama.cpp tag (e.g. b13171)")
    parser.add_argument("--arches", nargs="+", default=ARCHES, help="CUDA architectures to build")
    parser.add_argument("--force", action="store_true", help="Build even if tag matches metadata.py")
    parser.add_argument("--dry-run", action="store_true", help="Validate prerequisites and print plan without building or pushing")
    parser.add_argument(
        "--clean-untracked-bin",
        action="store_true",
        help="Allow removing untracked files under src/<pkg>/bin/ before staging new payloads",
    )
    args = parser.parse_args()

    arches = [normalize_arch(a) for a in args.arches]
    current_tag = get_current_build()
    target_tag = args.tag or (current_tag if args.dry_run and current_tag else get_latest_llamacpp_tag())
    plat = "win-x64" if sys.platform == "win32" else "linux-x64"
    cuda_env = os.environ.get("CUDA_PATH", "").strip()
    cuda_path = Path(cuda_env) if cuda_env else Path()

    print(f"Package: {PKG_NAME} ({CUDA_LABEL})")
    print(f"Current build: {current_tag or 'unknown'} | Target tag: {target_tag}")
    print(f"Platform: {plat} | Target branches: {', '.join(f'sm_{a}' for a in arches)}")

    prereqs = check_prerequisites(cuda_path)
    print(f"Prerequisites: {json.dumps(prereqs)}")

    untracked_bin = _git_output(
        ["ls-files", "--others", "--exclude-standard", "--", f"src/{PKG_MOD}/bin"]
    )
    if args.dry_run:
        dirty = _git_output(["status", "--short", "--untracked-files=no"])
        branches = _git_output(["branch", "-a"])
        print(f"Tracked working tree dirty: {bool(dirty)}")
        if dirty:
            print(dirty)
        if untracked_bin:
            print(f"Untracked files under src/{PKG_MOD}/bin/ detected:")
            print(untracked_bin)
            print(
                f"  [dry-run] Real builds will refuse unless moved/cleaned or --clean-untracked-bin is passed."
            )
        else:
            print(f"Untracked files under src/{PKG_MOD}/bin/: none")
        print("Existing branches:")
        print(branches)
        for arch in arches:
            updates = compute_metadata_updates(target_tag, arch)
            changed = [p for p, (old, new) in updates.items() if old != new]
            print(
                f"  [dry-run] sm_{arch}: CMAKE_CUDA_ARCHITECTURES={arch} | "
                f"metadata changes: {', '.join(changed) if changed else 'none'}"
            )
        missing_tools = [k for k in ("git", "cmake", "nvcc") if prereqs[k] == "MISSING"]
        if missing_tools:
            print(f"[dry-run] Note: missing build tools on PATH: {', '.join(missing_tools)}")
        print("[dry-run] Completed with zero clones, builds, file writes, or pushes.")
        return 0

    if target_tag == current_tag and not args.force:
        print("Already up to date. Use --force to rebuild.")
        return 0

    missing_tools = [k for k in ("git", "cmake", "nvcc") if prereqs[k] == "MISSING"]
    if missing_tools:
        raise RuntimeError(f"Missing required build tools: {', '.join(missing_tools)}")

    dirty = _git_output(["status", "--short", "--untracked-files=no"])
    if dirty:
        raise RuntimeError(f"Refusing to switch branches with dirty tracked files:\n{dirty}")

    if untracked_bin and not args.clean_untracked_bin:
        raise RuntimeError(
            f"Refusing to overwrite untracked files under src/{PKG_MOD}/bin/:\n"
            f"{untracked_bin}\n"
            "Move/clean them first, or re-run with --clean-untracked-bin."
        )
    if untracked_bin and args.clean_untracked_bin:
        bin_root = REPO_ROOT / "src" / PKG_MOD / "bin"
        if bin_root.exists():
            shutil.rmtree(bin_root)

    original_branch = _git_output(["branch", "--show-current"]) or "main"

    with tempfile.TemporaryDirectory(prefix="llamacpp_build_") as tmp:
        src_dir = Path(tmp) / "llama.cpp"
        run([
            "git", "clone", "--depth", "1", "--branch", target_tag,
            "https://github.com/ggml-org/llama.cpp.git", str(src_dir),
        ])

        on_temp_branch = False
        build_succeeded = False
        try:
            for arch in arches:
                branch = f"sm_{arch}"
                build_dir = Path(tmp) / f"build_{branch}"
                stage_dir = Path(tmp) / f"stage_{branch}"
                stage_dir.mkdir(parents=True, exist_ok=True)

                cmake_args = [
                    "cmake", "-S", str(src_dir), "-B", str(build_dir),
                    "-DGGML_CUDA=ON",
                    f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
                    "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
                    "-DBUILD_SHARED_LIBS=ON",
                    "-DLLAMA_CURL=OFF",
                    "-DLLAMA_OPENSSL=OFF",
                    "-DLLAMA_BUILD_TESTS=OFF",
                ]
                if sys.platform == "win32":
                    cmake_args.append(
                        "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler -Xcompiler=/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
                    )
                if os.environ.get("CMAKE_GENERATOR", "").strip().lower() == "ninja":
                    cmake_args.append("-DCMAKE_BUILD_TYPE=Release")
                if sys.platform != "win32":
                    cmake_args.extend([
                        "-DCMAKE_BUILD_RPATH=$ORIGIN",
                        "-DCMAKE_INSTALL_RPATH=$ORIGIN",
                        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
                    ])
                run(cmake_args)
                run([
                    "cmake", "--build", str(build_dir),
                    "--target", "llama-server", "--config", "Release", "-j",
                ])

                for pattern in ("llama-server.exe", "llama-server", "*.dll", "*.so*"):
                    for f in build_dir.rglob(pattern):
                        if any(x in f.name for x in EXCLUDED_SUBSTRINGS):
                            continue
                        if sys.platform != "win32" and (f.name == "libcuda.so" or f.name.startswith("libcuda.so.")):
                            continue
                        dest = stage_dir / f.name
                        if sys.platform != "win32" and f.is_symlink():
                            if dest.exists() or dest.is_symlink():
                                dest.unlink()
                            os.symlink(os.readlink(f), dest)
                        elif f.is_file():
                            shutil.copy2(f, dest, follow_symlinks=(sys.platform == "win32"))

                if cuda_env:
                    stage_cuda_runtime_libs(cuda_path, stage_dir)
                if sys.platform != "win32":
                    strip_bin = shutil.which("strip")
                    if strip_bin:
                        for item in stage_dir.iterdir():
                            if item.is_file() and not item.is_symlink():
                                if item.name == "llama-server" or ".so" in item.name:
                                    subprocess.run([strip_bin, "--strip-unneeded", str(item)], check=False)
                validate_staged_artifacts(stage_dir)

                other_plat = "linux-x64" if plat == "win-x64" else "win-x64"
                other_rel_bin_dir = f"src/{PKG_MOD}/bin/{other_plat}"
                fetch_ok = (
                    subprocess.run(
                        ["git", "-C", str(REPO_ROOT), "fetch", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}"],
                        check=False,
                    ).returncode
                    == 0
                )

                run(["git", "-C", str(REPO_ROOT), "checkout", "-B", branch, original_branch])
                on_temp_branch = True

                if fetch_ok:
                    subprocess.run(
                        ["git", "-C", str(REPO_ROOT), "checkout", "FETCH_HEAD", "--", other_rel_bin_dir],
                        check=False,
                        stderr=subprocess.DEVNULL,
                    )

                rel_bin_dir = Path("src") / PKG_MOD / "bin" / plat
                package_and_split(
                    stage_dir,
                    REPO_ROOT / rel_bin_dir,
                    plat=plat,
                    arch=arch,
                    target_tag=target_tag,
                )
                update_version_files(target_tag, arch)
                add_paths = [
                    "pyproject.toml",
                    "recipe/meta.yaml",
                    f"src/{PKG_MOD}/metadata.py",
                    str(rel_bin_dir),
                ]
                if (REPO_ROOT / other_rel_bin_dir).exists():
                    add_paths.append(other_rel_bin_dir)
                run(["git", "-C", str(REPO_ROOT), "add", *add_paths])
                run([
                    "git", "-C", str(REPO_ROOT), "commit",
                    "-m", f"Build {target_tag} for {branch} ({plat})",
                ])
                for attempt in range(1, 4):
                    push_res = subprocess.run(
                        [
                            "git", "-C", str(REPO_ROOT), "push",
                            "--force-with-lease", "-u", "origin", branch,
                        ],
                        check=False,
                    )
                    if push_res.returncode == 0:
                        break
                    if attempt == 3:
                        raise subprocess.CalledProcessError(push_res.returncode, push_res.args)
                    time.sleep(2 * attempt)
                    subprocess.run(["git", "-C", str(REPO_ROOT), "fetch", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}"], check=False)
            build_succeeded = True
        finally:
            if not build_succeeded and on_temp_branch:
                run(["git", "-C", str(REPO_ROOT), "reset", "--hard"])
                run(["git", "-C", str(REPO_ROOT), "checkout", "-f", original_branch])
            elif on_temp_branch:
                run(["git", "-C", str(REPO_ROOT), "checkout", original_branch])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
