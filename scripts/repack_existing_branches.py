#!/usr/bin/env python3
"""Repack existing v1 payload.tar.gz.* sm_<arch> branches into layered v2 .tar.xz + sync main code."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aurarouter_cuda12.payload import pack_directory  # noqa: E402

PKG_MOD = "aurarouter_cuda12"
ARCHES = ["75", "80", "86", "89", "90"]


def run(cmd: list[str]) -> str:
    print(f"+ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    return res.stdout.strip()


def _extract_v1_from_tree(branch_ref: str, plat: str, stage_dir: Path) -> bool:
    rel_dir = f"src/{PKG_MOD}/bin/{plat}"
    ls = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-tree", "--name-only", branch_ref, f"{rel_dir}/"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    if not ls:
        return False

    gz_blobs = sorted(p for p in ls if Path(p).name == "payload.tar.gz" or ".tar.gz." in p)
    if not gz_blobs:
        return False

    raw_gz = bytearray()
    for blob_path in gz_blobs:
        blob = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "show", f"{branch_ref}:{blob_path}"]
        )
        raw_gz.extend(blob)

    with tarfile.open(fileobj=io.BytesIO(bytes(raw_gz)), mode="r:gz") as tf:
        tf.extractall(stage_dir, filter="data")
    return True


def _branch_tag_from_tree(branch_ref: str) -> str:
    meta_src = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"{branch_ref}:src/{PKG_MOD}/metadata.py"],
        text=True,
    )
    m = re.search(r'"llama_cpp_build"\s*:\s*"([^"]+)"', meta_src)
    return m.group(1) if m else "b13171"


def main() -> int:
    parser = argparse.ArgumentParser(description="Repack v1 sm_* branches to v2 layered XZ")
    parser.add_argument("--arches", nargs="+", default=ARCHES)
    parser.add_argument("--platform", default="win-x64")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    dirty = run(["git", "status", "--short", "--untracked-files=no"])
    if dirty:
        raise RuntimeError(f"Refusing to repack with dirty tracked files:\n{dirty}")

    original_branch = run(["git", "branch", "--show-current"]) or "main"
    from build_all_arches import update_version_files

    try:
        for arch in args.arches:
            branch = f"sm_{arch}"
            run(["git", "fetch", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}"])
            tag = _branch_tag_from_tree("FETCH_HEAD")
            rel_bin_dir = Path("src") / PKG_MOD / "bin" / args.platform
            other_plat = "linux-x64" if args.platform == "win-x64" else "win-x64"
            other_rel_bin_dir = Path("src") / PKG_MOD / "bin" / other_plat

            # Fast-path: prefer remote FETCH_HEAD v2 payload if present, else local branch v2
            remote_v2 = (
                subprocess.run(
                    ["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"FETCH_HEAD:{rel_bin_dir.as_posix()}/payload.manifest.json"],
                    check=False,
                    stderr=subprocess.DEVNULL,
                ).returncode
                == 0
            )
            local_v2 = (
                subprocess.run(
                    ["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"{branch}:{rel_bin_dir.as_posix()}/payload.manifest.json"],
                    check=False,
                    stderr=subprocess.DEVNULL,
                ).returncode
                == 0
            )
            source_ref = "FETCH_HEAD" if remote_v2 else (run(["git", "rev-parse", branch]) if local_v2 else None)
            if source_ref is not None:
                run(["git", "checkout", "-B", branch, original_branch])
                run(["git", "checkout", source_ref, "--", str(rel_bin_dir)])
                has_other = (
                    subprocess.run(
                        ["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"FETCH_HEAD:{other_rel_bin_dir.as_posix()}/payload.manifest.json"],
                        check=False,
                        stderr=subprocess.DEVNULL,
                    ).returncode
                    == 0
                )
                if has_other:
                    run(["git", "checkout", "FETCH_HEAD", "--", str(other_rel_bin_dir)])
                manifest = json.loads((REPO_ROOT / rel_bin_dir / "payload.manifest.json").read_text(encoding="utf-8"))
                update_version_files(tag, arch)
                add_paths = [
                    "pyproject.toml",
                    "recipe/meta.yaml",
                    f"src/{PKG_MOD}/metadata.py",
                    str(rel_bin_dir),
                ]
                if has_other:
                    add_paths.append(str(other_rel_bin_dir))
                run(["git", "add", *add_paths])
                run(["git", "commit", "-m", f"chore(payload): sync {tag} {branch} ({args.platform})"])
                print(
                    f"Synced v2 {branch} (from {source_ref[:10]}): bundle_sha256={manifest['bundle_sha256'][:12]} | "
                    + ", ".join(
                        f"{l['name']}={l['compressed_bytes']/1024/1024:.1f}MiB"
                        for l in manifest["layers"]
                    )
                )
                if args.push:
                    run(["git", "push", "--force-with-lease", "-u", "origin", branch])
                continue

            with tempfile.TemporaryDirectory(prefix=f"repack_{branch}_") as tmp_str:
                stage_dir = Path(tmp_str) / "stage"
                stage_dir.mkdir(parents=True, exist_ok=True)
                if not _extract_v1_from_tree("FETCH_HEAD", args.platform, stage_dir):
                    print(f"Skipping {branch}: no v1 payload found for {args.platform}")
                    continue

                run(["git", "checkout", "-B", branch, original_branch])
                manifest = pack_directory(
                    stage_dir,
                    REPO_ROOT / rel_bin_dir,
                    platform_id=args.platform,
                    flavor=f"CUDA 12.4 ({branch})",
                    llama_cpp_build=tag,
                )
                update_version_files(tag, arch)
                run([
                    "git",
                    "add",
                    "pyproject.toml",
                    "recipe/meta.yaml",
                    f"src/{PKG_MOD}/metadata.py",
                    str(rel_bin_dir),
                ])
                run(["git", "commit", "-m", f"chore(payload): repack {tag} {branch} ({args.platform}) to layered v2 XZ"])
                print(
                    f"Repacked {branch}: bundle_sha256={manifest['bundle_sha256'][:12]} | "
                    + ", ".join(
                        f"{l['name']}={l['compressed_bytes']/1024/1024:.1f}MiB"
                        for l in manifest["layers"]
                    )
                )
                if args.push:
                    run(["git", "push", "--force-with-lease", "-u", "origin", branch])
    finally:
        run(["git", "checkout", "-f", original_branch])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
