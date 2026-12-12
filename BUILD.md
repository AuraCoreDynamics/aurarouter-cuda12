# Custom Build & Packaging Guide (`aurarouter-cuda12`)

This repository uses a **branch-per-architecture** model (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, etc.) so each branch stays minimal and targets a single NVIDIA compute capability.

## 1. Custom-Compile `llama.cpp`
Checkout `ggml-org/llama.cpp` at the target release tag (e.g., `b13171`) and build only `llama-server` for the branch's target architecture:

```bash
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DBUILD_SHARED_LIBS=ON
cmake --build build --target llama-server --config Release -j
```

## 2. Stage Runtime Binaries
Copy only the runtime-required files into `src/aurarouter_cuda12/bin/<plat>/`:
- `llama-server.exe` (or `llama-server` on Linux)
- `llama-server-impl.dll`, `llama.dll`, `llama-common.dll`, `mtmd.dll`
- `ggml.dll`, `ggml-base.dll`, `ggml-cpu-*.dll`, `ggml-cuda.dll`
- `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`

## 3. Compress & Split (`<95 MB` chunks for GitHub)
```python
import tarfile
from pathlib import Path

bin_dir = Path("src/aurarouter_cuda12/bin/win-x64")
archive = bin_dir / "payload.tar.gz"
files = [f for f in bin_dir.iterdir() if f.is_file() and not f.name.startswith("payload.tar")]

with tarfile.open(archive, "w:gz", compresslevel=9) as tf:
    for f in files:
        tf.add(f, arcname=f.name)

data = archive.read_bytes()
chunk_size = 95 * 1024 * 1024
if len(data) > chunk_size:
    for i in range(0, len(data), chunk_size):
        (bin_dir / f"payload.tar.gz.{i // chunk_size:02d}").write_bytes(data[i:i + chunk_size])
    archive.unlink()

for f in files:
    f.unlink()
```

`__init__.py` automatically reassembles and extracts `payload.tar.gz*` lazily on first `get_bin_dir()` call.

## 4. Update Metadata Explicitly (No CI Injection)
Update `pyproject.toml`, `recipe/meta.yaml`, and `src/aurarouter_cuda12/metadata.py` directly on the branch before committing.

