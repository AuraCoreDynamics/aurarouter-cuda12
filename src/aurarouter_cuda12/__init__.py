\"\"\"AuraRouter CUDA 12.4 Backend Package.

This is a **binary backend**, not an MCP provider.  It ships pre-built
llama.cpp binaries compiled with CUDA 12.4 support and configures the
runtime environment (DLL search paths, PATH) so that AuraRouter's
built-in ``llamacpp`` / ``llamacpp-server`` providers can use GPU
acceleration.

Because it does not expose an MCP server, it intentionally does **not**
register an ``aurarouter.providers`` entry point or implement
``get_provider_metadata()``.  Discovery and lifecycle are handled by the
core ``llamacpp`` providers that load binaries from the path returned by
:func:`get_bin_dir`.
\"\"\"

import os
import sys
import platform
from pathlib import Path
from .logging import get_logger

logger = get_logger()

def get_bin_dir() -> Path:
    \"\"\"Return the absolute path to the bundled binaries directory for the current platform.\"\"\"
    machine = platform.machine().lower()
    
    if sys.platform == \"win32\" and machine in (\"amd64\", \"x86_64\"):
        plat = \"win-x64\"
    elif sys.platform == \"linux\" and machine == \"x86_64\":
        plat = \"linux-x64\"
    elif sys.platform == \"darwin\" and machine in (\"x86_64\", \"arm64\"):
        plat = \"macos-x64\"
    else:
        raise RuntimeError(f\"Unsupported platform for this backend package: {sys.platform}/{machine}\")
        
    return Path(__file__).parent / \"bin\" / plat

def setup_runtime_environment():
    \"\"\"Configure the environment (like PATH/DLL search paths) to ensure binaries can load their dependencies.\"\"\"
    try:
        bin_dir = get_bin_dir()
        if sys.platform == \"win32\" and hasattr(os, \"add_dll_directory\"):
            # Ensure sibling DLLs (like cudart, cublas) are discoverable on Windows
            logger.debug(f\"Adding DLL directory: {bin_dir}\")
            os.add_dll_directory(str(bin_dir))
        
        # Add to PATH as a fallback for subprocesses
        logger.debug(f\"Prepending to PATH: {bin_dir}\")
        os.environ[\"PATH\"] = str(bin_dir) + os.pathsep + os.environ.get(\"PATH\", \"\")
    except Exception as e:
        logger.error(f\"Failed to setup runtime environment: {e}\")
