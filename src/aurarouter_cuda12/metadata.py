"""Backend metadata for AuraRouter"""

METADATA = {
    "package_name": "aurarouter-cuda12",
    "flavor": "CUDA 12.4 (sm_89)",
    "compute_type": "GPU (NVIDIA)",
    "llama_cpp_build": "b13171",
    "is_gpu": True
}

def get_info():
    return METADATA
