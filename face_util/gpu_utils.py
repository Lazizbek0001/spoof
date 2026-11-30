from __future__ import annotations

import os
from functools import lru_cache


# Do NOT set CUDA_VISIBLE_DEVICES="" here.
# Leave it unset so PyTorch / ONNX Runtime can discover available GPUs.


# ---------------------------------------------------------------------------
# PyTorch / MiniFAS anti-spoof
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_antispoof_runtime_info() -> dict:
    info = {
        "device": "CPU",
        "device_id": None,
        "gpu_name": None,
        "torch_version": "unknown",
        "cuda_version": None,
        "cuda_available": False,
        "gpu_count": 0,
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())

        if torch.cuda.is_available():
            count = torch.cuda.device_count()

            info["gpu_count"] = count
            info["device"] = "GPU"
            info["device_id"] = 0
            info["gpu_name"] = torch.cuda.get_device_name(0)

        else:
            info["device"] = "CPU"

    except Exception as e:
        info["error"] = str(e)
        info["device"] = "CPU"

    return info


# ---------------------------------------------------------------------------
# ONNX Runtime / InsightFace recognition
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_recognition_runtime_info() -> dict:
    info = {
        "device": "CPU",
        "ort_version": "unknown",
        "providers": [],
    }

    try:
        import onnxruntime as ort

        info["ort_version"] = ort.__version__
        info["providers"] = list(ort.get_available_providers())
        if "CUDAExecutionProvider" in info["providers"]:
            info["device"] = "GPU"

    except Exception as e:
        info["error"] = str(e)

    return info


def get_runtime_info() -> dict:
    return {
        "antispoof": get_antispoof_runtime_info(),
        "recognition": get_recognition_runtime_info(),
    }


# ---------------------------------------------------------------------------
# Console description
# ---------------------------------------------------------------------------

def describe_runtime() -> str:
    anti = get_antispoof_runtime_info()
    rec = get_recognition_runtime_info()

    lines = []

    if anti["device"] == "GPU":
        lines.append("[GPU] Anti-spoof / PyTorch: GPU FOUND")
        lines.append(f"      GPU: {anti['gpu_name']}")
        lines.append(f"      Device: cuda:{anti['device_id']}")
        lines.append(f"      PyTorch: {anti['torch_version']}")
        lines.append(f"      CUDA: {anti['cuda_version']}")
    else:
        lines.append("[GPU] Anti-spoof / PyTorch: GPU NOT FOUND -> using CPU")
        lines.append(f"      PyTorch: {anti['torch_version']}")
        if anti.get("error"):
            lines.append(f"      Error: {anti['error']}")

    if rec["device"] == "GPU":
        lines.append("[GPU] Recognition / ONNX Runtime: CUDA provider available")
    else:
        lines.append("[GPU] Recognition / ONNX Runtime: CUDA provider NOT available -> using CPU")
    lines.append(f"      onnxruntime: {rec['ort_version']}")
    lines.append(f"      Providers: {', '.join(rec['providers']) or 'none'}")
    if rec.get("error"):
        lines.append(f"      Error: {rec['error']}")

    return "\n".join(lines)
