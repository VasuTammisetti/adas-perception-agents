"""Environment sanity check for the ADAS showcase project.

Run:  python verify_env.py
Expected: all checks PASS on RTX 2070 + CUDA 12 setup.
"""
import importlib
import sys


def check(name, fn):
    try:
        result = fn()
        print(f"[PASS] {name}: {result}")
        return True
    except Exception as e:
        print(f"[FAIL] {name}: {e}")
        return False


def torch_cuda():
    import torch
    assert torch.cuda.is_available(), "CUDA not available - CPU-only torch installed?"
    return f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}"


def onnxruntime_gpu():
    import onnxruntime as ort
    providers = ort.get_available_providers()
    assert "CUDAExecutionProvider" in providers, f"CUDA EP missing, got: {providers}"
    return f"onnxruntime {ort.__version__}, providers: {providers}"


def imports():
    mods = ["numpy", "cv2", "ultralytics", "nuscenes",
            "transformers", "evidently", "streamlit", "sklearn"]
    versions = {}
    for m in mods:
        mod = importlib.import_module(m)
        versions[m] = getattr(mod, "__version__", "ok")
    return versions


def numpy_pin():
    import numpy as np
    major = int(np.__version__.split(".")[0])
    assert major < 2, f"numpy {np.__version__} - nuscenes-devkit needs numpy<2"
    return np.__version__


if __name__ == "__main__":
    results = [
        check("PyTorch + CUDA", torch_cuda),
        check("ONNX Runtime GPU", onnxruntime_gpu),
        check("numpy < 2.0", numpy_pin),
        check("Key imports", imports),
    ]
    print("-" * 40)
    if all(results):
        print("Environment ready.")
        sys.exit(0)
    print("Fix the FAIL items above before proceeding.")
    sys.exit(1)