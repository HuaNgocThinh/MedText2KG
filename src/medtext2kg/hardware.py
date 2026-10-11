"""Shared hardware capability checks for Student inference and training."""

from typing import Any


def cuda_has_native_bf16(torch_module: Any, device_index: int = 0) -> bool:
    """Return whether a CUDA device has native BF16 execution support.

    Some PyTorch versions report BF16 as supported when it is available only
    through emulation. Prefer the API that excludes emulation and retain a
    compute-capability guard for older PyTorch releases.
    """
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not cuda.is_available():
        return False

    checker = getattr(cuda, "is_bf16_supported", None)
    if not callable(checker):
        return False
    try:
        return bool(checker(including_emulation=False))
    except TypeError:
        if not checker():
            return False
        capability_getter = getattr(cuda, "get_device_capability", None)
        if not callable(capability_getter):
            return False
        capability = capability_getter(device_index)
        return bool(capability and capability[0] >= 8)
