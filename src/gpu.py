"""Small GPU helpers shared by the stages: recognise out-of-memory errors and free memory."""

from __future__ import annotations

import gc

import torch


def is_oom(exc: BaseException) -> bool:
    """True for any out-of-memory error. Newer torch raises ``AcceleratorError`` (a RuntimeError)
    for some CUDA allocation failures instead of ``torch.OutOfMemoryError``."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def free_gpu() -> None:
    """Release cached GPU memory so the next stage starts with as much room as possible."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def default_tile(low_vram_gb: float = 8.0) -> int:
    """Real-ESRGAN tile size: 256 on GPUs under ``low_vram_gb`` GB (or CPU), 512 otherwise."""
    if not torch.cuda.is_available():
        return 256
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    return 256 if total_gb < low_vram_gb else 512
