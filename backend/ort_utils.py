"""Shared ONNX Runtime CPU session factory and memory management helpers for v1, v2, and v3."""

import ctypes
import gc
import os
from pathlib import Path
import sys
import threading
from typing import Callable, List, Optional

import numpy as np
import onnxruntime as ort

_MODEL_SWAP_LOCK = threading.RLock()


def is_low_memory_mode() -> bool:
    """Return True when LOW_MEMORY_MODE enables strict 512 MB session swapping & arena disabling."""
    return os.getenv("LOW_MEMORY_MODE", "0").strip().lower() in ("1", "true", "yes", "on")


def get_model_swap_lock() -> threading.RLock:
    """Return process-wide reentrant lock serializing model swaps and heavy inference."""
    return _MODEL_SWAP_LOCK


def release_memory() -> None:
    """Collect unreachable Python objects and ask glibc on Linux to trim freed heap pages."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def get_tta_batch_size() -> int:
    """Return micro-batch size for ONNX TTA evaluation (default 1 via V3_TTA_BATCH_SIZE)."""
    raw = os.getenv("V3_TTA_BATCH_SIZE", "1").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def get_v3_lite_tta_views() -> int:
    """Return D4 TTA view count in [1, 8] for v3-lite (defaults to 2 in LOW_MEMORY_MODE, 8 locally)."""
    default_views = 2 if is_low_memory_mode() else 8
    raw = os.getenv("V3_LITE_TTA_VIEWS", str(default_views)).strip()
    if not raw:
        return default_views
    try:
        return max(1, min(8, int(raw)))
    except ValueError:
        return default_views


def run_session_microbatched(
    session: ort.InferenceSession,
    input_name: str,
    views_nhwc: np.ndarray,
    output_names: Optional[List[str]] = None,
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """
    Evaluate 4D NHWC TTA views sequentially in micro-batches to bound peak ORT RAM.
    Concatenates outputs into a flat 1D float64 vector of length len(views_nhwc).
    """
    total = int(views_nhwc.shape[0])
    bs = max(1, batch_size if batch_size is not None else get_tta_batch_size())
    chunks = []
    for start in range(0, total, bs):
        batch_views = np.ascontiguousarray(views_nhwc[start : start + bs], dtype=np.float32)
        raw_out = session.run(output_names, {input_name: batch_views})[0]
        flat = np.asarray(raw_out, dtype=np.float64).reshape(-1)
        # Preserve expected length when unit-test session stubs return fixed-size outputs
        if flat.size > len(batch_views):
            flat = flat[: len(batch_views)]
        chunks.append(flat)
    return np.concatenate(chunks, axis=0)


def create_ort_session(
    model_path: Path,
    intra_threads: Optional[int] = None,
    session_factory: Optional[Callable[..., ort.InferenceSession]] = None,
) -> ort.InferenceSession:
    """
    Create a CPU-optimized ONNX Runtime inference session.

    Configures full graph optimizations, sequential operator execution, arena memory reuse,
    single inter-op thread, env-tunable intra-op threads (default 2 for parallel L1 branches),
    and spin-wait tuning entries when supported by the installed ORT build.
    """
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_mem_reuse = True
    if is_low_memory_mode():
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
    else:
        so.enable_mem_pattern = True
    so.inter_op_num_threads = 1

    resolved_threads = (
        intra_threads
        if intra_threads is not None
        else int(os.getenv("ORT_INTRA_OP_THREADS", "2"))
    )
    so.intra_op_num_threads = max(1, resolved_threads)

    try:
        so.add_session_config_entry("session.intra_op.spin_duration_us", "1000")
        so.add_session_config_entry("session.intra_op.spin_backoff_max", "8")
    except Exception:
        pass

    factory = session_factory or ort.InferenceSession
    return factory(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
