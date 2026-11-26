"""Shared ONNX Runtime CPU session factory for v2 and v3 ensembles."""

import os
from pathlib import Path
from typing import Callable, Optional

import onnxruntime as ort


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
    so.enable_mem_pattern = True
    so.enable_mem_reuse = True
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
