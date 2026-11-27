"""
Idempotent helper to expose ConvNeXt-Tiny's pre-GAP spatial activation tensor as a
2nd ONNX graph output without modifying any weights or external dependencies.

Target tensor:
  /core/backbone/stages/stages.3/blocks/blocks.2/Add_output_0  (shape [B, 768, 4, 4])

Usage:
  python backend/scripts/add_convnext_cam_output.py
"""

from __future__ import annotations

import shutil
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

DEFAULT_ONNX_PATH = Path(__file__).resolve().parent.parent / "models" / "sar_convnext_tiny_v3.onnx"
TARGET_TENSOR_NAME = "/core/backbone/stages/stages.3/blocks/blocks.2/Add_output_0"


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_fields(buf: bytes):
    pos, n = 0, len(buf)
    while pos < n:
        tag_start = pos
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            val, pos = _read_varint(buf, pos)
            yield fn, wt, val, buf[tag_start:pos]
        elif wt == 1:
            end = pos + 8
            yield fn, wt, buf[pos:end], buf[tag_start:end]
            pos = end
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            end = pos + ln
            yield fn, wt, buf[pos:end], buf[tag_start:end]
            pos = end
        elif wt == 5:
            end = pos + 4
            yield fn, wt, buf[pos:end], buf[tag_start:end]
            pos = end
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def _encode_field_bytes(field_number: int, payload: bytes) -> bytes:
    return _encode_varint((field_number << 3) | 2) + _encode_varint(len(payload)) + payload


def _encode_field_varint(field_number: int, value: int) -> bytes:
    return _encode_varint((field_number << 3) | 0) + _encode_varint(value)


def _build_float_tensor_value_info(name: str) -> bytes:
    """Construct ONNX ValueInfoProto with FLOAT (elem_type=1) tensor_type."""
    tensor_type = _encode_field_varint(1, 1)  # elem_type = FLOAT (1)
    type_proto = _encode_field_bytes(1, tensor_type)  # tensor_type
    return _encode_field_bytes(1, name.encode("utf-8")) + _encode_field_bytes(2, type_proto)


def _extract_value_info_name(vi_bytes: bytes) -> str:
    for fn, wt, val, _ in _iter_fields(vi_bytes):
        if fn == 1 and wt == 2:
            return val.decode("utf-8", errors="replace")
    return ""


def add_spatial_output_to_onnx(
    onnx_path: Path = DEFAULT_ONNX_PATH,
    tensor_name: str = TARGET_TENSOR_NAME,
) -> bool:
    """
    Append `tensor_name` as a 2nd graph output if not already exposed.
    Returns True if modified, False if already exposed.
    """
    raw = onnx_path.read_bytes()
    out_model = bytearray()
    modified = False

    for fn, wt, val, chunk in _iter_fields(raw):
        if fn == 7 and wt == 2:
            existing_outputs = []
            node_outputs = set()
            for gfn, gwt, gval, _ in _iter_fields(val):
                if gfn == 12 and gwt == 2:
                    existing_outputs.append(_extract_value_info_name(gval))
                elif gfn == 1 and gwt == 2:
                    for nfn, nwt, nval, _ in _iter_fields(gval):
                        if nfn == 2 and nwt == 2:
                            node_outputs.add(nval.decode("utf-8", errors="replace"))

            if tensor_name not in node_outputs:
                raise ValueError(f"Tensor '{tensor_name}' not found in {onnx_path.name} nodes")

            if tensor_name in existing_outputs:
                return False

            vi_bytes = _build_float_tensor_value_info(tensor_name)
            new_graph = val + _encode_field_bytes(12, vi_bytes)
            out_model.extend(_encode_field_bytes(7, new_graph))
            modified = True
        else:
            out_model.extend(chunk)

    if not modified:
        raise ValueError(f"GraphProto field not found in {onnx_path.name}")

    tmp_path = onnx_path.with_suffix(".onnx.tmp")
    tmp_path.write_bytes(bytes(out_model))
    try:
        sess = ort.InferenceSession(str(tmp_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_names = [o.name for o in sess.get_outputs()]
        dummy = np.zeros((1, 75, 75, 3), dtype=np.float32)
        logit, feat_map = sess.run(out_names, {in_name: dummy})
        assert logit.shape == (1,), f"Unexpected logit shape: {logit.shape}"
        assert feat_map.ndim == 4 and feat_map.shape[0] == 1, f"Unexpected spatial shape: {feat_map.shape}"
        del sess
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    shutil.move(str(tmp_path), str(onnx_path))
    return True


if __name__ == "__main__":
    size_before = DEFAULT_ONNX_PATH.stat().st_size
    changed = add_spatial_output_to_onnx(DEFAULT_ONNX_PATH, TARGET_TENSOR_NAME)
    size_after = DEFAULT_ONNX_PATH.stat().st_size
    sess = ort.InferenceSession(str(DEFAULT_ONNX_PATH), providers=["CPUExecutionProvider"])
    outs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    dummy = np.zeros((1, 75, 75, 3), dtype=np.float32)
    logit, fmap = sess.run([o[0] for o in outs], {sess.get_inputs()[0].name: dummy})
    print(f"changed={changed}, size_before={size_before}, size_after={size_after}, outputs={outs}, spatial_shape={fmap.shape}")
