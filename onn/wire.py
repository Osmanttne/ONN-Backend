"""Wire format shared by bench_server.py and remote_bench.py.

Plain JSON, with numpy arrays carried as base64-encoded .npy blobs:

    {"__nd__":  "<base64 of np.save bytes>"}             small arrays
    {"__ndz__": "<base64 of zlib(np.save bytes)>"}       arrays over ZLIB_MIN_BYTES

That keeps dtype and shape exact (uint8 frames stay uint8) and is ~10x
smaller than JSON number lists. Large arrays are zlib-compressed: DMD input
stacks are 0/1 mirror maps and shrink by more than an order of magnitude.
Decoding uses np.load(allow_pickle=False), so nothing received over the wire
can execute code during decoding. Both forms are always accepted.

Python 3.10 and numpy 1.26 compatible (bench PC), stdlib + numpy only.
"""
from __future__ import annotations

import base64
import dataclasses
import enum
import io
import json
import zlib

import numpy as np

_ND = "__nd__"
_NDZ = "__ndz__"
_TUPLE = "__tuple__"
ZLIB_MIN_BYTES = 64 * 1024


def _encode_array(a: np.ndarray) -> dict:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
    raw = buf.getvalue()
    if len(raw) >= ZLIB_MIN_BYTES:
        return {_NDZ: base64.b64encode(zlib.compress(raw, 1)).decode("ascii")}
    return {_ND: base64.b64encode(raw).decode("ascii")}


def _decode_array(s: str, compressed: bool = False) -> np.ndarray:
    raw = base64.b64decode(s)
    if compressed:
        raw = zlib.decompress(raw)
    return np.load(io.BytesIO(raw), allow_pickle=False)


def to_wire(obj):
    """Python/numpy/torch object -> JSON-able structure."""
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):        # torch tensor
        obj = obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            raise TypeError("object arrays cannot be sent over the wire")
        return _encode_array(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, enum.Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_wire(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_wire(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return {_TUPLE: [to_wire(v) for v in obj]}
    if isinstance(obj, (list, set)):
        return [to_wire(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return {"__float__": repr(obj)}                          # nan / inf
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return repr(obj)                                             # last resort: readable


def from_wire(obj):
    """Inverse of to_wire."""
    if isinstance(obj, dict):
        if len(obj) == 1:
            if _ND in obj:
                return _decode_array(obj[_ND])
            if _NDZ in obj:
                return _decode_array(obj[_NDZ], compressed=True)
            if _TUPLE in obj:
                return tuple(from_wire(v) for v in obj[_TUPLE])
            if "__float__" in obj:
                return float(obj["__float__"])
        return {k: from_wire(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [from_wire(v) for v in obj]
    return obj


def dumps(obj) -> bytes:
    return json.dumps(to_wire(obj)).encode()


def loads(data: bytes):
    return from_wire(json.loads(data or b"null"))
