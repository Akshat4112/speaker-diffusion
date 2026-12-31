"""Bounded local JSON tensor checkpoints; no pickle or executable objects."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import torch

_MAX_BYTES = 16 * 1024 * 1024
_MAX_ELEMENTS = 1_000_000
_DTYPES = {str(dtype): dtype for dtype in (
    torch.float32, torch.float64, torch.int64, torch.int32, torch.uint8, torch.bool
)}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate checkpoint key")
        result[key] = value
    return result


def _constant(_):
    raise ValueError("nonfinite checkpoint value")


def _pack(value, depth=0):
    if depth > 40:
        raise ValueError("checkpoint nesting exceeds limit")
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or str(value.dtype) not in _DTYPES or (
            value.numel() > _MAX_ELEMENTS or value.ndim > 8
        ):
            raise ValueError("unsupported checkpoint tensor")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError("nonfinite tensor checkpoint")
        return {"tag": "tensor", "dtype": str(value.dtype), "shape": list(value.shape),
                "values": value.detach().reshape(-1).tolist()}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, (tuple, list)):
        return {"tag": "tuple" if type(value) is tuple else "list",
                "values": [_pack(x, depth + 1) for x in value]}
    if isinstance(value, dict):
        if any(type(k) not in (str, int) for k in value):
            raise ValueError("unsupported checkpoint key type")
        return {"tag": "map", "values": [[k, _pack(v, depth + 1)] for k, v in value.items()]}
    raise ValueError("unsupported checkpoint value")


def _unpack(value, depth=0):
    if depth > 40:
        raise ValueError("checkpoint nesting exceeds limit")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is not dict:
        raise ValueError("checkpoint object is not explicitly typed")
    tag = value.get("tag")
    if tag == "tensor":
        if set(value) != {"tag", "dtype", "shape", "values"}:
            raise ValueError("invalid tensor checkpoint keys")
        shape, values, dtype = value["shape"], value["values"], _DTYPES.get(value["dtype"])
        if dtype is None or type(shape) is not list or len(shape) > 8 or any(
            type(x) is not int or x < 0 or x > _MAX_ELEMENTS for x in shape
        ) or type(values) is not list or math.prod(shape) != len(values) or len(values) > _MAX_ELEMENTS:
            raise ValueError("invalid checkpoint tensor shape")
        if dtype == torch.bool:
            valid = all(type(x) is bool for x in values)
        elif dtype in (torch.float32, torch.float64):
            valid = all(type(x) in (int, float) and math.isfinite(x) for x in values)
        else:
            bounds = torch.iinfo(dtype)
            valid = all(type(x) is int and bounds.min <= x <= bounds.max for x in values)
        if not valid:
            raise ValueError("invalid checkpoint tensor elements")
        tensor = torch.tensor(values, dtype=dtype).reshape(shape)
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError("checkpoint tensor overflows target dtype")
        return tensor
    if set(value) != {"tag", "values"} or type(value["values"]) is not list:
        raise ValueError("invalid checkpoint collection")
    if tag in ("tuple", "list"):
        items = [_unpack(v, depth + 1) for v in value["values"]]
        return tuple(items) if tag == "tuple" else items
    if tag == "map":
        items = {}
        for pair in value["values"]:
            if type(pair) is not list or len(pair) != 2 or type(pair[0]) not in (str, int) or pair[0] in items:
                raise ValueError("invalid checkpoint map key")
            items[pair[0]] = _unpack(pair[1], depth + 1)
        return items
    raise ValueError("unsupported checkpoint tag")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save_checkpoint(path, state):
    """Atomic no-overwrite write to caller-selected local destination."""
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError("checkpoint path must end in .json")
    payload = _pack(state)
    digest = hashlib.sha256(_canonical(payload)).hexdigest()
    raw = _canonical({"schema": "speakerdiff.checkpoint.v1", "sha256": digest, "payload": payload})
    if len(raw) > _MAX_BYTES:
        raise ValueError("checkpoint exceeds size limit")
    fd, temporary = tempfile.mkstemp(prefix=".speakerdiff-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # Hard-link creates the final name atomically and refuses any existing path.
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
    return digest


def read_checkpoint(path, *, expected_sha256):
    path = Path(path)
    if type(expected_sha256) is not str or len(expected_sha256) != 64 or any(
        c not in "0123456789abcdef" for c in expected_sha256
    ):
        raise ValueError("expected checkpoint SHA-256 required")
    if path.suffix != ".json" or path.is_symlink() or not path.is_file():
        raise ValueError("only a regular JSON checkpoint is accepted")
    with path.open("rb") as stream:
        raw = stream.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("checkpoint exceeds size limit")
    try:
        envelope = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    except (UnicodeDecodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("invalid checkpoint JSON") from exc
    if type(envelope) is not dict or set(envelope) != {"schema", "sha256", "payload"} or (
        envelope["schema"] != "speakerdiff.checkpoint.v1"
    ):
        raise ValueError("invalid checkpoint envelope")
    digest = hashlib.sha256(_canonical(envelope["payload"])).hexdigest()
    if digest != envelope["sha256"] or digest != expected_sha256:
        raise ValueError("checkpoint integrity mismatch")
    try:
        return _unpack(envelope["payload"])
    except (OverflowError, TypeError, RuntimeError, RecursionError) as exc:
        raise ValueError("invalid typed checkpoint") from exc
