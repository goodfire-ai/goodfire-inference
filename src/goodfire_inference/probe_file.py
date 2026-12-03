# SPDX-License-Identifier: Apache-2.0
"""The probe file: ``.safetensors`` or ``.pt`` checkpoints wrapping a probe's serving form.

Logical probe-file schema (returned by ``load_probe_file`` for both formats):

    {
        "format_version": 2,
        "serving": {"weight": ..., "bias": ..., "aggregation": {...}},  # or None
        "core": {...},  # optional; never read here
    }

``serving`` is the checkpoint ``Probe.from_checkpoint`` reads, plus an optional
``"threshold"``; it is None for a probe that has no serving form.

In ``.safetensors`` files, tensors are stored flat by dot-path (``weight``, ``bias``,
and nested tensors inside ``aggregation`` as ``aggregation.<key>...``) while
``__metadata__`` stores stringified ``format_version``, JSON-encoded non-tensor fields
of ``aggregation``, optional ``threshold``, and optional informational fields such as
``base_model``.

In version 2 an aggregation has no ``"reset"``: its ``span_patterns`` alone set where its
state restarts. Version 1 and a bare checkpoint read with the older rule, where a stateful
aggregation without ``span_patterns`` must say ``"reset": "never"`` (``RESET_VERSION``).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FORMAT_VERSION = 2
RESET_VERSION = 1
"""The last format_version whose aggregations say ``"reset"``; a bare checkpoint reads as it."""
_KEYS = frozenset(("format_version", "serving"))
_SERVING_KEYS = frozenset(("weight", "bias", "aggregation"))
_SUPPORTED_AGGREGATION_TYPES = frozenset(("meanmax", "covariance"))
_RESERVED_METADATA_KEYS = frozenset(("format_version", "aggregation", "threshold"))
_PT_SUFFIXES = frozenset((".pt", ".pth", ".bin"))


def _validate_aggregation_type(aggregation: Mapping[str, Any], *, source: object | None = None) -> None:
    agg_type = aggregation.get("type")
    if agg_type not in _SUPPORTED_AGGREGATION_TYPES:
        prefix = f"{source}: " if source is not None else ""
        raise ValueError(
            f"{prefix}unsupported probe aggregation type {agg_type!r} "
            "(supported: 'meanmax', 'covariance')"
        )


def is_probe_file(checkpoint: object) -> bool:
    return isinstance(checkpoint, dict) and "format_version" in checkpoint


def is_safetensors_path(path: str | os.PathLike[str]) -> bool:
    return Path(path).suffix.lower() == ".safetensors"


def serving(file: dict) -> dict:
    """The serving checkpoint a probe file holds, without its threshold; ValueError when
    it holds none or this release cannot read it."""
    keys = set(file)
    if not _KEYS <= keys <= _KEYS | {"core"}:
        raise ValueError(
            "a probe file holds 'format_version', 'serving' and optionally 'core', "
            f"got {sorted(map(str, keys))}"
        )
    version = file["format_version"]
    if type(version) is not int or version < 1:
        raise ValueError(f"format_version must be a positive int, got {version!r}")
    if version > FORMAT_VERSION:
        raise ValueError(
            f"probe file format_version {version} is newer than this release reads "
            f"({FORMAT_VERSION}); upgrade goodfire-inference"
        )
    checkpoint = file["serving"]
    if checkpoint is None:
        raise ValueError(
            "this probe file has no serving form, so goodfire-inference cannot load it"
        )
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"a probe file's 'serving' must be a dict or None, got {type(checkpoint).__name__}"
        )
    if "threshold" in checkpoint:
        value = checkpoint["threshold"]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"a probe file's threshold must be a finite number, got {value!r}")
        checkpoint = {k: v for k, v in checkpoint.items() if k != "threshold"}
    aggregation = checkpoint.get("aggregation")
    if isinstance(aggregation, Mapping):
        _validate_aggregation_type(aggregation)
    return checkpoint


def threshold(file: dict) -> float | None:
    """The probe file's threshold, None when it has none: the probe fires on a score
    above it, in the units of the probe's scores."""
    serving(file)
    value = file["serving"].get("threshold")
    return None if value is None else float(value)


def _safetensors_dtype_map() -> dict[str, Any]:
    import torch

    return {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }


def _looks_like_safetensors_bytes(data: bytes) -> bool:
    if len(data) < 10:
        return False
    (header_len,) = struct.unpack_from("<Q", data, 0)
    return 2 <= header_len <= len(data) - 8 and data[8:9] == b"{"


def _is_safetensors_source(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        return True
    if suffix in _PT_SUFFIXES:
        return False
    try:
        with open(path, "rb") as handle:
            head = handle.read(16)
        size = path.stat().st_size
    except OSError:
        return False
    if len(head) < 9:
        return False
    (header_len,) = struct.unpack_from("<Q", head, 0)
    return 2 <= header_len <= size - 8 and head[8:9] == b"{"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_int_header(value: str, key: str, source: object) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{source}: invalid {key} in safetensors metadata: {value!r}") from error
    if str(parsed) != value.strip():
        raise ValueError(f"{source}: {key} must be an integer, got {value!r}")
    return parsed


def _parse_threshold_header(value: str, source: object) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{source}: invalid threshold in safetensors metadata: {value!r}"
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(
            f"{source}: a probe file's threshold must be a finite number, got {value!r}"
        )
    return parsed


def _reconstruct_safetensors_checkpoint(
    header_meta: Mapping[str, str],
    tensors: Mapping[str, Any],
    *,
    source: object,
) -> dict[str, Any]:
    if "format_version" not in header_meta:
        raise ValueError(f"{source}: safetensors probe file is missing 'format_version' metadata")
    version = _parse_int_header(header_meta["format_version"], "format_version", source)
    if version < 1:
        raise ValueError(f"{source}: format_version must be a positive int, got {version!r}")
    if version > FORMAT_VERSION:
        raise ValueError(
            f"{source}: probe file format_version {version} is newer than this release reads "
            f"({FORMAT_VERSION}); upgrade goodfire-inference"
        )

    if "aggregation" not in header_meta:
        raise ValueError(f"{source}: safetensors probe file is missing 'aggregation' metadata")
    try:
        aggregation = json.loads(header_meta["aggregation"])
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{source}: invalid JSON in safetensors 'aggregation' metadata: {error}"
        ) from error
    if not isinstance(aggregation, dict):
        raise ValueError(
            f"{source}: safetensors 'aggregation' metadata must be a JSON object, "
            f"got {type(aggregation).__name__}"
        )
    _validate_aggregation_type(aggregation, source=source)

    if "weight" not in tensors or "bias" not in tensors:
        missing = [k for k in ("weight", "bias") if k not in tensors]
        raise ValueError(f"{source}: safetensors probe file is missing required tensors {missing}")

    for key, tensor in tensors.items():
        if key in ("weight", "bias"):
            continue
        if not key.startswith("aggregation."):
            raise ValueError(
                f"{source}: unexpected tensor {key!r} in safetensors probe file "
                "(expected 'weight', 'bias', or 'aggregation.<...>')"
            )
        parts = key.split(".")[1:]
        if not parts or any(not part for part in parts):
            raise ValueError(f"{source}: invalid aggregation tensor key {key!r}")
        cursor: dict[str, Any] = aggregation
        for part in parts[:-1]:
            existing = cursor.get(part)
            if existing is None:
                existing = {}
                cursor[part] = existing
            elif not isinstance(existing, dict):
                raise ValueError(
                    f"{source}: safetensors key {key!r} conflicts with non-dict metadata at {part!r}"
                )
            cursor = existing
        leaf = parts[-1]
        if leaf in cursor:
            raise ValueError(
                f"{source}: safetensors key {key!r} conflicts with existing aggregation field"
            )
        cursor[leaf] = tensor

    serving_dict: dict[str, Any] = {
        "weight": tensors["weight"],
        "bias": tensors["bias"],
        "aggregation": aggregation,
    }
    if "threshold" in header_meta:
        serving_dict["threshold"] = _parse_threshold_header(header_meta["threshold"], source)

    return {"format_version": version, "serving": serving_dict}


def _move_tensors(obj: Any, map_location: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.to(map_location)
    if isinstance(obj, dict):
        return {k: _move_tensors(v, map_location) for k, v in obj.items()}
    return obj


def _load_safetensors_file(
    path: Path,
    *,
    map_location: Any = "cpu",
    metadata_only: bool = False,
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open

    dtype_map = _safetensors_dtype_map() if metadata_only else {}
    with safe_open(os.fspath(path), framework="pt", device="cpu") as handle:
        header_meta = handle.metadata() or {}
        tensors: dict[str, torch.Tensor] = {}
        for key in handle.keys():  # noqa: SIM118
            if metadata_only and key == "weight":
                sl = handle.get_slice(key)
                torch_dtype = dtype_map.get(sl.get_dtype())
                if torch_dtype is not None:
                    tensors[key] = torch.empty(sl.get_shape(), dtype=torch_dtype, device="meta")
                    continue
            tensors[key] = handle.get_tensor(key)

    checkpoint = _reconstruct_safetensors_checkpoint(header_meta, tensors, source=path)
    if not metadata_only and str(map_location) != "cpu":
        checkpoint = _move_tensors(checkpoint, map_location)
    return checkpoint


def load_probe_bytes(
    data: bytes,
    *,
    source: str | os.PathLike[str] | None = None,
    map_location: Any = "cpu",
) -> Any:
    """Load a probe file (``.safetensors`` or ``.pt``) from raw bytes."""
    import torch

    label = os.fspath(source) if source is not None else "<bytes>"
    suffix = Path(label).suffix.lower() if source is not None else ""
    use_safetensors = (
        suffix == ".safetensors"
        or (suffix not in _PT_SUFFIXES and _looks_like_safetensors_bytes(data))
    )
    if use_safetensors:
        from safetensors.torch import load as safetensors_load

        if len(data) < 8:
            raise ValueError(f"{label}: truncated safetensors file")
        (header_len,) = struct.unpack_from("<Q", data, 0)
        if 8 + header_len > len(data):
            raise ValueError(f"{label}: invalid safetensors header length {header_len}")
        try:
            header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"{label}: malformed safetensors header: {error}") from error
        header_meta = header.get("__metadata__") or {}
        tensors = safetensors_load(data)
        checkpoint = _reconstruct_safetensors_checkpoint(header_meta, tensors, source=label)
        if str(map_location) != "cpu":
            checkpoint = _move_tensors(checkpoint, map_location)
        return checkpoint

    return torch.load(io.BytesIO(data), map_location=map_location, weights_only=True)


def load_probe_file(
    path: str | os.PathLike[str],
    map_location: Any = "cpu",
) -> Any:
    """Load a ``.safetensors`` or ``.pt`` probe file into a probe-file checkpoint dict."""
    import torch

    file_path = Path(path)
    if _is_safetensors_source(file_path):
        return _load_safetensors_file(file_path, map_location=map_location)
    return torch.load(file_path, map_location=map_location, weights_only=True)


def _load_probe_for_manifest(
    path: str | os.PathLike[str],
    *,
    metadata_only: bool = False,
) -> tuple[Any, str]:
    """Load a probe checkpoint on CPU and return ``(checkpoint, sha256_hex)``.

    For ``.safetensors`` files with ``metadata_only=True``, reads ``weight`` shape/dtype
    from the header as a zero-allocation meta tensor while still hashing raw file bytes.
    """
    import torch

    file_path = Path(path)
    file_hash = _sha256_file(file_path)
    if _is_safetensors_source(file_path):
        checkpoint = _load_safetensors_file(
            file_path,
            map_location="cpu",
            metadata_only=metadata_only,
        )
        return checkpoint, file_hash
    checkpoint = torch.load(file_path, map_location="cpu", weights_only=True)
    return checkpoint, file_hash


def _prepare_tensor(tensor: Any, seen_ptrs: set[int]) -> Any:
    detached = tensor.detach().cpu().contiguous()
    ptr = detached.data_ptr()
    if ptr in seen_ptrs and detached.numel() > 0:
        detached = detached.clone()
        ptr = detached.data_ptr()
    seen_ptrs.add(ptr)
    return detached


def _split_aggregation(
    obj: Any,
    prefix: str,
    tensors: dict[str, Any],
    seen_ptrs: set[int],
) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        tensors[prefix] = _prepare_tensor(obj, seen_ptrs)
        return _OMIT
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            if not isinstance(key, str) or not key or "." in key:
                raise ValueError(
                    f"safetensors aggregation keys must be non-empty strings without '.', "
                    f"got {key!r}"
                )
            child = _split_aggregation(value, f"{prefix}.{key}", tensors, seen_ptrs)
            if child is not _OMIT:
                out[key] = child
        return out
    if isinstance(obj, (list, tuple)):
        items = []
        for item in obj:
            if isinstance(item, torch.Tensor):
                raise TypeError(
                    f"tensors inside lists are not supported in safetensors probe files ({prefix})"
                )
            items.append(_split_aggregation(item, prefix, tensors, seen_ptrs))
        return items
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise TypeError(
        f"unsupported value type {type(obj).__name__} in aggregation at {prefix!r}"
    )


_OMIT = object()


def _write_safetensors_file(
    tensors: dict[str, Any],
    path: Path,
    header_meta: dict[str, str],
) -> None:
    try:
        from safetensors.torch import save_file

        save_file(tensors, os.fspath(path), metadata=header_meta)
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        # safetensors>=0.8 save_file uses numpy internally; fall back to TensorSpec so
        # saving works in minimal torch+safetensors environments without numpy.
        from safetensors import TensorSpec, serialize_file

        specs = {
            name: TensorSpec(
                dtype=str(tensor.dtype).removeprefix("torch."),
                shape=list(tensor.shape),
                data_ptr=tensor.data_ptr(),
                data_len=tensor.numel() * tensor.element_size(),
            )
            for name, tensor in tensors.items()
        }
        serialize_file(specs, os.fspath(path), metadata=header_meta)


def save_safetensors(
    checkpoint: Mapping[str, Any],
    path: str | os.PathLike[str],
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Save a probe file or bare serving checkpoint as a single ``.safetensors`` file.

    Tensors are stored flat by dot-path (``weight``, ``bias``, ``aggregation.<...>``),
    and non-tensor metadata is stored in ``__metadata__`` (``format_version``,
    ``aggregation`` JSON, optional ``threshold``, plus any extra string ``metadata``).
    """
    import torch

    if is_probe_file(checkpoint):
        raw_dict = dict(checkpoint)
        version = raw_dict["format_version"]
        thresh = threshold(raw_dict)
        srv = serving(raw_dict)
    else:
        if not isinstance(checkpoint, Mapping) or set(checkpoint) != _SERVING_KEYS:
            found = (
                sorted(map(str, checkpoint))
                if isinstance(checkpoint, Mapping)
                else type(checkpoint).__name__
            )
            raise ValueError(
                "checkpoint must be a probe file or a serving dict with 'weight', 'bias', "
                f"and 'aggregation', got {found}"
            )
        srv = dict(checkpoint)
        agg = srv["aggregation"]
        version = RESET_VERSION if isinstance(agg, dict) and "reset" in agg else FORMAT_VERSION
        thresh = None

    if set(srv) != _SERVING_KEYS:
        raise ValueError(
            "probe serving checkpoint must hold exactly 'weight', 'bias', and 'aggregation', "
            f"got {sorted(map(str, srv))}"
        )
    weight, bias, aggregation = srv["weight"], srv["bias"], srv["aggregation"]
    if not (isinstance(weight, torch.Tensor) and isinstance(bias, torch.Tensor)):
        raise TypeError("checkpoint 'weight' and 'bias' must be torch.Tensor instances")
    if not isinstance(aggregation, dict):
        raise TypeError(
            f"checkpoint 'aggregation' must be a dict, got {type(aggregation).__name__}"
        )
    _validate_aggregation_type(aggregation)

    seen_ptrs: set[int] = set()
    tensors: dict[str, torch.Tensor] = {
        "weight": _prepare_tensor(weight, seen_ptrs),
        "bias": _prepare_tensor(bias, seen_ptrs),
    }
    agg_meta = _split_aggregation(aggregation, "aggregation", tensors, seen_ptrs)

    header_meta: dict[str, str] = {
        "format_version": str(version),
        "aggregation": json.dumps(agg_meta, sort_keys=True, separators=(",", ":")),
    }
    if thresh is not None:
        header_meta["threshold"] = json.dumps(float(thresh))

    if metadata is not None:
        for key, value in metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError(
                    f"safetensors metadata keys and values must be str, got ({key!r}, {value!r})"
                )
            if key in _RESERVED_METADATA_KEYS:
                raise ValueError(f"metadata key {key!r} is reserved by the probe file format")
            header_meta[key] = value

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_safetensors_file(tensors, out_path, header_meta)
    return out_path
