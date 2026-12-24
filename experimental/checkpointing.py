"""Atomic, versioned checkpoints for SPriBHoS experimental runs.

This module is deliberately solver-agnostic. It does not claim that the
upstream monolithic search() routine can resume yet; integration is a separate
validated step.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCHEMA_VERSION = 1


def _canonical_manifest(metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    clean_arrays = {}
    for name, value in arrays.items():
        arr = np.asarray(value)
        if arr.dtype.hasobject:
            raise TypeError(f"Object arrays are not supported: {name}")
        clean_arrays[name] = {
            "shape": list(arr.shape),
            "dtype": arr.dtype.str,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": dict(metadata),
        "arrays": clean_arrays,
    }


def _digest(manifest_json: str, arrays: Mapping[str, np.ndarray]) -> str:
    h = hashlib.sha256(manifest_json.encode("utf-8"))
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        h.update(name.encode("utf-8"))
        h.update(arr.dtype.str.encode("ascii"))
        h.update(json.dumps(list(arr.shape)).encode("ascii"))
        h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def save_checkpoint(path: str | os.PathLike[str], *, metadata: Mapping[str, Any],
                    arrays: Mapping[str, np.ndarray]) -> str:
    """Atomically save metadata and numeric arrays; return SHA-256 digest."""
    if not arrays:
        raise ValueError("A checkpoint must contain at least one array")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {str(k): np.asarray(v) for k, v in arrays.items()}
    manifest = _canonical_manifest(metadata, arrays)
    manifest_json = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    digest = _digest(manifest_json, arrays)

    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with open(tmp_name, "wb") as stream:
            np.savez_compressed(
                stream,
                __manifest__=np.asarray(manifest_json),
                __sha256__=np.asarray(digest),
                **arrays,
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
        # Persist directory entry where supported.
        try:
            dir_fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except (AttributeError, OSError):
            pass
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return digest


def load_checkpoint(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load a checkpoint, validating schema, array metadata and digest."""
    with np.load(Path(path), allow_pickle=False) as archive:
        manifest_json = str(archive["__manifest__"].item())
        expected_digest = str(archive["__sha256__"].item())
        manifest = json.loads(manifest_json)
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported checkpoint schema: {manifest.get('schema_version')}")
        arrays = {
            name: np.array(archive[name], copy=True)
            for name in manifest["arrays"]
        }
    for name, spec in manifest["arrays"].items():
        if name not in arrays:
            raise ValueError(f"Missing checkpoint array: {name}")
        arr = arrays[name]
        if list(arr.shape) != spec["shape"] or arr.dtype.str != spec["dtype"]:
            raise ValueError(f"Array metadata mismatch: {name}")
    actual_digest = _digest(manifest_json, arrays)
    if actual_digest != expected_digest:
        raise ValueError("Checkpoint SHA-256 validation failed")
    return manifest["metadata"], arrays
