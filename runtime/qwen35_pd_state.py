#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Versioned, fail-closed prompt/decode handoff for Qwen3.5 bring-up.

``Qwen35PdStateV1`` is deliberately a state container, not a model artifact.
It binds the four tensors needed to resume M=1 decode to the exact text-core
bytes and prompt token sequence which produced them.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from typing import Mapping, Sequence


MAGIC = b"QPD1"
VERSION = 1
FLAGS = 0
HEADER = struct.Struct("<4sHHQ")
SCHEMA = "pico.qwen35.pd_state.v1"
SEGMENT_ORDER = (
    "k_cache_all", "v_cache_all", "conv_state_all", "S_all")
MAX_METADATA_BYTES = 1024 * 1024
_ROOT_KEYS = {
    "schema", "model_sha256", "prompt_ids_sha256", "next_position",
    "context", "kv_heads", "head_dim", "visual_cursor",
    "generated_prefix", "segments",
}
_SEGMENT_KEYS = {"offset", "size", "sha256"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"FAIL-CLOSED: {message}")


def _is_sha256(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_ids_sha256(prompt_ids: Sequence[int]) -> str:
    """Hash the canonical signed little-endian int64 prompt representation."""
    digest = hashlib.sha256()
    for token in prompt_ids:
        _require(type(token) is int, "prompt token is not an integer")
        _require(-(1 << 63) <= token < (1 << 63),
                 "prompt token is outside signed int64")
        digest.update(struct.pack("<q", token))
    _require(bool(prompt_ids), "prompt token sequence is empty")
    return digest.hexdigest()


@dataclass(frozen=True)
class Qwen35PdStateV1:
    model_sha256: str
    prompt_ids_sha256: str
    next_position: int
    context: int
    kv_heads: int
    head_dim: int
    visual_cursor: int
    generated_prefix: tuple[int, ...]
    segments: Mapping[str, bytes]


def _validate_fields(state: Qwen35PdStateV1,
                     expected_segment_sizes: Mapping[str, int] | None = None
                     ) -> None:
    _require(_is_sha256(state.model_sha256), "invalid model SHA-256")
    _require(_is_sha256(state.prompt_ids_sha256), "invalid prompt SHA-256")
    _require(type(state.context) is int and state.context > 1,
             "invalid context")
    _require(type(state.next_position) is int
             and 0 < state.next_position <= state.context,
             "next_position is outside context")
    _require(type(state.kv_heads) is int and state.kv_heads > 0,
             "invalid kv_heads")
    _require(type(state.head_dim) is int and state.head_dim > 0,
             "invalid head_dim")
    _require(type(state.visual_cursor) is int
             and 0 <= state.visual_cursor <= state.next_position,
             "visual_cursor is outside consumed prompt")
    _require(len(state.generated_prefix) == 1
             and all(type(token) is int and 0 <= token < (1 << 32)
                     for token in state.generated_prefix),
             "generated_prefix must contain exactly one uint32 token ID")
    _require(tuple(state.segments) == SEGMENT_ORDER,
             "state segment order/roster drift")
    if expected_segment_sizes is not None:
        _require(set(expected_segment_sizes) == set(SEGMENT_ORDER),
                 "expected segment roster drift")
    for name in SEGMENT_ORDER:
        blob = state.segments[name]
        _require(isinstance(blob, bytes), f"{name} is not immutable bytes")
        _require(len(blob) > 0, f"{name} is empty")
        if expected_segment_sizes is not None:
            _require(len(blob) == expected_segment_sizes[name],
                     f"{name} byte count drift")


def write_pd_state(path: Path, state: Qwen35PdStateV1,
                   *, expected_segment_sizes: Mapping[str, int] | None = None
                   ) -> dict:
    """Atomically write a canonical state file and return its binding."""
    path = path.resolve()
    _validate_fields(state, expected_segment_sizes)
    offset = 0
    segment_records: dict[str, dict[str, object]] = {}
    for name in SEGMENT_ORDER:
        blob = state.segments[name]
        segment_records[name] = {
            "offset": offset, "size": len(blob), "sha256": _digest(blob)}
        offset += len(blob)
    metadata = {
        "schema": SCHEMA,
        "model_sha256": state.model_sha256,
        "prompt_ids_sha256": state.prompt_ids_sha256,
        "next_position": state.next_position,
        "context": state.context,
        "kv_heads": state.kv_heads,
        "head_dim": state.head_dim,
        "visual_cursor": state.visual_cursor,
        "generated_prefix": list(state.generated_prefix),
        "segments": segment_records,
    }
    metadata_blob = json.dumps(
        metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    _require(len(metadata_blob) <= MAX_METADATA_BYTES, "metadata is oversized")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="wb", dir=path.parent, prefix=f".{path.name}.",
                suffix=".tmp", delete=False) as stream:
            temporary_name = stream.name
            stream.write(HEADER.pack(MAGIC, VERSION, FLAGS, len(metadata_blob)))
            stream.write(metadata_blob)
            for name in SEGMENT_ORDER:
                stream.write(state.segments[name])
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
    return {
        "path": str(path), "bytes": path.stat().st_size,
        "sha256": _digest(path.read_bytes()), "metadata": metadata,
    }


def read_pd_state(
        path: Path, *, expected_model_sha256: str | None = None,
        expected_prompt_ids_sha256: str | None = None,
        expected_segment_sizes: Mapping[str, int] | None = None,
        expected_context: int | None = None,
        expected_kv_heads: int | None = None,
        expected_head_dim: int | None = None,
        expected_next_position: int | None = None) -> Qwen35PdStateV1:
    """Read and strictly validate a ``Qwen35PdStateV1`` file."""
    path = path.resolve()
    _require(path.is_file() and not path.is_symlink(),
             f"state is not a physical regular file: {path}")
    with path.open("rb") as stream:
        header = stream.read(HEADER.size)
        _require(len(header) == HEADER.size, "truncated state header")
        magic, version, flags, metadata_size = HEADER.unpack(header)
        _require(magic == MAGIC, "state magic drift")
        _require(version == VERSION, "state version drift")
        _require(flags == FLAGS, "unsupported state flags")
        _require(0 < metadata_size <= MAX_METADATA_BYTES,
                 "invalid metadata byte count")
        metadata_blob = stream.read(metadata_size)
        _require(len(metadata_blob) == metadata_size, "truncated metadata")
        try:
            metadata = json.loads(metadata_blob)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("FAIL-CLOSED: invalid state metadata JSON") from error
        _require(isinstance(metadata, dict)
                 and set(metadata) == _ROOT_KEYS,
                 "state metadata schema drift")
        _require(metadata["schema"] == SCHEMA, "state schema drift")
        raw_segments = metadata["segments"]
        _require(isinstance(raw_segments, dict)
                 and set(raw_segments) == set(SEGMENT_ORDER),
                 "state segment metadata order/roster drift")
        payload_start = HEADER.size + metadata_size
        cursor = 0
        segments: dict[str, bytes] = {}
        for name in SEGMENT_ORDER:
            entry = raw_segments[name]
            _require(isinstance(entry, dict)
                     and set(entry) == _SEGMENT_KEYS,
                     f"{name} metadata schema drift")
            _require(type(entry["offset"]) is int
                     and entry["offset"] == cursor,
                     f"{name} is non-contiguous or reordered")
            _require(type(entry["size"]) is int and entry["size"] > 0,
                     f"{name} has invalid size")
            _require(_is_sha256(entry["sha256"]),
                     f"{name} has invalid SHA-256")
            blob = stream.read(entry["size"])
            _require(len(blob) == entry["size"], f"{name} is truncated")
            _require(_digest(blob) == entry["sha256"],
                     f"{name} payload SHA-256 mismatch")
            segments[name] = blob
            cursor += entry["size"]
        _require(stream.read(1) == b"", "trailing state bytes")
        _require(path.stat().st_size == payload_start + cursor,
                 "state file byte count drift")
    try:
        state = Qwen35PdStateV1(
            model_sha256=metadata["model_sha256"],
            prompt_ids_sha256=metadata["prompt_ids_sha256"],
            next_position=metadata["next_position"],
            context=metadata["context"],
            kv_heads=metadata["kv_heads"],
            head_dim=metadata["head_dim"],
            visual_cursor=metadata["visual_cursor"],
            generated_prefix=tuple(metadata["generated_prefix"]),
            segments=segments)
    except (KeyError, TypeError) as error:
        raise ValueError("FAIL-CLOSED: malformed state metadata values") from error
    _validate_fields(state, expected_segment_sizes)
    expectations = (
        (expected_model_sha256, state.model_sha256, "model SHA-256"),
        (expected_prompt_ids_sha256, state.prompt_ids_sha256,
         "prompt SHA-256"),
        (expected_context, state.context, "context"),
        (expected_kv_heads, state.kv_heads, "kv_heads"),
        (expected_head_dim, state.head_dim, "head_dim"),
        (expected_next_position, state.next_position, "next_position"),
    )
    for expected, actual, label in expectations:
        if expected is not None:
            _require(actual == expected, f"state {label} binding drift")
    return state
