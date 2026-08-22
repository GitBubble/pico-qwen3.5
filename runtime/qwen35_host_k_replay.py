#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ctypes binding for the exact native Qwen3.5 host K-cache replay."""
from __future__ import annotations

from array import array
import ctypes
import math
from pathlib import Path
import struct
from typing import Iterable, Sequence


ABI_VERSION = 1


def legacy_replay_values(
        k_prerope: Sequence[float], gamma: Sequence[float],
        rope_cos: Sequence[float], rope_sin: Sequence[float], *,
        heads: int, head_dim: int, rotary_dim: int,
        epsilon: float) -> list[float]:
    """The production Python scalar recipe, kept as the restore oracle."""
    if len(k_prerope) != heads * head_dim:
        raise ValueError("k_prerope element count differs from cache geometry")
    if len(gamma) != head_dim:
        raise ValueError("K RMSNorm gamma differs from head_dim")
    if len(rope_cos) != rotary_dim or len(rope_sin) != rotary_dim:
        raise ValueError("RoPE table differs from rotary_dim")
    if heads <= 0 or head_dim <= 0 or rotary_dim <= 0 \
            or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("invalid host K replay geometry")
    result: list[float] = []
    half = rotary_dim // 2
    for head in range(heads):
        start = head * head_dim
        values = list(k_prerope[start:start + head_dim])
        square_sum = sum(value * value for value in values)
        inv_rms = 1.0 / math.sqrt(square_sum / head_dim + epsilon)
        values = [value * inv_rms * scale
                  for value, scale in zip(values, gamma)]
        for index in range(half):
            left, right = values[index], values[index + half]
            values[index] = (left * rope_cos[index]
                             - right * rope_sin[index])
            values[index + half] = (
                right * rope_cos[index + half]
                + left * rope_sin[index + half])
        result.extend(values)
    return result


def legacy_replay_row(
        k_prerope_f32le: bytes, gamma: Sequence[float],
        rope_cos: Sequence[float], rope_sin: Sequence[float], *,
        heads: int, head_dim: int, rotary_dim: int,
        epsilon: float) -> bytes:
    count = heads * head_dim
    if len(k_prerope_f32le) != count * 4:
        raise ValueError(
            f"k_prerope has {len(k_prerope_f32le)} bytes, expected {count * 4}")
    values = struct.unpack(f"<{count}f", k_prerope_f32le)
    replayed = legacy_replay_values(
        values, gamma, rope_cos, rope_sin, heads=heads,
        head_dim=head_dim, rotary_dim=rotary_dim, epsilon=epsilon)
    return b"".join(
        struct.pack(f"<{head_dim}e",
                    *replayed[head * head_dim:(head + 1) * head_dim])
        for head in range(heads))


def _double_array(values: Iterable[float], expected: int, name: str) -> array:
    result = array("d", (float(value) for value in values))
    if result.itemsize != ctypes.sizeof(ctypes.c_double):
        raise RuntimeError("host array('d') does not match C double")
    if len(result) != expected:
        raise ValueError(f"{name} has {len(result)} values, expected {expected}")
    if any(not math.isfinite(value) for value in result):
        raise ValueError(f"{name} contains a non-finite value")
    return result


def _array_pointer(values: array) -> ctypes.c_void_p:
    view = (ctypes.c_ubyte * (len(values) * values.itemsize)).from_buffer(values)
    return ctypes.cast(view, ctypes.c_void_p)


class NativeHostKReplay:
    """Loaded, geometry-bound native replay with prepared gamma buffers."""

    def __init__(self, library: Path, *, heads: int, head_dim: int,
                 rotary_dim: int, epsilon: float):
        if heads <= 0 or head_dim <= 0 or rotary_dim <= 0 \
                or rotary_dim > head_dim or rotary_dim % 2:
            raise ValueError("invalid native host K replay geometry")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        self.library_path = Path(library).resolve()
        self.heads = heads
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.epsilon = epsilon
        self.count = heads * head_dim
        self._library = ctypes.CDLL(str(self.library_path))
        self._abi = self._library.qwen35_host_k_replay_abi_version
        self._abi.argtypes = []
        self._abi.restype = ctypes.c_int
        if self._abi() != ABI_VERSION:
            raise RuntimeError(
                f"native host K replay ABI is {self._abi()}, expected {ABI_VERSION}")
        self._error = self._library.qwen35_host_k_replay_error_string
        self._error.argtypes = [ctypes.c_int]
        self._error.restype = ctypes.c_char_p
        self._replay = self._library.qwen35_host_k_replay_f16
        self._replay.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_double, ctypes.c_void_p, ctypes.c_size_t,
        ]
        self._replay.restype = ctypes.c_int
        self._pack = self._library.qwen35_pack_f16_from_f64
        self._pack.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                               ctypes.c_void_p, ctypes.c_size_t]
        self._pack.restype = ctypes.c_int

    def _check(self, status: int) -> None:
        if status:
            detail = self._error(status)
            rendered = detail.decode("ascii", "replace") if detail else "unknown"
            raise ValueError(f"native host K replay failed ({status}): {rendered}")

    def prepare_gamma(self, values: Iterable[float]) -> array:
        return _double_array(values, self.head_dim, "gamma")

    def prepare_rope(self, rope_cos: Iterable[float],
                     rope_sin: Iterable[float]) -> tuple[array, array]:
        return (_double_array(rope_cos, self.rotary_dim, "rope_cos"),
                _double_array(rope_sin, self.rotary_dim, "rope_sin"))

    def replay(self, k_prerope_f32le: bytes, gamma: array,
               rope_cos: Sequence[float], rope_sin: Sequence[float]) -> bytes:
        cos, sin = self.prepare_rope(rope_cos, rope_sin)
        return self.replay_prepared(k_prerope_f32le, gamma, cos, sin)

    def replay_prepared(self, k_prerope_f32le: bytes, gamma: array,
                        rope_cos: array, rope_sin: array) -> bytes:
        if len(k_prerope_f32le) != self.count * 4:
            raise ValueError(
                f"k_prerope has {len(k_prerope_f32le)} bytes, "
                f"expected {self.count * 4}")
        if gamma.typecode != "d" or len(gamma) != self.head_dim:
            raise ValueError("gamma is not a prepared native double buffer")
        if rope_cos.typecode != "d" or len(rope_cos) != self.rotary_dim \
                or rope_sin.typecode != "d" \
                or len(rope_sin) != self.rotary_dim:
            raise ValueError("RoPE is not a prepared native double buffer")
        output = bytearray(self.count * 2)
        k_pointer = ctypes.cast(
            ctypes.c_char_p(k_prerope_f32le), ctypes.c_void_p)
        out_buffer = (ctypes.c_ubyte * len(output)).from_buffer(output)
        status = self._replay(
            k_pointer, len(k_prerope_f32le),
            _array_pointer(gamma), len(gamma),
            _array_pointer(rope_cos), len(rope_cos),
            _array_pointer(rope_sin), len(rope_sin),
            self.heads, self.head_dim, self.rotary_dim, self.epsilon,
            ctypes.cast(out_buffer, ctypes.c_void_p), len(output))
        self._check(status)
        return bytes(output)

    def pack_f16(self, values: Iterable[float]) -> bytes:
        packed_values = array("d", (float(value) for value in values))
        output = bytearray(len(packed_values) * 2)
        if not packed_values:
            return b""
        out_buffer = (ctypes.c_ubyte * len(output)).from_buffer(output)
        status = self._pack(
            _array_pointer(packed_values), len(packed_values),
            ctypes.cast(out_buffer, ctypes.c_void_p), len(output))
        self._check(status)
        return bytes(output)
