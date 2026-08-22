# SPDX-License-Identifier: Apache-2.0
# Vendored from the svp_nnn enablement tree (function-level extraction;
# behavior-identical). Origin noted per block.
"""Persistent-executor wire protocol (constants + IO). stdlib-only."""
import os
import select
import struct
import time
from typing import BinaryIO

# from pico_minicpm5_split_board_runner (constants)
PERSISTENT_PROTOCOL_VERSION = 1
PERSISTENT_READY_MAGIC = 0x31525850
PERSISTENT_REQUEST_MAGIC = 0x31514550
PERSISTENT_RESPONSE_MAGIC = 0x31534550
PERSISTENT_OP_EXECUTE = 1
PERSISTENT_OP_SHUTDOWN = 2
# Resident-input ops.  Each model's device input buffers are allocated once and
# already survive across executes; op 1 just overwrites all of them every call.
# For decode that is the dominant cost -- the KV window grows by one row per
# token, so re-sending it whole spends ~34% of the token budget pushing
# unchanged bytes through a pipe.  Op 3 writes only the bytes that moved, op 4
# executes against the retained buffers.  Needs an executor built from
# pypto/tools/pico_persistent_acl_executor.c at or after the resident-op change.
PERSISTENT_OP_WRITE_INPUT = 3
PERSISTENT_OP_EXECUTE_RESIDENT = 4
# Reduce a vocab-sized FP32 output to (index, value) inside the executor.  The
# head publishes 522 KB of logits only so the host can take an argmax; shipping
# that across the pipe costs 2.4 ms/token, and this board's Python has no numpy
# so the reduction after it is worse than the transfer.
PERSISTENT_OP_ARGMAX = 5
PERSISTENT_MAX_MODELS = 128
# The binary protocol can describe 128 models, but a real SS928 admission
# rejected the 65th resident model with runtime error 500004.  Runtime model
# tables therefore fail closed at the observed 64-handle device limit.  The
# larger protocol limit remains useful for host-only protocol qualification.
PERSISTENT_RUNTIME_MODEL_LIMIT = 64
PERSISTENT_PHASE_STARTUP = "startup"
PERSISTENT_PHASE_STEADY = "steady"
PERSISTENT_PHASES = (PERSISTENT_PHASE_STARTUP, PERSISTENT_PHASE_STEADY)
PERSISTENT_MAX_MODEL_IO = 64
PERSISTENT_MAX_ERROR_BYTES = 4096
PERSISTENT_MAX_TENSOR_BYTES = 1 << 34
_PERSISTENT_READY = struct.Struct("<IHHII")
_PERSISTENT_COUNTS = struct.Struct("<II")
_PERSISTENT_REQUEST = struct.Struct("<IHHIIII")
_PERSISTENT_RESPONSE = struct.Struct("<IHHIIII")
_PERSISTENT_U64 = struct.Struct("<Q")
# One embedded write inside a resident execute frame: input index, flags,
# destination offset, byte length.  A PAYLOAD write is followed by that many
# bytes; a CHAIN write is followed by _PERSISTENT_CHAIN naming the producing
# model/output, and the bytes are copied device-to-device without ever crossing
# the pipe -- which is what a split decode schedule needs at each layer
# boundary, where the hidden state would otherwise be read back and written
# forward for no reason.
_PERSISTENT_WRITE = struct.Struct("<IIQQ")
_PERSISTENT_CHAIN = struct.Struct("<IIQ")
PERSISTENT_WRITE_FLAG_PAYLOAD = 0
PERSISTENT_WRITE_FLAG_CHAIN = 1


class ExecutionError(RuntimeError):
    """One native segment or a byte-layout contract failed."""


# io helpers
def _read_exact_until(stream: BinaryIO, size: int, deadline: float) -> bytes:
    """Read one protocol field with a single monotonic deadline."""
    chunks = bytearray()
    while len(chunks) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ExecutionError("persistent ACL executor response timed out")
        try:
            readable, _, _ = select.select([stream], [], [], remaining)
        except InterruptedError:
            continue
        except (OSError, ValueError) as exc:
            raise ExecutionError(
                f"persistent ACL executor protocol wait failed: {exc}") from exc
        if not readable:
            raise ExecutionError("persistent ACL executor response timed out")
        try:
            chunk = os.read(stream.fileno(), size - len(chunks))
        except OSError as exc:
            raise ExecutionError(
                f"persistent ACL executor protocol read failed: {exc}") from exc
        if not chunk:
            raise ExecutionError("persistent ACL executor closed its protocol pipe")
        chunks.extend(chunk)
    return bytes(chunks)


def _write_all(stream: BinaryIO, payload: bytes) -> None:
    """Write a whole binary protocol field even when the pipe short-writes."""
    view = memoryview(payload)
    written = 0
    while written < len(view):
        count = stream.write(view[written:])
        if count is None or count <= 0:
            raise ExecutionError(
                "persistent ACL executor protocol pipe short-wrote")
        written += count
