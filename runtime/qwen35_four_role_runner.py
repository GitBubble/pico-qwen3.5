#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed Qwen V0.1.0 four-role board runner.

Logical roles are ``vision_encoder``, ``prefill``, ``decode`` and ``lm_head``.
Legacy bundles alias the M=1 prefill/decode artifacts.  A V0.2.1 fixed-256
bundle may instead bind ``prefill`` to the image-row requant handle and
``decode`` to the text handle.  The host selects the former only for image
tokens and carries recurrent state directly across the handle boundary.

The response-first text ABI returns only the first 18 small attention rows
(36 KiB) per position.  Final hidden chains directly to the head and packed
conv/S outputs self-chain on device; neither large state tensor crosses the
host pipe.  K cache publication retains the qualified native host replay,
with ``--legacy-host-k-replay`` as an exact restore path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Sequence


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pico_minicpm5_split_board_runner as protocol  # noqa: E402
import probe_om_execute_latency as probe  # noqa: E402
import qwen35_host_k_replay as host_k  # noqa: E402
import qwen35_pd_state as pd_state  # noqa: E402


SCHEMA = "pico.qwen35.four_role_runner_report.v1"
BUNDLE_SCHEMA = "pico.qwen35.four_role_bundle.v1"
V010_CONTROL_SCHEMA = "pico.qwen35.v010_control_four_role_bundle.v1"
INPUT_ORDER = (
    "hidden", "attention_mask", "rope_cos", "rope_sin",
    "k_cache_all", "v_cache_all", "conv_state_all", "S_all")
STATE_OUTPUTS = ("conv_new_all", "S_new_all")
V021_PRODUCTION_SCOPE = {
    "requests": "single",
    "soc": "SS928/Hi3403",
    "context_max": 1024,
    "multimodal_resolution": [256, 256],
    "inputs": ["token_ids", "prepared_vision_rows_f32_64x1024"],
    "excluded": [
        "raw-image preprocessing", "tokenizer API", "concurrent serving",
        "wide/chunked prefill",
    ],
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"FAIL-CLOSED: {message}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_path(bundle_path: Path, record: dict, role: str) -> Path:
    entry = record["artifacts"][role]
    return (bundle_path.parent / entry["file"]).resolve()


def load_bundle(path: Path, *, multimodal: bool | None = None) -> dict:
    path = path.resolve()
    require(path.is_file(), f"bundle manifest missing: {path}")
    record = json.loads(path.read_text())
    require(record.get("schema") == BUNDLE_SCHEMA, "bundle schema drift")
    production = record.get("production_eligible")
    require(isinstance(production, bool),
            "production_eligible must be an explicit boolean")
    if production:
        require(record.get("version_scope")
                == "V0.2.1 narrow production release",
                "production bundle version scope drift")
        require(record.get("production_scope") == V021_PRODUCTION_SCOPE,
                "production bundle scope drift")
    require(record.get("logical_roles") == [
        "vision_encoder", "prefill", "decode", "lm_head"],
        "logical role order drift")
    required = {
        "vision_encoder", "prefill", "decode", "lm_head",
        "token_embedding", "libqwen35_host_k_replay"}
    require(set(record.get("artifacts", {})) == required,
            "bundle artifact roster drift")
    # A deployment may stage only the physical handles needed for one mode.
    # The manifest roster remains closed, while ``None`` retains the strict
    # all-artifact audit used by the bundle tests and publication tooling.
    staged = set(required)
    if multimodal is not None:
        staged = {
            "prefill", "decode", "lm_head", "token_embedding",
            "libqwen35_host_k_replay",
        }
        if multimodal:
            staged.add("vision_encoder")
    inode_hashes: dict[tuple[int, int], str] = {}
    for role in sorted(staged):
        entry = record["artifacts"][role]
        artifact = artifact_path(path, record, role)
        require(artifact.is_file() and not artifact.is_symlink(),
                f"{role} is not a physical regular file")
        stat = artifact.stat()
        key = (stat.st_dev, stat.st_ino)
        if key not in inode_hashes:
            inode_hashes[key] = sha256(artifact)
        actual_sha = inode_hashes[key]
        require(stat.st_size == entry["bytes"]
                and actual_sha == entry["sha256"],
                f"{role} artifact binding drift")
    prefill = artifact_path(path, record, "prefill")
    decode = artifact_path(path, record, "decode")
    text = record["runtime"]["text_core"]
    modality_switch = text.get("modality_switch")
    if modality_switch is None:
        require(record["artifacts"]["prefill"].get("byte_alias_of") == "decode"
                and os.path.samefile(prefill, decode),
                "prefill/decode must be one exact physical handle")
    else:
        require(modality_switch == {
            "enabled": True,
            "image_handle_role": "prefill",
            "text_handle_role": "decode",
            "image_token_id": 248056,
            "image_host_divisor": 8.0,
            "state_frame": "shared",
        }, "fixed256 modality-switch contract drift")
        require(record["artifacts"]["prefill"].get("byte_alias_of") is None
                and not os.path.samefile(prefill, decode),
                "modality-switch prefill/decode must be distinct handles")
    require(tuple(text["input_order"]) == INPUT_ORDER,
            "text input order drift")
    if record.get("variant_schema") == V010_CONTROL_SCHEMA:
        require(text["output_order"][:2] == ["conv_new_all", "S_new_all"]
                and text["output_order"][-1] == "L23_hidden",
                "V0.1 control output order drift")
        prefix = int(text["response_prefix_outputs"])
        require(prefix == 20 and text["response_prefix_bytes"] == sum(
            int(text["output_descriptors"][name]["size"])
            for name in text["output_order"][:prefix]),
            "V0.1 control response prefix drift")
    else:
        require(text["output_order"][-3:] == [
            "L23_hidden", "conv_new_all", "S_new_all"],
            "response-first text output order drift")
        require(text["response_prefix_outputs"] == 18
                and text["response_prefix_bytes"] == 36864,
                "text response prefix drift")
    return record


def payload(slot: int, data: bytes, offset: int = 0) -> bytes:
    return (protocol._PERSISTENT_WRITE.pack(
        slot, protocol.PERSISTENT_WRITE_FLAG_PAYLOAD, offset, len(data)) + data)


def chain(slot: int, length: int, source_model: int,
          source_output: int, offset: int = 0) -> bytes:
    return (protocol._PERSISTENT_WRITE.pack(
        slot, protocol.PERSISTENT_WRITE_FLAG_CHAIN, offset, length)
        + protocol._PERSISTENT_CHAIN.pack(source_model, source_output, 0))


def frame(model: int, public_inputs: int, out_sizes: Sequence[int],
          writes: Sequence[bytes]) -> bytes:
    return (protocol._PERSISTENT_REQUEST.pack(
        protocol.PERSISTENT_REQUEST_MAGIC,
        protocol.PERSISTENT_PROTOCOL_VERSION,
        protocol.PERSISTENT_OP_EXECUTE_RESIDENT,
        model, public_inputs, len(out_sizes), len(writes))
        + b"".join(protocol._PERSISTENT_U64.pack(size) for size in out_sizes)
        + b"".join(writes))


def check_sequence_bound(prompt_tokens: int, max_new: int, context: int) -> int:
    require(prompt_tokens > 0, "prompt must contain at least one token")
    require(max_new > 0, "max_new must be positive")
    total = prompt_tokens + max_new - 1
    require(total <= context,
            f"sequence uses {total} positions, context limit is {context}")
    return total


def pd_position_plan(
        prompt_tokens: int, max_new: int, context: int, *,
        stop_after_position: int | None = None,
        export_state: bool = False,
        imported_next_position: int | None = None) -> tuple[int, int, int]:
    """Return ``(total, start, scheduled_stop)`` for one runner process."""
    total = check_sequence_bound(prompt_tokens, max_new, context)
    require(not (export_state and imported_next_position is not None),
            "PD export and import are mutually exclusive")
    if export_state:
        require(stop_after_position is None,
                "PD export cannot be combined with stop-after-position")
        return total, 0, prompt_tokens
    if imported_next_position is not None:
        require(stop_after_position is None,
                "PD import cannot be combined with stop-after-position")
        require(imported_next_position == prompt_tokens,
                "PD state is not at the prompt/decode boundary")
        require(imported_next_position <= total,
                "PD state begins beyond the scheduled sequence")
        return total, imported_next_position, total
    if stop_after_position is not None:
        require(0 <= stop_after_position < total,
                "stop-after-position leaves the scheduled sequence")
        return total, 0, stop_after_position + 1
    return total, 0, total


def pack_hidden_row(dense_f32: bytes, hidden: int, descriptor: dict) -> bytes:
    require(len(dense_f32) == hidden * 4, "dense hidden row byte count drift")
    require(descriptor == {
        "size": hidden * 16, "stride": 16, "dtype": 0,
        "dims": [1, hidden, 1, 1]}, "hidden descriptor drift")
    result = bytearray(descriptor["size"])
    for row in range(hidden):
        result[row * 16:row * 16 + 4] = dense_f32[row * 4:row * 4 + 4]
    return bytes(result)


def pack_scaled_hidden_row(dense_f32: bytes, hidden: int, descriptor: dict,
                           divisor: float) -> bytes:
    require(divisor > 0.0, "hidden row divisor must be positive")
    require(len(dense_f32) == hidden * 4, "dense hidden row byte count drift")
    if divisor == 1.0:
        return pack_hidden_row(dense_f32, hidden, descriptor)
    values = struct.unpack(f"<{hidden}f", dense_f32)
    scaled = struct.pack(f"<{hidden}f", *(value / divisor for value in values))
    return pack_hidden_row(scaled, hidden, descriptor)


def embedding_hidden(stream, token: int, hidden: int, descriptor: dict) -> bytes:
    require(token >= 0, "negative token id")
    offset = token * hidden * 2
    stream.seek(offset)
    raw = stream.read(hidden * 2)
    require(len(raw) == hidden * 2, f"embedding row {token} is out of range")
    values = struct.unpack(f"<{hidden}e", raw)
    dense = struct.pack(f"<{hidden}f", *values)
    return pack_hidden_row(dense, hidden, descriptor)


def parse_prompt_ids(path: Path) -> list[int]:
    raw = path.read_bytes()
    if path.suffix.lower() == ".json":
        value = json.loads(raw)
        if isinstance(value, dict):
            value = value.get("prompt_ids")
        require(isinstance(value, list)
                and value and all(isinstance(token, int) for token in value),
                "JSON prompt_ids must be a non-empty integer list")
        return value
    require(len(raw) > 0 and len(raw) % 8 == 0,
            "binary prompt ids must be non-empty little-endian int64")
    return list(struct.unpack(f"<{len(raw) // 8}q", raw))


def kv_offset(attn_ordinal: int, head: int, position: int, *,
              heads: int, past: int, head_dim: int) -> int:
    require(0 <= attn_ordinal < 6 and 0 <= head < heads,
            "K/V owner or head is out of range")
    require(0 <= position < past, "K/V position is out of cache range")
    return (((attn_ordinal * heads + head) * past + position)
            * head_dim * 2)


def kv_publication_writes(
        input_slot: dict[str, int], k_cache: bytes | bytearray,
        v_cache: bytes | bytearray, *, prior_position: int,
        heads: int, past: int, head_dim: int,
        seed_full_cache: bool = False) -> tuple[bytes, ...]:
    """Build either the one-time PD seed or monolithic incremental writes."""
    cache_size = 6 * heads * past * head_dim * 2
    require(len(k_cache) == cache_size and len(v_cache) == cache_size,
            "K/V cache mirror byte count drift")
    require(set(input_slot) >= {"k_cache_all", "v_cache_all"},
            "K/V input slot mapping drift")
    if seed_full_cache:
        return (
            payload(input_slot["k_cache_all"], bytes(k_cache)),
            payload(input_slot["v_cache_all"], bytes(v_cache)),
        )
    writes = []
    row_bytes = head_dim * 2
    for attn in range(6):
        for source, name in ((k_cache, "k_cache_all"),
                             (v_cache, "v_cache_all")):
            for head in range(heads):
                offset = kv_offset(
                    attn, head, prior_position, heads=heads, past=past,
                    head_dim=head_dim)
                writes.append(payload(
                    input_slot[name],
                    bytes(source[offset:offset + row_bytes]), offset))
    return tuple(writes)


def needs_full_kv_seed(*, imported_first_position: bool,
                       current_model_i: int,
                       prior_model_i: int | None) -> bool:
    """Return whether this invocation crosses a physical K/V owner seam.

    K/V input storage belongs to a physical text handle.  Incremental row
    publication is sufficient only while consecutive positions execute on
    the same handle.  A PD resume starts a fresh handle, and the fixed-256
    modality switch crosses decode->image and image->decode handles; both
    cases must seed the complete host mirror before resuming row updates.
    """
    return (imported_first_position
            or (prior_model_i is not None
                and current_model_i != prior_model_i))


def validate_ready(record: dict, ready: Sequence[Sequence[Sequence[int]]],
                   multimodal: bool, *,
                   modality_switch_active: bool | None = None) -> dict[str, int]:
    dual_configured = (
        record["runtime"]["text_core"].get("modality_switch") is not None)
    dual_text = (dual_configured if modality_switch_active is None
                 else modality_switch_active)
    require(not dual_text or dual_configured,
            "cannot activate an absent modality switch")
    expected_models = (1 if multimodal else 0) + (2 if dual_text else 1) + 1
    require(len(ready) == expected_models,
            f"runtime returned {len(ready)} models, expected {expected_models}")
    first_text_i = 1 if multimodal else 0
    prefill_i = first_text_i if dual_text else first_text_i
    decode_i = first_text_i + 1 if dual_text else first_text_i
    head_i = decode_i + 1
    text = record["runtime"]["text_core"]
    wanted_inputs = tuple(
        text["input_descriptors"][name]["size"] for name in INPUT_ORDER)
    wanted_outputs = tuple(
        text["output_descriptors"][name]["size"]
        for name in text["output_order"])
    for role, model_i in (("prefill", prefill_i), ("decode", decode_i)):
        if role == "prefill" and not dual_text:
            continue
        text_inputs = tuple(int(value) for value in ready[model_i][0])
        text_outputs = tuple(int(value) for value in ready[model_i][1])
        require(len(text_inputs) == len(INPUT_ORDER) + 2
                and text_inputs[:len(INPUT_ORDER)] == wanted_inputs,
                f"{role} runtime input descriptors drift")
        require(text_outputs == wanted_outputs,
                f"{role} runtime output descriptors drift")
    head = record["runtime"]["head"]
    head_inputs = tuple(int(value) for value in ready[head_i][0])
    head_outputs = tuple(int(value) for value in ready[head_i][1])
    require(head_inputs[:1] == (head["input_sizes"][0]["size"],)
            and head_outputs == tuple(
                row["size"] for row in head["output_sizes"]),
            "head runtime descriptor drift")
    if multimodal:
        vision = record["runtime"]["vision"]
        require(tuple(ready[0][0]) == tuple(vision["runtime_input_sizes"])
                and tuple(ready[0][1]) == tuple(
                    vision["runtime_output_sizes"]),
                "vision runtime descriptor drift")
    indices = {"vision": 0 if multimodal else -1,
               "text": decode_i, "head": head_i}
    if dual_text:
        indices.update({"prefill": prefill_i, "decode": decode_i})
    return indices


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True)
    parser.add_argument("--library-path", type=Path, action="append",
                        default=[], dest="library_paths")
    parser.add_argument("--prompt-ids-file", type=Path, required=True)
    vision_source = parser.add_mutually_exclusive_group()
    vision_source.add_argument(
        "--pixel-values", type=Path,
        help="fixed-256 [256,1536] FP32 patch matrix; invoke vision resident")
    vision_source.add_argument(
        "--vision-rows", type=Path,
        help="precomputed board-qualified fixed-256 [64,1024] FP32 rows")
    parser.add_argument("--image-token-id", type=int)
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--golden-ids", type=int, nargs="*", default=[])
    parser.add_argument("--legacy-host-k-replay", action="store_true")
    parser.add_argument(
        "--host-state-roundtrip", action="store_true",
        help="diagnostic restore: read packed conv/S outputs and feed them "
             "back as payloads instead of resident output-to-input chains")
    parser.add_argument(
        "--host-hidden-to-head", action="store_true",
        help="diagnostic restore: read the 16 KiB final hidden output and "
             "feed it to the head as a payload instead of an output chain")
    parser.add_argument(
        "--all-models-no-cache", action="store_true",
        help="allocate every physical handle through the executor's uncached "
             "path (community-driver memory compatibility)")
    parser.add_argument(
        "--stop-after-position", type=int,
        help="diagnostic: execute through this zero-based position, then stop")
    pd_mode = parser.add_mutually_exclusive_group()
    pd_mode.add_argument(
        "--pd-export-state", type=Path,
        help="run through the prompt boundary and atomically export "
             "Qwen35PdStateV1")
    pd_mode.add_argument(
        "--pd-import-state", type=Path,
        help="resume decode from a prompt-boundary Qwen35PdStateV1")
    parser.add_argument("--prompt-argmax", action="store_true",
                        help="diagnostic: run head on prompt-interior positions")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args(argv)

    bundle_path = args.bundle.resolve()
    vision_resident = args.pixel_values is not None
    vision_supplied = vision_resident or args.vision_rows is not None
    record = load_bundle(bundle_path, multimodal=vision_resident)
    runtime = record["runtime"]
    modality_switch = runtime["text_core"].get("modality_switch")
    dual_text = modality_switch is not None
    geometry = runtime["geometry"]
    hidden = int(geometry["hidden"])
    context = int(geometry["context"])
    past = context - 1
    heads = int(geometry["kv_heads"])
    head_dim = int(geometry["head_dim"])
    rotary_dim = int(geometry["rotary_dim"])
    epsilon = float(geometry["epsilon"])
    prompt_ids = parse_prompt_ids(args.prompt_ids_file)
    prompt_sha = pd_state.prompt_ids_sha256(prompt_ids)
    image_token = (runtime["image_token_id"] if args.image_token_id is None
                   else args.image_token_id)
    image_positions = [index for index, token in enumerate(prompt_ids)
                       if token == image_token]
    if args.pd_import_state is not None:
        require(not vision_supplied,
                "PD import resumes after vision consumption; omit vision input")
        multimodal = bool(image_positions)
    else:
        multimodal = vision_supplied
    image_handle_active = dual_text and vision_supplied
    if vision_supplied:
        require(len(image_positions) == 64,
                f"fixed-256 vision needs 64 image tokens, got {len(image_positions)}")
        if vision_resident:
            require(args.pixel_values.stat().st_size == 256 * 1536 * 4,
                    "pixel_values must be exactly [256,1536] FP32")
        else:
            require(args.vision_rows.stat().st_size == 64 * hidden * 4,
                    "vision_rows must be exactly [64,1024] FP32")
    elif args.pd_import_state is None:
        require(not image_positions,
                "prompt has image tokens but no vision source is present")

    text = runtime["text_core"]
    expected_state_sizes = {
        name: int(text["input_descriptors"][name]["size"])
        for name in pd_state.SEGMENT_ORDER
    }
    imported_state = None
    if args.pd_import_state is not None:
        imported_state = pd_state.read_pd_state(
            args.pd_import_state,
            expected_model_sha256=record["artifacts"]["decode"]["sha256"],
            expected_prompt_ids_sha256=prompt_sha,
            expected_segment_sizes=expected_state_sizes,
            expected_context=context, expected_kv_heads=heads,
            expected_head_dim=head_dim,
            expected_next_position=len(prompt_ids))
        require(imported_state.visual_cursor == len(image_positions),
                "PD state visual cursor does not match the bound prompt")
    total, start_position, scheduled = pd_position_plan(
        len(prompt_ids), args.max_new, context,
        stop_after_position=args.stop_after_position,
        export_state=args.pd_export_state is not None,
        imported_next_position=(
            imported_state.next_position if imported_state is not None
            else None))

    models = []
    if vision_resident:
        models.append(artifact_path(bundle_path, record, "vision_encoder"))
    if image_handle_active:
        models.append(artifact_path(bundle_path, record, "prefill"))
    models.extend((artifact_path(bundle_path, record, "decode"),
                   artifact_path(bundle_path, record, "lm_head")))
    executor_args = ()
    if args.all_models_no_cache:
        executor_args = tuple(
            value for model_index in range(len(models))
            for value in ("--no-cache-model", str(model_index)))
    process = probe._start(
        args.executor, models, args.library_paths, 0,
        extra_executor_args=executor_args)
    deadline = time.monotonic() + args.timeout
    indices = None
    report = {
        "schema": SCHEMA, "status": "running", "pass": False,
        "qualified": False, "production_eligible": False,
        "bundle": str(bundle_path), "bundle_sha256": sha256(bundle_path),
        "prompt_ids": prompt_ids, "max_new": args.max_new,
        "multimodal": multimodal, "vision_resident": vision_resident,
        "vision_rows_source": (
            "resident_vision_encoder" if vision_resident else
            "precomputed_board_vision" if args.vision_rows is not None else
            "pd_state_consumed_prompt" if imported_state is not None
            and multimodal else None),
        "image_positions": image_positions,
        "modality_switch": modality_switch,
        "image_handle_active": image_handle_active,
        "host_state_roundtrip": args.host_state_roundtrip,
        "host_hidden_to_head": args.host_hidden_to_head,
        "all_models_no_cache": args.all_models_no_cache,
        "stop_after_position": args.stop_after_position,
        "pd_mode": (
            "export" if args.pd_export_state is not None else
            "import" if args.pd_import_state is not None else "monolithic"),
        "pd_state": ({
            "path": str(args.pd_import_state.resolve()),
            "bytes": args.pd_import_state.stat().st_size,
            "sha256": sha256(args.pd_import_state.resolve()),
        } if args.pd_import_state is not None else None),
        "start_position": start_position, "scheduled_stop": scheduled,
        "generated": (list(imported_state.generated_prefix)
                      if imported_state is not None else []),
        "steps": [],
    }
    try:
        ready = probe._read_ready(process.stdout, len(models), deadline)
        indices = validate_ready(
            record, ready, vision_resident,
            modality_switch_active=image_handle_active)

        def read(size: int) -> bytes:
            return protocol._read_exact_until(process.stdout, size, deadline)

        def respond(out_sizes: Sequence[int]) -> list[bytes]:
            header = read(protocol._PERSISTENT_RESPONSE.size)
            (_magic, _version, status, _index, count,
             error_bytes, _reserved) = protocol._PERSISTENT_RESPONSE.unpack(header)
            require(count == len(out_sizes),
                    f"response count {count}/{len(out_sizes)}")
            if status:
                raise RuntimeError(read(error_bytes).decode("utf-8", "replace"))
            for _ in range(count):
                read(protocol._PERSISTENT_U64.size)
            return [read(size) for size in out_sizes]

        def execute(model: int, public_inputs: int,
                    out_sizes: Sequence[int], writes: Sequence[bytes]) -> list[bytes]:
            protocol._write_all(process.stdin,
                                frame(model, public_inputs, out_sizes, writes))
            process.stdin.flush()
            return respond(out_sizes)

        vision_rows = []
        if vision_resident:
            (vision_output,) = execute(
                indices["vision"], 1,
                tuple(int(value) for value in ready[indices["vision"]][1]),
                (payload(0, args.pixel_values.read_bytes()),))
            require(len(vision_output) == 64 * hidden * 4,
                    "vision output is not [64,1024] FP32")
        elif args.vision_rows is not None:
            vision_output = args.vision_rows.read_bytes()
        if vision_supplied:
            hidden_descriptor = runtime["text_core"]["input_descriptors"][
                "hidden"]
            image_divisor = (float(modality_switch["image_host_divisor"])
                             if dual_text else 1.0)
            vision_rows = [pack_scaled_hidden_row(
                vision_output[row * hidden * 4:(row + 1) * hidden * 4],
                hidden, hidden_descriptor, image_divisor)
                for row in range(64)]

        text_i, head_i = indices["text"], indices["head"]
        input_slot = {name: index for index, name in enumerate(INPUT_ORDER)}
        output_slot = {name: index for index, name in enumerate(
            text["output_order"])}
        response_count = int(text["response_prefix_outputs"])
        if args.host_hidden_to_head:
            response_count = max(
                response_count, output_slot[text["hidden_output"]] + 1)
        if args.host_state_roundtrip:
            response_count = len(text["output_order"])
        response_sizes = tuple(int(value) for value in
                               ready[text_i][1][:response_count])
        full_response_sizes = tuple(int(value) for value in ready[text_i][1])
        if not args.host_state_roundtrip:
            prefix_count = int(text["response_prefix_outputs"])
            require(sum(response_sizes[:prefix_count])
                    == int(text["response_prefix_bytes"]),
                    "response prefix runtime bytes drift")
            if args.host_hidden_to_head:
                hidden_slot = output_slot[text["hidden_output"]]
                require(response_sizes[hidden_slot]
                        == text["output_descriptors"][
                            text["hidden_output"]]["size"],
                        "diagnostic hidden response bytes drift")

        native = None
        prepared_gamma = None
        if not args.legacy_host_k_replay:
            native = host_k.NativeHostKReplay(
                artifact_path(bundle_path, record,
                              "libqwen35_host_k_replay"),
                heads=heads, head_dim=head_dim, rotary_dim=rotary_dim,
                epsilon=epsilon)
            prepared_gamma = {
                layer: native.prepare_gamma(runtime["attn_k_norm"][str(layer)])
                for layer in runtime["attn_layers"]}

        theta = float(geometry["rope_theta"])
        inv = [1.0 / (theta ** ((2 * index) / rotary_dim))
               for index in range(rotary_dim // 2)]
        cache_size = text["input_descriptors"]["k_cache_all"]["size"]
        k_mirror = bytearray(
            imported_state.segments["k_cache_all"]
            if imported_state is not None else bytes(cache_size))
        v_mirror = bytearray(
            imported_state.segments["v_cache_all"]
            if imported_state is not None else bytes(cache_size))
        embedding = artifact_path(bundle_path, record, "token_embedding").open("rb")
        hidden_descriptor = text["input_descriptors"]["hidden"]
        visual_cursor = (imported_state.visual_cursor
                         if imported_state is not None else 0)
        state_payloads: dict[str, bytes] | None = None
        if imported_state is not None:
            state_payloads = {
                "conv_new_all": imported_state.segments["conv_state_all"],
                "S_new_all": imported_state.segments["S_all"],
            }
        generated: list[int] = (
            list(imported_state.generated_prefix)
            if imported_state is not None else [])
        exported_state_outputs: dict[str, bytes] | None = None
        eos_ids = set(runtime.get("eos_ids", []))
        state_model_i: int | None = None

        positions = range(start_position, scheduled)
        if generated and generated[-1] in eos_ids:
            positions = range(start_position, start_position)
        for position in positions:
            began = time.perf_counter()
            phase = "prefill" if position < len(prompt_ids) else "decode"
            token = (prompt_ids[position] if position < len(prompt_ids)
                     else generated[-1])
            if position < len(prompt_ids) and token == image_token:
                hidden_bytes = vision_rows[visual_cursor]
                visual_cursor += 1
                hidden_source = "vision_encoder"
                current_text_i = (indices["prefill"]
                                  if image_handle_active else text_i)
                text_core_role = ("prefill_image" if image_handle_active
                                  else "decode")
            else:
                hidden_bytes = embedding_hidden(
                    embedding, token, hidden, hidden_descriptor)
                hidden_source = "token_embedding"
                current_text_i = text_i
                text_core_role = "decode_text"

            mask = bytearray(struct.pack("<f", geometry["mask_negative"])
                             * context)
            for index in range(position):
                struct.pack_into("<f", mask, index * 4, 0.0)
            struct.pack_into("<f", mask, (context - 1) * 4, 0.0)
            angles = [position * value for value in inv] * 2
            rope_cos = [math.cos(value) for value in angles]
            rope_sin = [math.sin(value) for value in angles]
            prepared_rope = (native.prepare_rope(rope_cos, rope_sin)
                             if native is not None else None)
            writes = [
                payload(input_slot["hidden"], hidden_bytes),
                payload(input_slot["attention_mask"], bytes(mask)),
                payload(input_slot["rope_cos"],
                        struct.pack(f"<{rotary_dim}f", *rope_cos)),
                payload(input_slot["rope_sin"],
                        struct.pack(f"<{rotary_dim}f", *rope_sin)),
            ]
            if position == 0:
                for name in ("k_cache_all", "v_cache_all",
                             "conv_state_all", "S_all"):
                    writes.append(payload(
                        input_slot[name],
                        bytes(text["input_descriptors"][name]["size"])))
            else:
                for input_name, output_name in (
                        ("conv_state_all", "conv_new_all"),
                        ("S_all", "S_new_all")):
                    if state_payloads is None:
                        require(state_model_i is not None,
                                "resident state source is unavailable")
                        writes.append(chain(
                            input_slot[input_name],
                            text["input_descriptors"][input_name]["size"],
                            state_model_i, output_slot[output_name]))
                    else:
                        writes.append(payload(
                            input_slot[input_name], state_payloads[output_name]))
                seed_full_cache = needs_full_kv_seed(
                    imported_first_position=(
                        imported_state is not None
                        and position == start_position),
                    current_model_i=current_text_i,
                    prior_model_i=state_model_i)
                if seed_full_cache:
                    # A fresh decode process or a physical text-handle seam
                    # has no complete persistent cache history.  Seed the
                    # host mirror once; same-handle positions return to
                    # publishing only the newly completed row.
                    writes.extend(kv_publication_writes(
                        input_slot, k_mirror, v_mirror,
                        prior_position=position - 1, heads=heads, past=past,
                        head_dim=head_dim, seed_full_cache=True))
                else:
                    writes.extend(kv_publication_writes(
                        input_slot, k_mirror, v_mirror,
                        prior_position=position - 1, heads=heads, past=past,
                        head_dim=head_dim))

            text_began = time.perf_counter()
            export_boundary = (
                args.pd_export_state is not None
                and position == len(prompt_ids) - 1)
            current_response_sizes = (
                full_response_sizes if export_boundary else response_sizes)
            published = execute(
                current_text_i, len(INPUT_ORDER), current_response_sizes, writes)
            text_ms = (time.perf_counter() - text_began) * 1000
            state_model_i = current_text_i
            if args.host_state_roundtrip or export_boundary:
                current_states = {
                    name: published[output_slot[name]]
                    for name in STATE_OUTPUTS
                }
                if args.host_state_roundtrip:
                    state_payloads = current_states
                if export_boundary:
                    exported_state_outputs = current_states
            elif state_payloads is not None:
                # An imported prompt state crosses the host boundary exactly
                # once.  Subsequent decode positions return to resident chains.
                state_payloads = None
            if position < past:
                for attn, layer in enumerate(runtime["attn_layers"]):
                    k_blob = published[output_slot[f"L{layer}_k_prerope"]]
                    if native is None:
                        k_row = host_k.legacy_replay_row(
                            k_blob, runtime["attn_k_norm"][str(layer)],
                            rope_cos, rope_sin, heads=heads,
                            head_dim=head_dim, rotary_dim=rotary_dim,
                            epsilon=epsilon)
                    else:
                        k_row = native.replay_prepared(
                            k_blob, prepared_gamma[layer],
                            *prepared_rope)
                    v_values = struct.unpack(
                        f"<{heads * head_dim}f",
                        published[output_slot[f"L{layer}_v_cur"]])
                    v_row = b"".join(struct.pack(
                        f"<{head_dim}e",
                        *v_values[head * head_dim:(head + 1) * head_dim])
                        for head in range(heads))
                    for head in range(heads):
                        offset = kv_offset(
                            attn, head, position, heads=heads, past=past,
                            head_dim=head_dim)
                        start, end = head * head_dim * 2, (head + 1) * head_dim * 2
                        k_mirror[offset:offset + head_dim * 2] = k_row[start:end]
                        v_mirror[offset:offset + head_dim * 2] = v_row[start:end]

            run_head = args.prompt_argmax or position >= len(prompt_ids) - 1
            best = value = None
            head_ms = 0.0
            if run_head:
                head_began = time.perf_counter()
                hidden_slot = output_slot[text["hidden_output"]]
                if args.host_hidden_to_head:
                    head_write = payload(0, published[hidden_slot])
                else:
                    head_write = chain(
                        0, ready[head_i][0][0], current_text_i, hidden_slot)
                execute(head_i, 1, (), (head_write,))
                protocol._write_all(process.stdin,
                                    protocol._PERSISTENT_REQUEST.pack(
                    protocol.PERSISTENT_REQUEST_MAGIC,
                    protocol.PERSISTENT_PROTOCOL_VERSION,
                    protocol.PERSISTENT_OP_ARGMAX, head_i,
                    runtime["head"]["logits_slot"], 0, 0))
                process.stdin.flush()
                (blob,) = respond((8,))
                best, value = struct.unpack("<If", blob)
                head_ms = (time.perf_counter() - head_began) * 1000
                if position >= len(prompt_ids) - 1:
                    generated.append(best)

            elapsed = (time.perf_counter() - began) * 1000
            row = {
                "position": position, "phase": phase,
                "input_token": token, "hidden_source": hidden_source,
                "text_core_role": text_core_role,
                "argmax": best, "argmax_value": value,
                "text_core_ms": text_ms, "head_ms": head_ms,
                "total_ms": elapsed,
            }
            report["steps"].append(row)
            if args.profile:
                print(json.dumps(row, sort_keys=True), flush=True)
            if generated and generated[-1] in eos_ids:
                break

        embedding.close()
        expected_visual = sum(
            token == image_token for token in prompt_ids[:scheduled])
        require(not multimodal or visual_cursor == expected_visual,
                f"vision rows consumed {visual_cursor}/{expected_visual}")
        if args.pd_export_state is not None:
            require(exported_state_outputs is not None,
                    "prompt-boundary state outputs were not captured")
            require(len(generated) == 1,
                    "PD export must contain exactly the first generated token")
            state = pd_state.Qwen35PdStateV1(
                model_sha256=record["artifacts"]["decode"]["sha256"],
                prompt_ids_sha256=prompt_sha,
                next_position=len(prompt_ids), context=context,
                kv_heads=heads, head_dim=head_dim,
                visual_cursor=visual_cursor,
                generated_prefix=tuple(generated),
                segments={
                    "k_cache_all": bytes(k_mirror),
                    "v_cache_all": bytes(v_mirror),
                    "conv_state_all": exported_state_outputs["conv_new_all"],
                    "S_all": exported_state_outputs["S_new_all"],
                })
            binding = pd_state.write_pd_state(
                args.pd_export_state, state,
                expected_segment_sizes=expected_state_sizes)
            report["pd_state"] = {
                "path": binding["path"], "bytes": binding["bytes"],
                "sha256": binding["sha256"],
                "schema": binding["metadata"]["schema"],
                "next_position": binding["metadata"]["next_position"],
                "segment_sha256": {
                    name: binding["metadata"]["segments"][name]["sha256"]
                    for name in pd_state.SEGMENT_ORDER},
            }
        report["generated"] = generated
        report["golden_ids"] = args.golden_ids
        report["token_match"] = (
            generated == args.golden_ids if args.golden_ids else None)
        report["host_k_replay"] = (
            "legacy_python" if native is None else "qualified_native")
        report["physical_handles"] = [path.name for path in models]
        report["logical_role_invocations"] = {
            "vision_encoder": 1 if vision_resident else 0,
            "prefill": sum(row["phase"] == "prefill" for row in report["steps"]),
            "decode": sum(row["phase"] == "decode" for row in report["steps"]),
            "lm_head": sum(row["argmax"] is not None for row in report["steps"]),
        }
        report["status"] = "pass"
        report["pass"] = True
        report["qualified"] = bool(args.golden_ids) and bool(
            report["token_match"])
    finally:
        try:
            protocol._write_all(process.stdin, protocol._PERSISTENT_REQUEST.pack(
                protocol.PERSISTENT_REQUEST_MAGIC,
                protocol.PERSISTENT_PROTOCOL_VERSION,
                protocol.PERSISTENT_OP_SHUTDOWN, 0, 0, 0, 0))
            process.stdin.flush()
        except Exception:
            pass
        if process.poll() is None:
            process.terminate()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        temporary.replace(args.report)
    print(json.dumps({
        "status": report["status"], "generated": report["generated"],
        "token_match": report.get("token_match"),
        "report": str(args.report)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
