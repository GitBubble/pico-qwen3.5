# SPDX-License-Identifier: Apache-2.0
# Vendored from the svp_nnn enablement tree (function-level extraction;
# behavior-identical). Origin noted per block.
"""ATC compile drivers (docker exec into the hot sim container)."""
import os
import re
import shlex
import struct
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(os.environ.get(
    "QWEN35_PICO_ROOT",
    Path(__file__).resolve().parent.parent))
CUSTOM_LIB = ROOT / "vendor/euler_ss928/9_custom/output/lib/libsvp_custom.so"

# from experiment_minicpm_optimal_layer_extrms._atc_custom
def _atc_custom(output_dir: Path, stem: str, inputs: Sequence[str],
                input_shape: str, input_type: str, custom_lib: Path) -> Path:
    """``layer0_build._atc`` plus ``--custom_ops_lib``."""
    output_dir = output_dir.resolve()
    work = output_dir / f"atc_{stem}"
    work.mkdir(parents=True, exist_ok=True)
    relative = output_dir.relative_to(ROOT)
    image_list = ";".join(
        f"{name}:/work/{relative}/{stem}.{name}.image_list" for name in inputs)
    setup = r'''
ATC_ROOT=$(ls -d /work/scratchpad/svp_sdk/extracted_Ascend-atc-*/atc 2>/dev/null | head -1)
SIM_ROOT=$(ls -d /work/scratchpad/svp_sdk/extracted_Ascend-toolkit-*/toolkit/tools/sim 2>/dev/null | head -1)
export PATH="$ATC_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$SIM_ROOT/lib:$ATC_ROOT/lib64:$ATC_ROOT/third_party_lib:${LD_LIBRARY_PATH:-}"
'''
    command = (
        "$ATC_ROOT/bin/atc", f"--model=/work/{relative}/{stem}.onnx",
        "--framework=5", "--npu_arch=V101", f"--input_shape={input_shape}",
        f"--input_type={input_type}", f"--image_list={image_list}",
        f"--custom_ops_lib=/work/{custom_lib.relative_to(ROOT)}",
        "--compile_mode=1", "--online_model_type=1", "--dump_data=4")
    rendered = " ".join(
        token if token.startswith("$") else shlex.quote(token)
        for token in command)
    completed = subprocess.run((
        "docker", "exec", "-w", f"/work/{work.relative_to(ROOT)}",
        os.environ.get("PICO_HOT_CONTAINER", "svp-pico-hot"),
        "bash", "-lc", setup + "\n" + rendered), cwd=ROOT,
        text=True, capture_output=True)
    (output_dir / f"{stem}.atc.stdout.log").write_text(completed.stdout)
    (output_dir / f"{stem}.atc.stderr.log").write_text(completed.stderr)
    generated = work / "inst.om"
    if completed.returncode or not generated.is_file() \
            or generated.read_bytes()[:4] != b"PICO":
        tail = (completed.stderr or completed.stdout)[-1200:]
        raise RuntimeError(f"{stem} ATC capture failed:\n{tail}")
    owner = output_dir / f"{stem}.owner.om"
    owner.write_bytes(generated.read_bytes())
    return owner


# from spike_qwen35_op_probes (ACL io helpers)
ACL_DTYPES = {0: np.float32, 1: np.float16, 2: np.int8, 3: np.int32,
              4: np.uint8, 6: np.int16, 7: np.uint16}

_DESC_RE = re.compile(
    r"^\s*(input|output)\[(\d+)\]\.size=(\d+) stride=(\d+) dtype=(-?\d+)")
_DIMS_RE = re.compile(r"^\s*(input|output)\[(\d+)\]\.dims=\[([-0-9,]*)\]")

# from spike_qwen35_op_probes._atc_custom_hp
def _atc_custom_hp(output_dir: Path, stem: str, inputs: Sequence[str],
                   input_shape: str, input_type: str, custom_lib: Path,
                   hp_layers: Sequence[str]) -> Path:
    """``extrms._atc_custom`` plus ``--high_precision_layer`` (local copy --
    the shared helper has no extra-flag slot and existing files stay
    untouched)."""
    import os
    import shlex
    import subprocess
    output_dir = output_dir.resolve()
    work = output_dir / f"atc_{stem}"
    work.mkdir(parents=True, exist_ok=True)
    relative = output_dir.relative_to(ROOT)
    image_list = ";".join(
        f"{name}:/work/{relative}/{stem}.{name}.image_list" for name in inputs)
    setup = r'''
ATC_ROOT=$(ls -d /work/scratchpad/svp_sdk/extracted_Ascend-atc-*/atc 2>/dev/null | head -1)
SIM_ROOT=$(ls -d /work/scratchpad/svp_sdk/extracted_Ascend-toolkit-*/toolkit/tools/sim 2>/dev/null | head -1)
export PATH="$ATC_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$SIM_ROOT/lib:$ATC_ROOT/lib64:$ATC_ROOT/third_party_lib:${LD_LIBRARY_PATH:-}"
'''
    command = (
        "$ATC_ROOT/bin/atc", f"--model=/work/{relative}/{stem}.onnx",
        "--framework=5", "--npu_arch=V101", f"--input_shape={input_shape}",
        f"--input_type={input_type}", f"--image_list={image_list}",
        f"--custom_ops_lib=/work/{custom_lib.relative_to(ROOT)}",
        f"--high_precision_layer={';'.join(hp_layers)}",
        "--compile_mode=1", "--online_model_type=1", "--dump_data=4")
    rendered = " ".join(
        token if token.startswith("$") else shlex.quote(token)
        for token in command)
    completed = subprocess.run((
        "docker", "exec", "-w", f"/work/{work.relative_to(ROOT)}",
        os.environ.get("PICO_HOT_CONTAINER", "svp-pico-hot"),
        "bash", "-lc", setup + "\n" + rendered), cwd=ROOT,
        text=True, capture_output=True)
    (output_dir / f"{stem}.atc.stdout.log").write_text(completed.stdout)
    (output_dir / f"{stem}.atc.stderr.log").write_text(completed.stderr)
    generated = work / "inst.om"
    if completed.returncode or not generated.is_file() \
            or generated.read_bytes()[:4] != b"PICO":
        tail = (completed.stderr or completed.stdout)[-1200:]
        raise RuntimeError(f"{stem} ATC capture failed:\n{tail}")
    owner = output_dir / f"{stem}.owner.om"
    owner.write_bytes(generated.read_bytes())
    return owner


# from spike_qwen35_op_probes._parse_desc
def _parse_desc(stdout: str) -> tuple[list[dict], list[dict]]:
    slots = {"input": [], "output": []}
    for line in stdout.splitlines():
        m = _DESC_RE.match(line)
        if m:
            kind, idx = m.group(1), int(m.group(2))
            assert idx == len(slots[kind]), "descriptor lines out of order"
            slots[kind].append({"size": int(m.group(3)),
                                "stride": int(m.group(4)),
                                "dtype": int(m.group(5)), "dims": None})
            continue
        m = _DIMS_RE.match(line)
        if m and m.group(3):
            kind, idx = m.group(1), int(m.group(2))
            slots[kind][idx]["dims"] = [int(v) for v in m.group(3).split(",")]
    return slots["input"], slots["output"]


# from spike_qwen35_op_probes._pitch
def _pitch(info: dict, notes: list[str], tag: str) -> tuple[int, int, int]:
    """(nrows, dense row bytes, pitched row bytes) for a descriptor slot."""
    dims = info["dims"]
    dtype = ACL_DTYPES.get(info["dtype"])
    if dtype is None:
        raise RuntimeError(f"{tag}: unsupported acl dtype {info['dtype']}")
    row = dims[-1] if dims else 1
    nrows = max(1, int(np.prod(dims[:-1]))) if dims else 1
    row_bytes = row * np.dtype(dtype).itemsize
    if nrows and info["size"] % nrows == 0 \
            and info["size"] // nrows >= row_bytes:
        pitched = info["size"] // nrows
    else:
        notes.append(f"{tag}: size {info['size']} not row-pitched over dims "
                     f"{dims}; staging dense with tail padding")
        pitched = row_bytes
    return nrows, row_bytes, pitched


# from spike_qwen35_op_probes._pack
def _pack(array: np.ndarray, info: dict, notes: list[str], tag: str) -> bytes:
    dims = info["dims"]
    dtype = ACL_DTYPES[info["dtype"]]
    if dims is None or int(np.prod(dims)) != array.size:
        raise RuntimeError(
            f"{tag}: SHAPE LOSS -- onnx {list(array.shape)} vs om dims {dims}")
    nrows, row_bytes, pitched = _pitch(info, notes, tag)
    data = np.ascontiguousarray(
        array.reshape(nrows, -1).astype(dtype))
    buf = bytearray(info["size"])
    for r in range(nrows):
        buf[r * pitched: r * pitched + row_bytes] = data[r].tobytes()
    return bytes(buf)


# from spike_qwen35_op_probes._unpack
def _unpack(blob: bytes, info: dict, notes: list[str], tag: str) -> np.ndarray:
    dtype = ACL_DTYPES[info["dtype"]]
    nrows, row_bytes, pitched = _pitch(info, notes, tag)
    rows = [np.frombuffer(blob[r * pitched: r * pitched + row_bytes], dtype)
            for r in range(nrows)]
    return np.stack(rows).astype(np.float64).reshape(-1)
