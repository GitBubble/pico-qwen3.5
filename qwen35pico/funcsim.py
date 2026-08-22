# SPDX-License-Identifier: Apache-2.0
# Vendored from the svp_nnn enablement tree (function-level extraction;
# behavior-identical). Origin noted per block.
"""libinstsim (funcsim) execution + scoring helpers.

Needs: docker image svp-pico-amd64:latest, an sdk tree at
<root>/scratchpad/svp_sdk, and the sim probe binary at
<root>/scratchpad/sim_probe/probe (build via the vendor toolchain; see
docs).  Root defaults to the repo containing this package and can be
overridden with QWEN35_PICO_ROOT.
"""
import os
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np

REPO = Path(os.environ.get(
    "QWEN35_PICO_ROOT",
    Path(__file__).resolve().parent.parent))
C4_STRIDE = 16

# from funcsim_minicpm5_layer._to_c4
def _to_c4(payload: bytes, want: int, element: int = 4) -> bytes:
    """Widen a dense f32 buffer into the OM's 16-byte-per-element carrier."""
    if want == len(payload):
        return payload
    if want != len(payload) * (C4_STRIDE // element):
        raise ValueError(f"cannot map {len(payload)} onto {want}")
    pad = bytes(C4_STRIDE - element)
    return b"".join(payload[i:i + element] + pad
                    for i in range(0, len(payload), element))


# from funcsim_minicpm5_layer._from_c4
def _from_c4(payload: bytes, element: int = 4) -> bytes:
    return b"".join(payload[i:i + element]
                    for i in range(0, len(payload), C4_STRIDE))


# from funcsim_minicpm5_layer._cosine
def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(a @ b / (na * nb))


# from funcsim_minicpm5_layer._describe
def _describe(name: str, got: np.ndarray, want: np.ndarray) -> dict:
    return {
        "tensor": name,
        "cosine": _cosine(got, want),
        "absmax": float(np.abs(got).max()),
        "absmax_reference": float(np.abs(want).max()),
        "distinct": int(np.unique(got).size),
        "distinct_reference": int(np.unique(want).size),
        "norm_ratio": float(np.linalg.norm(got.astype(np.float64))
                            / max(np.linalg.norm(want.astype(np.float64)), 1e-30)),
    }


# from funcsim_minicpm5_layer._sdk_mount
def _sdk_mount() -> tuple[str, str]:
    """Resolve ``scratchpad/svp_sdk`` even when it is a symlink out of the tree."""
    link = REPO / "scratchpad" / "svp_sdk"
    if not link.exists():
        raise SystemExit(f"SDK not found at {link}")
    return str(link.resolve()), "/sdk"


# from funcsim_minicpm5_layer._run_probe
def _run_probe(om: Path, inputs: Sequence[Path], out_prefix: Path,
               image: str, platform: str, timeout: float) -> str:
    host_sdk, container_sdk = _sdk_mount()
    rel = lambda p: str(Path(p).resolve().relative_to(REPO))
    argv = ["./scratchpad/sim_probe/probe", "--om", rel(om)]
    for path in inputs:
        argv += ["--input", rel(path)]
    argv += ["--output-prefix", rel(out_prefix)]
    script = (
        f'SIM=$(ls -d {container_sdk}/extracted_Ascend-toolkit-*/toolkit/tools/sim | head -1)\n'
        f'[ -n "$SIM" ] || {{ echo SDK_MISSING; exit 3; }}\n'
        f'export LD_LIBRARY_PATH="$SIM/lib:$LD_LIBRARY_PATH"\n'
        + " ".join(argv) + "\n")
    command = ["docker", "run", "--rm", "--platform", platform,
               "-v", f"{REPO}:/work", "-v", f"{host_sdk}:{container_sdk}:ro",
               "-w", "/work", image, "bash", "-c", script]
    done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise SystemExit(
            f"probe failed rc={done.returncode}\n--- stdout ---\n{done.stdout}"
            f"\n--- stderr ---\n{done.stderr}")
    return done.stdout
