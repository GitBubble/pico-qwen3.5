# SPDX-License-Identifier: Apache-2.0
# Vendored from the svp_nnn enablement tree (function-level extraction;
# behavior-identical). Origin noted per block.
"""Checkpoint access."""
import numpy as np
from safetensors import safe_open

from .model_spec import ModelSpec

# from pico_layer_builder.load_weights
def load_weights(spec: ModelSpec, layer: int) -> dict[str, np.ndarray]:
    """Every declared role of this layer, FP32, keyed by role name."""
    out: dict[str, np.ndarray] = {}
    with safe_open(str(spec.shard_path), framework="np") as handle:
        available = set(handle.keys())
        for role in spec.layer_roles(layer):
            key = spec.weight_key(layer, role)
            if key not in available:
                raise KeyError(f"missing {key}")
            out[role] = np.asarray(handle.get_tensor(key), dtype=np.float32)
    return out
