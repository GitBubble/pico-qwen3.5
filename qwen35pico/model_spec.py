#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Model + build-contract spec for the PICO pipeline.

One JSON file per model under ``scripts/model_specs/`` carries everything the
pipeline needs to know about a model:

* ``ModelGeometry`` -- what the checkpoint *is* (shapes, layer kinds, vocab).
  Derivable from the HF ``config.json``; ``spec_from_hf_config`` does so.
* ``BuildContract`` -- what this pipeline *decided* (mask fill value, context,
  rope spelling, clip tensor list, calibration policy, prompts, board paths).
  These are build decisions, not model math: a compiled ``.om`` is only valid
  together with the contract it was built under.
* ``ModelSpec`` -- geometry + contract + checkpoint paths + weight-key
  templates per layer kind.

Stdlib only: the SS928 board (python 3.10, no pip, no numpy) imports this too.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

REPO = Path(__file__).resolve().parent.parent
SPEC_DIR = Path(__file__).resolve().parent / "model_specs"

LAYER_LLAMA_ATTN = "llama_attn"
LAYER_GATED_ATTN = "gated_attn"
LAYER_GATED_DELTANET = "gated_deltanet"
KNOWN_LAYER_KINDS = (LAYER_LLAMA_ATTN, LAYER_GATED_ATTN, LAYER_GATED_DELTANET)

BOS_PINNED_SINGLE = "pinned-single"
BOS_NONE = "none"


@dataclass(frozen=True)
class DeltaNetGeometry:
    """Gated DeltaNet (linear attention) sub-geometry."""

    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel: int

    @property
    def conv_dim(self) -> int:
        # q + k + v columns share one depthwise short convolution
        return (self.num_k_heads * self.head_k_dim * 2
                + self.num_v_heads * self.head_v_dim)

    @property
    def state_bytes_fp16(self) -> int:
        """Recurrent state S plus conv window, as FP16 graph IO."""
        state = self.num_v_heads * self.head_k_dim * self.head_v_dim
        conv = self.conv_dim * (self.conv_kernel - 1)
        return 2 * (state + conv)


@dataclass(frozen=True)
class ModelGeometry:
    """What the checkpoint is.  Derivable from the HF config.json."""

    architecture: str
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    epsilon: float
    rope_theta: float
    rotary_dim: int
    tied_embeddings: bool
    max_position_embeddings: int
    layer_types: tuple[str, ...]
    deltanet: DeltaNetGeometry | None = None

    def __post_init__(self) -> None:
        if len(self.layer_types) != self.layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries "
                f"for {self.layers} layers")
        unknown = set(self.layer_types) - set(KNOWN_LAYER_KINDS)
        if unknown:
            raise ValueError(f"unknown layer kinds: {sorted(unknown)}")
        if self.heads % self.kv_heads:
            raise ValueError(
                f"heads={self.heads} not divisible by kv_heads={self.kv_heads}")
        if not 0 < self.rotary_dim <= self.head_dim:
            raise ValueError(
                f"rotary_dim={self.rotary_dim} outside (0, {self.head_dim}]")
        if (LAYER_GATED_DELTANET in self.layer_types
                and self.deltanet is None):
            raise ValueError("gated_deltanet layers need a deltanet block")

    @property
    def group(self) -> int:
        return self.heads // self.kv_heads

    @property
    def q_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    def layer_kind(self, layer: int) -> str:
        return self.layer_types[layer]


@dataclass(frozen=True)
class BoardContract:
    """Where a build lands on the board."""

    host: str
    gate_dir: str
    embed_bin: str
    library_path: str


@dataclass(frozen=True)
class BuildContract:
    """What this pipeline decided.  An .om is only valid under its contract."""

    mask_negative: float
    context: int
    rope_spelling: str
    norm_flavour: str
    min_headroom: float
    clipped_tensors: tuple[str, ...]
    embedding_calibration_tokens: tuple[int, ...]
    calibration_valid_slots: tuple[int, ...]
    calibration_positions: tuple[int, ...]
    decode_calibration_positions: tuple[int, ...]
    multipos_prompt_tokens: tuple[int, ...]
    prompts: tuple[str, ...]
    bos_policy: str
    bos_token_id: int | None
    eos_ids: tuple[int, ...]
    layer_cosine: float
    greedy_tokens: int
    board: BoardContract
    #: name -> {"files": [repo-relative...], "skip": int} — the clip-bound
    #: fit/validation corpora (the METHOD from realctx/corpora.py; the token
    #: streams are regenerated per tokenizer, never copied between models)
    corpora: Mapping[str, Mapping[str, Any]] = dataclasses.field(
        default_factory=dict)

    def __post_init__(self) -> None:
        if self.bos_policy not in (BOS_PINNED_SINGLE, BOS_NONE):
            raise ValueError(f"unknown bos_policy {self.bos_policy!r}")
        if self.bos_policy == BOS_PINNED_SINGLE and self.bos_token_id is None:
            raise ValueError("pinned-single bos_policy needs bos_token_id")
        bad = [t for t in self.embedding_calibration_tokens if t < 0]
        if bad:
            raise ValueError(f"negative calibration token ids: {bad}")


@dataclass(frozen=True)
class ModelSpec:
    """Geometry + contract + checkpoint paths + weight-key templates."""

    name: str
    geometry: ModelGeometry
    contract: BuildContract
    model_root: str
    shard: str
    tokenizer_root: str
    weight_keys: Mapping[str, Mapping[str, str]]
    #: file-name prefix for build stems (kept distinct from ``name`` so the
    #: minicpm5 byte-identity gate can reproduce the historical "minicpm5_*"
    #: stems exactly)
    stem_prefix: str = ""
    #: repo-relative roots of measured reference data this model's calibration
    #: consumes (decode_reference_root, calibration_sample_root, ...)
    artifacts: Mapping[str, str] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        for kind in set(self.geometry.layer_types):
            if kind not in self.weight_keys:
                raise ValueError(f"no weight-key map for layer kind {kind!r}")
        top = self.weight_keys.get("top", {})
        for role in ("embed", "final_norm"):
            if role not in top:
                raise ValueError(f"weight_keys.top missing {role!r}")
        if not self.geometry.tied_embeddings and "lm_head" not in top:
            raise ValueError("untied model needs weight_keys.top.lm_head")

    # ------------------------------------------------------------ paths
    @property
    def stem(self) -> str:
        return self.stem_prefix or self.name

    def artifact_path(self, key: str) -> Path:
        try:
            return REPO / self.artifacts[key]
        except KeyError:
            raise KeyError(
                f"spec {self.name} declares no artifact {key!r}") from None

    @property
    def model_root_path(self) -> Path:
        return REPO / self.model_root

    @property
    def shard_path(self) -> Path:
        return self.model_root_path / self.shard

    @property
    def tokenizer_root_path(self) -> Path:
        return REPO / self.tokenizer_root

    # ------------------------------------------------------------ weights
    def weight_key(self, layer: int, role: str) -> str:
        kind = self.geometry.layer_kind(layer)
        template = self.weight_keys[kind].get(role)
        if template is None:
            raise KeyError(f"layer {layer} ({kind}) has no role {role!r}")
        return template.format(layer=layer)

    def layer_roles(self, layer: int) -> tuple[str, ...]:
        return tuple(self.weight_keys[self.geometry.layer_kind(layer)])

    def top_key(self, role: str) -> str:
        table = self.weight_keys["top"]
        if role == "lm_head" and self.geometry.tied_embeddings:
            return table["embed"]
        return table[role]

    @property
    def embedding_calibration_tokens_checked(self) -> tuple[int, ...]:
        tokens = self.contract.embedding_calibration_tokens
        over = [t for t in tokens if t >= self.geometry.vocab]
        if over:
            raise ValueError(
                f"calibration tokens {over} outside vocab "
                f"{self.geometry.vocab}")
        return tokens


# ------------------------------------------------------------------ loaders
def _tupled(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tupled(v) for v in value)
    return value


def load_spec(path: str | Path) -> ModelSpec:
    """Load a ModelSpec from a JSON file (or a spec name under model_specs/)."""
    p = Path(path)
    if not p.suffix:
        p = SPEC_DIR / f"{p.name}.json"
    raw = json.loads(Path(p).read_text())
    geo = dict(raw["geometry"])
    geo["layer_types"] = _tupled(geo["layer_types"])
    if geo.get("deltanet"):
        geo["deltanet"] = DeltaNetGeometry(**geo["deltanet"])
    else:
        geo["deltanet"] = None
    contract = dict(raw["contract"])
    for field in ("clipped_tensors", "embedding_calibration_tokens",
                  "calibration_valid_slots", "calibration_positions",
                  "decode_calibration_positions", "multipos_prompt_tokens",
                  "prompts", "eos_ids"):
        contract[field] = _tupled(contract[field])
    contract["board"] = BoardContract(**contract["board"])
    return ModelSpec(
        name=raw["name"],
        geometry=ModelGeometry(**geo),
        contract=BuildContract(**contract),
        model_root=raw["model_root"],
        shard=raw["shard"],
        tokenizer_root=raw["tokenizer_root"],
        weight_keys=raw["weight_keys"],
        stem_prefix=raw.get("stem_prefix", ""),
        artifacts=raw.get("artifacts", {}),
    )


def _expand_layer_types(config: Mapping[str, Any], layers: int) -> tuple[str, ...]:
    """Map HF layer_types (or absence thereof) onto our layer kinds."""
    raw = config.get("layer_types")
    if raw is None:
        return (LAYER_LLAMA_ATTN,) * layers
    mapping = {"full_attention": LAYER_GATED_ATTN,
               "linear_attention": LAYER_GATED_DELTANET}
    return tuple(mapping[k] for k in raw)


def spec_from_hf_config(config: Mapping[str, Any]) -> ModelGeometry:
    """Derive ModelGeometry from a parsed HF config.json.

    Generalizes ``export_minicpm5_decode_fixture.contract_from_hf_config``:
    no pinned-model refusal, and multimodal shells (``text_config``) are
    unwrapped.  Returns geometry only -- the BuildContract is a set of human
    decisions and never comes from the checkpoint.
    """
    arch = (config.get("architectures") or ["?"])[0]
    text = config.get("text_config") or config
    layers = int(text["num_hidden_layers"])
    head_dim = int(text.get("head_dim")
                   or text["hidden_size"] // text["num_attention_heads"])
    rope_params = text.get("rope_parameters") or {}
    rope_theta = float(rope_params.get("rope_theta")
                       or text.get("rope_theta", 10000.0))
    partial = float(rope_params.get("partial_rotary_factor", 1.0))
    rotary_dim = int(round(head_dim * partial))
    layer_types = _expand_layer_types(text, layers)
    deltanet = None
    if LAYER_GATED_DELTANET in layer_types:
        deltanet = DeltaNetGeometry(
            num_k_heads=int(text["linear_num_key_heads"]),
            num_v_heads=int(text["linear_num_value_heads"]),
            head_k_dim=int(text["linear_key_head_dim"]),
            head_v_dim=int(text["linear_value_head_dim"]),
            conv_kernel=int(text["linear_conv_kernel_dim"]),
        )
    return ModelGeometry(
        architecture=arch,
        hidden=int(text["hidden_size"]),
        layers=layers,
        heads=int(text["num_attention_heads"]),
        kv_heads=int(text["num_key_value_heads"]),
        head_dim=head_dim,
        intermediate=int(text["intermediate_size"]),
        vocab=int(text["vocab_size"]),
        epsilon=float(text["rms_norm_eps"]),
        rope_theta=rope_theta,
        rotary_dim=rotary_dim,
        tied_embeddings=bool(text.get("tie_word_embeddings", False)),
        max_position_embeddings=int(text["max_position_embeddings"]),
        layer_types=layer_types,
        deltanet=deltanet,
    )


def dump_spec(spec: ModelSpec) -> str:
    """Serialize a spec back to canonical JSON (for spec generation)."""
    def _plain(obj: Any) -> Any:
        if dataclasses.is_dataclass(obj):
            return {k: _plain(v) for k, v in dataclasses.asdict(obj).items()}
        if isinstance(obj, tuple):
            return [_plain(v) for v in obj]
        if isinstance(obj, Mapping):
            return {k: _plain(v) for k, v in obj.items()}
        return obj

    return json.dumps({
        "name": spec.name,
        "geometry": _plain(spec.geometry),
        "contract": _plain(spec.contract),
        "model_root": spec.model_root,
        "shard": spec.shard,
        "tokenizer_root": spec.tokenizer_root,
        "weight_keys": _plain(spec.weight_keys),
    }, indent=2) + "\n"
