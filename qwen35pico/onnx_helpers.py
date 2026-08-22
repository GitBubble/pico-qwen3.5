# SPDX-License-Identifier: Apache-2.0
# Vendored from the svp_nnn enablement tree (function-level extraction;
# behavior-identical). Origin noted per block.
"""Shared ONNX graph emit helpers (stock-node spellings)."""
from pathlib import Path
from typing import Sequence

import numpy as np
import onnx
from onnx import helper, numpy_helper

CUSTOM_OPS = ("ExtendRMSNorm",)

# from experiment_minicpm_full_decode_layer._stock_rmsnorm
def _stock_rmsnorm(nodes, inits, tag, source, target, epsilon,
                   hidden=None, axis=1, gamma=None):
    """RMSNorm as stock ONNX nodes, scaled BEFORE the reduction.

    Two separate reasons this form beats the ExtendRMSNorm custom op here.

    Range propagation.  ATC cannot see through a custom op, so every activation
    downstream of one calibrates against a worst-case fallback: a whole-layer
    graph fronted by ExtendRMSNorm emits ~18 CheckLtpParamRange WARNs with
    ranges reaching 1e23, against 0 for this form.

    Accumulator headroom -- the important one.  The reduction runs in the FP16
    vector domain (NNN Vector DSL is EXT_OP_DTYPE_F16), where the accumulator
    saturates at 65504.  Reducing `x*x` and dividing by H afterwards puts
    `sum(x*x)` in that accumulator; MiniCPM5's residual stream carries massive
    activations around 3510, so `sum(x*x)` reaches ~2.5e7 and saturates hard.
    The measured signature is `norm_ratio ~ sqrt(scale)` -- and cosine stays at
    1.000000 while the magnitude is wrong by several times, which is exactly why
    a cosine gate and a single-token argmax both waved this through.

    Folding `1/H` into the operand first makes the accumulator hold
    `sum(x*x/H)` -- the same mean square, ~1536x smaller in flight.  pypto's own
    RMSNorm does it this way (pypto/python/pypto/operator.py:140,
    `sum(x * x * (1.0 / n))`); the ATC capture and the ONNX `ReduceMean` form do
    not.

    ``axis`` selects the reduce axis (1 for the NCHW channel norm every Llama
    layer uses; 3 for a per-head norm over a [1, heads, 1, head_dim] layout).
    ``hidden`` is the reduce length on that axis.  ``gamma``, when given, is a
    weight that cannot be folded into a following linear (e.g. a per-head q/k
    norm whose consumer is RoPE, not a projection) and is applied as one Mul
    after the divide.
    """
    hidden = hidden if hidden is not None else HIDDEN
    # opset 13 takes ReduceSum's axes as an INPUT and ReduceMean's as an
    # ATTRIBUTE.  Getting that backwards parses without complaint and silently
    # drops the output shape, after which every downstream tensor reaches the
    # quantiser shapeless.
    inits.append(numpy_helper.from_array(
        np.asarray([[[[epsilon]]]], np.float32), name=f"{tag}_eps"))
    inits.append(numpy_helper.from_array(
        np.asarray([[[[1.0 / np.sqrt(hidden)]]]], np.float32),
        name=f"{tag}_inv_sqrt_h"))
    inits.append(numpy_helper.from_array(
        np.asarray([axis], np.int64), name=f"{tag}_axes"))
    nodes.append(helper.make_node(
        "Mul", (source, f"{tag}_inv_sqrt_h"), (f"{tag}_scaled",),
        name=f"{tag}_prescale"))
    nodes.append(helper.make_node(
        "Mul", (f"{tag}_scaled", f"{tag}_scaled"), (f"{tag}_sq",),
        name=f"{tag}_square"))
    nodes.append(helper.make_node(
        "ReduceSum", (f"{tag}_sq", f"{tag}_axes"), (f"{tag}_ms",),
        name=f"{tag}_mean", keepdims=1))
    nodes.append(helper.make_node(
        "Add", (f"{tag}_ms", f"{tag}_eps"), (f"{tag}_msE",),
        name=f"{tag}_epsilon"))
    nodes.append(helper.make_node(
        "Sqrt", (f"{tag}_msE",), (f"{tag}_rms",), name=f"{tag}_sqrt"))
    divided = target if gamma is None else f"{tag}_normed"
    nodes.append(helper.make_node(
        "Div", (source, f"{tag}_rms"), (divided,), name=f"{tag}_divide"))
    if gamma is not None:
        inits.append(numpy_helper.from_array(
            np.ascontiguousarray(gamma, np.float32), name=f"{tag}_gamma"))
        nodes.append(helper.make_node(
            "Mul", (divided, f"{tag}_gamma"), (target,),
            name=f"{tag}_apply_gamma"))


# from experiment_minicpm_full_decode_layer._check_stock_nodes
def _check_stock_nodes(model) -> None:
    """Validate every standard node, with custom ops stubbed out as Identity.

    ATC accepts a malformed node and silently drops its output shape; every
    downstream activation then reaches the quantiser shapeless and calibrates
    against a worst-case range.  That is how a ReduceMean written in opset-18
    style (axes as an input rather than an attribute) turned into 18
    CheckLtpParamRange WARNs with ranges out to 1e23 -- the graph compiled and
    ran, it was just numerically worthless.  onnx.checker catches it instantly,
    but it cannot see an unregistered custom op, so check a copy in which those
    are replaced by Identity.
    """
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    for node in probe.graph.node:
        if node.op_type in CUSTOM_OPS:
            node.op_type = "Identity"
            del node.input[1:]
            del node.attribute[:]
    onnx.checker.check_model(probe)


# from experiment_minicpm_full_decode_layer._rope_elementwise
def _rope_elementwise(nodes, inits, tag, source, heads, cos, sin, target,
                      head_dim=None):
    """RoPE as ``x*cos + rotate_half(x)*sin`` -- eight nodes, 512 B of tables.

    More nodes than the MatMul form but strictly cheaper here: cos/sin are one
    head_dim vector each instead of a head_dim x head_dim matrix, so the host
    pushes 1 KiB per layer instead of 64 KiB.

    ``head_dim`` is the rotated width (default the module's HEAD_DIM).  For a
    partial-rotary model the caller slices the rotary span off first and passes
    its width here; the passthrough span never enters this function.
    """
    head_dim = head_dim if head_dim is not None else HEAD_DIM
    half = head_dim // 2
    inits.append(numpy_helper.from_array(
        np.asarray([1, heads, 1, head_dim], np.int64), name=f"{tag}_shape"))
    nodes.append(helper.make_node(
        "Reshape", (source, f"{tag}_shape"), (f"{tag}_h",),
        name=f"{tag}_reshape"))
    for suffix, start, end in (("lo", 0, half), ("hi", half, head_dim)):
        for field, value in (("starts", start), ("ends", end)):
            inits.append(numpy_helper.from_array(
                np.asarray([value], np.int64), name=f"{tag}_{suffix}_{field}"))
        inits.append(numpy_helper.from_array(
            np.asarray([3], np.int64), name=f"{tag}_{suffix}_axes"))
        nodes.append(helper.make_node(
            "Slice", (f"{tag}_h", f"{tag}_{suffix}_starts",
                      f"{tag}_{suffix}_ends", f"{tag}_{suffix}_axes"),
            (f"{tag}_{suffix}",), name=f"{tag}_slice_{suffix}"))
    nodes.append(helper.make_node(
        "Neg", (f"{tag}_hi",), (f"{tag}_neg_hi",), name=f"{tag}_neg"))
    nodes.append(helper.make_node(
        "Concat", (f"{tag}_neg_hi", f"{tag}_lo"), (f"{tag}_rot",),
        name=f"{tag}_concat", axis=3))
    nodes.append(helper.make_node(
        "Mul", (f"{tag}_h", cos), (f"{tag}_cos",), name=f"{tag}_mul_cos"))
    nodes.append(helper.make_node(
        "Mul", (f"{tag}_rot", sin), (f"{tag}_sin",), name=f"{tag}_mul_sin"))
    nodes.append(helper.make_node(
        "Add", (f"{tag}_cos", f"{tag}_sin"), (target,), name=f"{tag}_rope"))



# from experiment_minicpm_optimal_layer._conv
def _conv(nodes, inits, name, source, target, weight):
    inits.append(numpy_helper.from_array(
        np.ascontiguousarray(weight[:, :, None, None]), name=f"{name}_w"))
    nodes.append(helper.make_node(
        "Conv", (source, f"{name}_w"), (target,), name=name, kernel_shape=(1, 1)))


# from experiment_minicpm_optimal_layer_extrms._fold
def _fold(weight: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """W_folded[o, i] = W[o, i] * gamma[i]."""
    return np.ascontiguousarray(weight * gamma.reshape(1, -1))


# from build_minicpm_layer0_dynamic_split._write_images
def _write_images(path: Path, values: Sequence[np.ndarray]) -> None:
    """Write aligned ATC calibration samples without one giant string."""
    with path.open("w", encoding="ascii", newline="\n") as stream:
        for value in values:
            flat = np.asarray(value, dtype=np.float32).reshape(-1)
            first = True
            for start in range(0, flat.size, 65_536):
                encoded = " ".join(
                    format(float(item), ".7g")
                    for item in flat[start:start + 65_536])
                if not first:
                    stream.write(" ")
                stream.write(encoded)
                first = False
            stream.write("\n")
