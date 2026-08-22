# The recipe: measured findings behind the Qwen3.5 → PICO graphs

English | [简体中文](RECIPE.zh-CN.md)

Everything here was established by direct measurement (board latency probes,
per-op profiling, funcsim gates, whole-chain self-fed replay).  Dates are
2026-08; hardware SS928 (Hi3403), toolchain = vendor ATC, A16W8 IFMR.

## 1. The AICPU cliff — why a DeltaNet layer cost 62 ms

The fused DeltaNet om executed at 62 ms while an attention om of comparable
weight size ran at 4 ms.  Two compile-log lines explain all of it:

```
[WARN] Op[softplus]    is CPU node, overall network computing performance ...
[WARN] Op[rank1_outer] is CPU node, overall network computing performance ...
```

`rank1_outer = Mul(k_col[1,16,128,1], delta[1,16,1,128])` — the delta-rule
outer product — needs a **double broadcast** (axis 2 from k, axis 3 from
delta).  The NPU eltwise engine refuses it, ATC silently falls back to
AICPU, and that one 1 MB CPU op is ~50 ms.  The NPU op profiler is blind to
AICPU ops: our per-op sum covered only 10% of wall-clock, which was the
tell.  (`softplus` is also AICPU, ~2 ms.)

**Fixes measured:**

| spelling | engine | execute | S_new/step | board greedy |
|---|---|---|---|---|
| broadcast Mul (naive) | AICPU | 62 ms | 0.99998 | 6-8/8 (slow) |
| MatMul(k_col, delta) | cube S8 | 6.7 ms | 0.9993 | diverges @3 (state drift) |
| doubling-Concat + axis-3 Mul | vector S16 | **6.95 ms** | **0.99998** | 6-8/8 |

The shipping spelling: expand `delta` to `[1,16,dk,dv]` with log2(dk)=7
doubling `Concat`s along axis 2 (pure copies), then
`Mul(k_col, delta_full)` — an **axis-3** broadcast, the same pattern the
`k·S` matvec (`kv_prod`) already runs.  Axis-3 broadcasts are accepted;
axis-2 broadcasts are rejected by the mapper as "interactive broadcast".
Native `Softplus` becomes `Log(1+Exp)`.

## 2. `--high_precision_layer` is not monotone

Measured on the same layer (L9), identical graphs, only the hp set varies:

| hp set | next_hidden | S_new |
|---|---|---|
| every node | 0.9976 | 0.999983 |
| everything except projections | 0.9976 | 0.999983 |
| **only delta/l2norm/gated/gates** | **0.9995** | 0.9998 |
| + conv1d | 0.99995 | 0.99999 |

More hp can be *worse*: every hp↔quantized boundary is a requant seam, and
seams cost accuracy.  A small uniform core set beats blanket hp.  Speed is
unaffected either way (hp does not change engine placement here — the
62→7 ms win was the AICPU eviction, not hp).

Caveat from deployed evidence: the `+conv1d` row gates an order better per
step, yet board greedy *regressed* on one prompt when rolled out, with the
other prompts' failing tokens unmoved.  Single-step teacher-forced cosine
is NOT the greedy objective (see §4).  The shipping default is the small
core set; treat per-layer hp tuning as noise-chasing unless whole-chain
evidence says otherwise.

## 3. Board mechanics that matter

* **Per-execute overhead is ~5 ms** (write + wait + read through the
  persistent executor), so om-count reduction (fusion) is a minor lever.
  The resident device-to-device chain (S_new → S, hidden → hidden) is
  effectively free; a 1 MB state never crosses the pipe.
* **Head is bandwidth-bound**: 254 MB int8 weights at ~9.75 GB/s ≈ 26 ms of
  its 28 ms execute.  hp on the head changes nothing (numerics byte-close,
  same size) — its noise floor is elsewhere.
* Output slot order of a compiled om is a property of the om file.  Never
  assume it; re-identify by value on funcsim after every rebuild.

## 4. Drift tolerance — the surprising robustness result

Whole-chain **self-fed** replay (states fed from the model's own previous
outputs, exactly the board dataflow) against the FP64 reference shows:

* Many layers' recurrent states sit at cosine **0.3–0.9** from reference —
  long-memory layers (decay ≈ 1) integrate quantization noise forever and
  their S never resembles the FP64 state.
* Greedy argmax **still matches the oracle** at every generation position
  (8/8 on funcsim): the per-head RMSNorm + z-gate structurally bound the
  damage a drifted state can do to the output.
* Consequence: improving per-step state cosine (0.9998 → 0.99999) does not
  move greedy outcomes.  The residual token flips live in a ~0.3–0.9 logit
  chaos band and respond to error *pattern*, not error *magnitude*.
* The hidden stream shows a recovery profile: a mid-stack attention layer
  can sit at nh cosine ~0.6 while the stack recovers to ~0.93 by the last
  layer and still argmaxes correctly.

Practical rule: gate layers at ≥0.999 single-step, then judge builds ONLY
by end-to-end greedy (funcsim replay first, board second).

## 5. funcsim vs board

funcsim (libinstsim) and the board are not bit-identical executors.  With
identical om bytes and identical input bytes we have observed
funcsim-correct / board-flipped argmax at specific positions.  Always
verify on the board; when funcsim and board disagree under identical input
bytes, diff layer by layer (the drift-replay staging makes this cheap —
every layer's input/output bins are on disk).

## 6. Quantization contract notes

* Fused-DeltaNet state IO rides FP32 graph IO end to end so the board's
  device self-chain (S ← own S_new) is a clean copy.
* Layer-0's raw-embedding input needs a scale-invariant ×32 prescale ahead
  of RMSNorm (requant-multiplier cap otherwise inflates everything ~42×).
* The gated RMSNorm on the microscopic core output needs a ×1024 prescale
  with eps scaled by gain² (exactly reference-equivalent).
* Qwen3_5RMSNorm gammas are Gemma-style (1+w) — folded into the adjacent
  projections; the RMSNormGated gamma is plain and must NOT be shifted.
