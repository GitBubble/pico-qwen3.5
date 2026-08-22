# Qwen3.5-0.8B PICO V0.2.1

V0.2.1 is a hash-bound scoped developer release for SS928 / Hi3403. It adds a
position-0 text requant candidate and a fixed-256 per-token modality switch:
image rows use a dedicated prefill handle (host divide-by-8 plus 18 read-side
affine bytes), while text rows and decode use the decode handle.

## Release decision

`public_developer_release_eligible=true`; `production_eligible=false`.

The compiler/container gates pass: both packed handles are 21/21 byte-exact to
their sequential owner rosters, the handles differ by exactly 18 intended
parameter bytes, monolithic/PD semantic steps are exact, context overflow
fails closed, and board cleanup is clean. The expanded accuracy gate remains
HOLD:

- text: first-token 17/26, aligned-token 84/208, exact sequence 5/26;
- prepared fixed256 vision rows: first-token 1/8, aligned-token 15/64,
  exact sequence 0/8;
- context execution: 4/5 synthetic boundary outputs match FP32; context 1025
  rejects before execution as required.

These results prevent a production claim even inside the narrow scope. They
are included verbatim in `qualification/v021_production.json`.

The prepared-row runtime also seeds the complete host K/V mirror whenever
execution crosses the decode/image physical-handle boundary. This fixes the
previous handle-private cache gap and restores vision_00's first token to its
FP32 reference (1919); the broader vision corpus still remains below gate.

## Frozen scope under evaluation

- one request at a time;
- fixed commercial SS928 runtime (hash roster in the qualification record);
- total scheduled positions at most 1024;
- token-ID input or prepared `[64,1024]` FP32 vision rows;
- fixed256 multimodal geometry.

Raw-image preprocessing, tokenizer/service APIs, concurrent serving,
wide/chunked prefill, the bundled vision encoder's production fidelity, and a
cross-board performance SLA are outside the claim. `vision_encoder.om` is
retained as a developer artifact, not promoted to production.

## Smoke run

After extracting the release on the matching board:

```bash
python3 runtime/qwen35_four_role_runner.py \
  --bundle runtime_manifest.json \
  --executor bin/pico_persistent_acl_executor.aarch64 \
  --library-path /opt/lib/svp_npu --library-path /opt/lib \
  --prompt-ids-file fixtures/p1_prompt.json \
  --max-new 2 --golden-ids 11751 13 \
  --profile --report p1_report.json
```

This is a developer release with transparent HOLD evidence, not a production
or SLA declaration.
