# PICO Qwen3.5

[简体中文](README.zh-CN.md) | English

Qwen3.5-0.8B compiler enablement and a hash-bound multimodal developer
release for PICO / SVP_NNN on SS928 (Hi3403).

> Status: **V0.2.0 public developer release**. The payload is runnable on a
> matched SS928 vendor runtime, but `production_eligible=false`; no
> cross-board throughput or service SLA is claimed.

## Delivery

V0.2.0 exposes four logical roles backed by three unique physical OM blobs:

| Logical role | Physical artifact | Notes |
|---|---|---|
| Vision prefill | `vision_encoder.om` | Qualified fixed 256×256 path |
| Text prefill | `prefill.om` | Hard link of `decode.om`; sequential M=1 |
| Text decode | `decode.om` | 24-layer response-first text core |
| LM head | `lm_head.om` | A16W8 head |

The Release archive also contains the FP16 token embedding table, native
host-K replay, persistent AArch64 executor, Python runtime, qualified
fixtures, manifests and qualification records.

## Qualified V0.2.0 result

| Gate | Result |
|---|---|
| P1 silicon tokens | `[11751, 13]` |
| P3 silicon tokens | `[198, 262]` |
| fixed256 multimodal tokens | `[760, 9084]` |
| position-0 text outputs | 21/21 byte-exact |
| LM-head logits | byte-exact |
| PD export + fresh import | exact on P1/P3/fixed256 |
| V0.2 vs physical V0.1 | **35.350% paired speedup** |
| paired total delta | **-74.148 ms/token**, 95% CI `[-75.516, -72.780]` |
| V0.2 session observation | **135.574 ms/token · 7.376 tok/s** |

The relative result comes from 12 same-board AB/BA pairs, six each for P1
and P3. The absolute number is a session observation, not a cross-board SLA.

## Download and verify

Large model artifacts are GitHub Release assets rather than Git objects:

```bash
gh release download v0.2.0 -R GitBubble/pico-qwen3.5
shasum -a 256 -c pico-qwen3.5-v0.2.0.tar.zst.sha256
zstd -d --stdout pico-qwen3.5-v0.2.0.tar.zst | tar -xf -
cd pico-qwen3.5-v0.2.0
shasum -a 256 -c SHA256SUMS
```

`prefill.om` and `decode.om` are one hard-linked payload entry. Extract with
a tar implementation that preserves hard links when possible.

## Board smoke test

The board must provide `/dev/svp_npu` and matched vendor libraries under
`/opt/lib/svp_npu` and `/opt/lib`. Vendor libraries are not redistributed.

```bash
cd pico-qwen3.5-v0.2.0
python3 runtime/qwen35_four_role_runner.py \
  --bundle runtime_manifest.json \
  --executor bin/pico_persistent_acl_executor.aarch64 \
  --library-path /opt/lib/svp_npu --library-path /opt/lib \
  --prompt-ids-file fixtures/p1_prompt.json \
  --max-new 2 --golden-ids 11751 13 \
  --profile --report p1_report.json
```

The fixed256 path uses `fixtures/fixed256_prompt.json` and
`fixtures/fixed256_vision_rows.f32.bin` with `--vision-rows`.

## Architecture

```text
image patch matrix -> vision_encoder.om -> 64 prepared image rows
prompt token/image rows -> text core (logical prefill, repeated M=1)
final hidden -> lm_head.om -> first generated token
generated token -> text core -> lm_head.om -> next token
```

V0.2 uses a response-first 8-input/21-output ABI. Six attention K/V pairs
cross the response pipe; final hidden and packed recurrent state stay
device-chained. Logical PD separation uses a fail-closed state container of
roughly 32.8 MB.

## Source layout

```text
runtime/                 qualified Python board runtime
executor/                persistent SVP_ACL executor source
native/host_k_replay/    exact native host K-cache replay
qwen35pico/              compiler-enablement helpers
specs/                   model geometry
qualification/v0.2.0/    public, path-redacted evidence
release/v0.2.0/          release metadata and checksums
docs/                    recipe and bilingual release notes
```

Build the host components with the matched SDK/toolchain:

```bash
python3 native/host_k_replay/build.py \
  --cc aarch64-mix210-linux-gcc --output libqwen35_host_k_replay.so
make -C executor SDK_ROOT=/path/to/ss928/sdk/smp/a55_linux/mpp/out
```

A fully redistributable one-command ATC rebuild environment is outside this
release; the vendor SDK/DDK remains an external dependency.

## Boundaries

- Text prefill remains sequential M=1, not wide or chunked prefill.
- Fixed 256×256 is the only bundled, qualified multimodal resolution.
- Runtime input is token IDs plus prepared vision rows; raw-image processing,
  tokenizer UI and a serving API are not bundled.
- Public qualification JSON retains measurements and hashes while replacing
  local paths, private board addresses and ephemeral work directories. Each
  redacted record carries its original SHA256.
- This is a developer release, not a production/SLA declaration.

## License and provenance

Repository sources and the upstream Qwen3.5-0.8B model are Apache-2.0. See
[LICENSE](LICENSE) and [NOTICE](NOTICE). Vendor runtime libraries are not
included and remain subject to the vendor agreement.

Upstream model: [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).
