# PICO Qwen3.5

[简体中文](README.zh-CN.md) | English

Qwen3.5-0.8B compiler enablement and a hash-bound multimodal developer
release for PICO / SVP_NNN on SS928 (Hi3403).

> Status: **V0.2.1 scoped public developer release**. The payload is runnable on a
> matched SS928 vendor runtime, but `production_eligible=false`; no
> cross-board throughput or service SLA is claimed.

## Delivery

V0.2.1 exposes four logical roles backed by four unique physical OM blobs:

| Logical role | Physical artifact | Notes |
|---|---|---|
| Vision encoder | `vision_encoder.om` | Developer artifact; production fidelity is outside scope |
| Image-row prefill | `prefill.om` | Fixed256 image requant handle; sequential M=1 |
| Text prefill/decode | `decode.om` | Position-0 text requant handle; sequential M=1 |
| LM head | `lm_head.om` | A16W8 head |

The Release archive also contains the FP16 token embedding table, native
host-K replay, persistent AArch64 executor, Python runtime, qualified
fixtures, manifests and qualification records.

## Qualified V0.2.1 result

| Gate | Result |
|---|---|
| Packed text/image handles | 21/21 outputs byte-exact to sequential owners |
| Handle delta | exactly 18 intended read-side parameter bytes |
| Expanded text corpus | first 17/26; aligned 84/208; exact 5/26 — **HOLD** |
| Prepared fixed256 vision corpus | first 1/8; aligned 15/64; exact 0/8 — **HOLD** |
| Context boundaries | 4/5 exact; context 1025 rejects fail-closed |
| PD export + fresh import | semantic steps and tokens exact on text and vision seams |
| Reload stability | 20/20 generated sequences exact; 0 runner failures |
| V0.2 text-only paired result | inherited **35.350%** speedup vs physical V0.1 |

The V0.2 text-only relative result came from 12 same-board AB/BA pairs. V0.2.1
adds no new paired multimodal performance claim; absolute timing remains a
session observation, not a cross-board SLA.

## Download and verify

Large model artifacts are GitHub Release assets rather than Git objects:

```bash
gh release download v0.2.1 -R GitBubble/pico-qwen3.5
shasum -a 256 -c pico-qwen3.5-v0.2.1.tar.zst.sha256
zstd -d --stdout pico-qwen3.5-v0.2.1.tar.zst | tar -xf -
cd pico-qwen3.5-v0.2.1
shasum -a 256 -c SHA256SUMS
```

`prefill.om` and `decode.om` are intentionally distinct. The runtime loads the
image handle only when prepared vision rows are supplied.

## Board smoke test

The board must provide `/dev/svp_npu` and matched vendor libraries under
`/opt/lib/svp_npu` and `/opt/lib`. Vendor libraries are not redistributed.

```bash
cd pico-qwen3.5-v0.2.1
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

V0.2.1 uses a response-first 8-input/21-output ABI. Six attention K/V pairs
cross the response pipe; final hidden and packed recurrent state stay
device-chained. Logical PD separation uses a fail-closed state container of
roughly 32.8 MB. The runtime seeds the complete host K/V mirror at physical
decode/image handle transitions, closing the handle-private cache gap.

## Source layout

```text
runtime/                 qualified Python board runtime
executor/                persistent SVP_ACL executor source
native/host_k_replay/    exact native host K-cache replay
qwen35pico/              compiler-enablement helpers
specs/                   model geometry
qualification/v0.2.1/    public, path-redacted evidence
release/v0.2.1/          release metadata and checksums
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

- One request at a time on the fixed, hash-bound SS928 software stack.
- Total scheduled positions must be at most 1024.
- Text and image-row prefill remain sequential M=1, not wide or chunked prefill.
- Fixed 256×256 is the only evaluated multimodal geometry.
- Runtime input is token IDs plus prepared vision rows; raw-image processing,
  tokenizer UI and a serving API are not bundled.
- The bundled vision encoder is a developer artifact, not a production-fidelity claim.
- Public qualification JSON retains measurements and hashes while replacing
  local paths, private board addresses and ephemeral work directories. Each
  redacted record carries its original SHA256.
- This is a developer release, not a production/SLA declaration.

## License and provenance

Repository sources and the upstream Qwen3.5-0.8B model are Apache-2.0. See
[LICENSE](LICENSE) and [NOTICE](NOTICE). Vendor runtime libraries are not
included and remain subject to the vendor agreement.

Upstream model: [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).
