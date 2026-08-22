# V0.2.1 release notes

V0.2.1 changes the two text-core model binaries. `decode.om` carries the
position-0 text requant candidate. `prefill.om` is a distinct fixed-256 image
row handle and differs from decode by exactly 18 read-side parameter bytes.
LM head, token embedding, host-K replay and vision encoder remain unchanged.

Added:

- a 40-case FP32 reference corpus: 26 text, 8 prepared-row multimodal,
  5 context boundaries and one context-overflow negative case;
- a commercial-board run covering all cases, text and vision PD seams, and
  20 independent load/run/unload stability cycles;
- exact scope validation before the runtime accepts a production manifest;
- conditional residency: pure text loads decode+head, prepared fixed256 loads
  prefill+decode+head;
- full K/V mirror seeding at decode/image physical-handle transitions; this
  closes the multimodal cache-history gap and makes both PD seams exact;
- synchronized English and Simplified Chinese release documentation.

The production gate is HOLD because expanded text and multimodal accuracy did
not meet preregistered thresholds. V0.2.1 remains a public developer release.
