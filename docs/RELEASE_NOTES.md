# V0.2.0 release notes

V0.2.0 replaces the V0.1 physical text core with the exact-base class-C,
quad-rs0 stack plus twelve dense-W1 attention edges. The response-first ABI
returns only six attention K/V publication pairs per position; final hidden
and packed recurrent states remain device-chained.

Correctness covers 21/21 byte-exact position-0 outputs, byte-exact LM-head
logits, P1/P3/fixed256 silicon tokens, and monolithic versus logical PD
export/fresh-import. Performance uses the physical V0.1 release OM as the
control, with six AB/BA pairs for both P1 and P3.

Mean paired speedup is **35.350%**. The 95% confidence interval for the
V0.2-V0.1 total latency delta is **[-75.516, -72.780] ms/token**. The
observed V0.2 median was 135.574 ms/token (7.376 tok/s), which is a session
observation rather than a cross-board SLA.

This is approved as a public developer release. Production/SLA eligibility
remains false.
