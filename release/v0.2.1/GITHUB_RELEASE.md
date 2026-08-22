# PICO Qwen3.5 V0.2.1

V0.2.1 is a scoped public developer release for Qwen3.5-0.8B on SS928 / Hi3403.

- Adds distinct fixed256 image-row and text/decode handles.
- Fixes K/V history at decode/image physical-handle transitions.
- Passes 21/21 packed-owner byte gates, both logical PD seams, context-1025 fail-closed, and 20/20 reload stability cycles.
- Expanded accuracy remains below the preregistered gate: text first-token 17/26; prepared fixed256 vision first-token 1/8. Therefore `production_eligible=false`.
- Scope: single request, fixed hash-bound SS928 stack, context ≤1024, fixed256, token IDs or prepared `[64,1024]` FP32 vision rows.

Download both assets, verify the archive SHA-256, then verify the inner `SHA256SUMS`. Vendor runtime libraries are not redistributed.

---

# PICO Qwen3.5 V0.2.1 中文说明

V0.2.1 是 Qwen3.5-0.8B 面向 SS928 / Hi3403 的限定范围公开开发者版本。

- 图像行 prefill 与文本/decode 改为两个独立 handle。
- 修复 decode/image 物理 handle 切换时 K/V 历史缺失。
- 21/21 packed-owner 字节门、两个逻辑 PD seam、context-1025 fail-closed、20/20 重载稳定性全部通过。
- 扩展准确率仍未达到预注册门：文本首 token 17/26；prepared fixed256 视觉首 token 1/8。因此 `production_eligible=false`。
- 范围：单请求、固定且按哈希绑定的 SS928 软件栈、context≤1024、fixed256、token IDs 或 prepared `[64,1024]` FP32 vision rows。

请同时下载两个资产，先校验压缩包 SHA-256，再校验包内 `SHA256SUMS`。厂商运行库不随包分发。
