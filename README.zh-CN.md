# PICO Qwen3.5

简体中文 | [English](README.md)

本仓库提供 Qwen3.5-0.8B 在 PICO / SVP_NNN、SS928（Hi3403）上的编译使能源码，
以及一个按哈希绑定的多模态开发者版本。

> 当前状态：**V0.2.0 公开开发者版本**。payload 可在匹配的 SS928 厂商运行时上
> 执行，但 `production_eligible=false`，不声明跨板吞吐保证或服务 SLA。

## 交付形态

V0.2.0 对外提供四个逻辑角色，底层只有三个唯一的物理 OM：

| 逻辑角色 | 物理文件 | 说明 |
|---|---|---|
| 视觉 prefill | `vision_encoder.om` | 已验证的固定 256×256 路径 |
| 文本 prefill | `prefill.om` | 与 `decode.om` 相同的硬链接；顺序 M=1 |
| 文本 decode | `decode.om` | 24 层 response-first 文本核心 |
| LM head | `lm_head.om` | A16W8 head |

完整压缩包还包含 FP16 token embedding、原生 host-K replay、AArch64 常驻执行器、
Python 运行时、已验证 fixture、manifest 和资格记录。

## V0.2.0 验收结果

| 门 | 结果 |
|---|---|
| P1 板端 token | `[11751, 13]` |
| P3 板端 token | `[198, 262]` |
| fixed256 多模态 token | `[760, 9084]` |
| position-0 文本输出 | 21/21 逐字节精确 |
| LM-head logits | 逐字节精确 |
| PD 导出后新进程导入 | P1/P3/fixed256 全部精确 |
| V0.2 相对物理 V0.1 | **配对加速 35.350%** |
| 配对总延迟差 | **-74.148 ms/token**，95% CI `[-75.516, -72.780]` |
| 本次 V0.2 session 观测 | **135.574 ms/token · 7.376 tok/s** |

相对性能来自同一块板上的 12 组 AB/BA 配对，P1、P3 各 6 组。绝对值只代表该次
session，不是跨板 SLA。

## 下载与校验

大模型文件通过 GitHub Release 发布，不进入 Git 历史：

```bash
gh release download v0.2.0 -R GitBubble/pico-qwen3.5
shasum -a 256 -c pico-qwen3.5-v0.2.0.tar.zst.sha256
zstd -d --stdout pico-qwen3.5-v0.2.0.tar.zst | tar -xf -
cd pico-qwen3.5-v0.2.0
shasum -a 256 -c SHA256SUMS
```

`prefill.om` 与 `decode.om` 在归档中是同一个硬链接实体；建议使用能保留硬链接的
tar 实现解包。

## 板端冒烟测试

板端需要 `/dev/svp_npu`，以及 `/opt/lib/svp_npu`、`/opt/lib` 下匹配的厂商库；
这些厂商库不随本仓库分发。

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

fixed256 路径使用 `fixtures/fixed256_prompt.json` 和
`fixtures/fixed256_vision_rows.f32.bin`，并传入 `--vision-rows`。

## 调用架构

```text
图像 patch 矩阵 -> vision_encoder.om -> 64 行预处理图像特征
prompt token/图像行 -> 文本核心（逻辑 prefill，按位置重复 M=1）
final hidden -> lm_head.om -> 首个生成 token
生成 token -> 文本核心 -> lm_head.om -> 下一个 token
```

V0.2 使用 response-first 的 8 输入/21 输出 ABI。每个位置只有 6 对 attention K/V
经过响应管道，final hidden 与压缩 recurrent state 留在设备链中。逻辑 PD 分离
使用约 32.8 MB 的 fail-closed 状态容器。

## 仓库目录

```text
runtime/                 已验证的 Python 板端运行时
executor/                常驻 SVP_ACL 执行器源码
native/host_k_replay/    精确的原生 K-cache replay
qwen35pico/              编译使能辅助代码
specs/                   模型几何规格
qualification/v0.2.0/    公开版、已脱敏的资格证据
release/v0.2.0/          发布元数据与校验和
docs/                    调优经验与中英文发布说明
```

本版本不包含可完全再分发的一键 ATC 重建环境；厂商 SDK/DDK 是外部依赖。

## 明确边界

- 文本 prefill 仍是顺序 M=1，不是宽 prefill 或 chunked prefill。
- 随包多模态只验证固定 256×256。
- 运行时输入是 token ID 与预处理后的 vision rows；不包含原始图像处理器、tokenizer
  UI 和服务 API。
- 公开资格 JSON 保留测量值与哈希，但替换本机目录、内网板地址和临时板端目录；
  每个被脱敏的记录都携带原始 SHA256。
- 这是开发者版本，不是 production/SLA 声明。

## 许可证与来源

仓库源码和上游 Qwen3.5-0.8B 模型均使用 Apache-2.0，见 [LICENSE](LICENSE) 与
[NOTICE](NOTICE)。厂商运行时库不在交付中，仍受厂商协议约束。

上游模型：[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)。
