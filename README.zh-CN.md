# PICO Qwen3.5

简体中文 | [English](README.md)

本仓库提供 Qwen3.5-0.8B 在 PICO / SVP_NNN、SS928（Hi3403）上的编译使能源码，
以及一个按哈希绑定的多模态开发者版本。

> 当前状态：**V0.2.1 限定范围公开开发者版本**。payload 可在匹配的 SS928 厂商运行时上
> 执行，但 `production_eligible=false`，不声明跨板吞吐保证或服务 SLA。

## 交付形态

V0.2.1 对外提供四个逻辑角色，对应四个唯一的物理 OM：

| 逻辑角色 | 物理文件 | 说明 |
|---|---|---|
| 视觉编码器 | `vision_encoder.om` | 开发者工件；生产精度不在范围内 |
| 图像行 prefill | `prefill.om` | fixed256 图像 requant handle；顺序 M=1 |
| 文本 prefill/decode | `decode.om` | position-0 文本 requant handle；顺序 M=1 |
| LM head | `lm_head.om` | A16W8 head |

完整压缩包还包含 FP16 token embedding、原生 host-K replay、AArch64 常驻执行器、
Python 运行时、已验证 fixture、manifest 和资格记录。

## V0.2.1 验收结果

| 门 | 结果 |
|---|---|
| packed 文本/图像 handle | 分别对顺序 owner 21/21 输出逐字节精确 |
| 两个 handle 差异 | 仅 18 个预期的读侧参数字节 |
| 扩展文本语料 | 首 token 17/26、对齐 84/208、整段 5/26 — **HOLD** |
| prepared fixed256 视觉语料 | 首 token 1/8、对齐 15/64、整段 0/8 — **HOLD** |
| context 边界 | 4/5 精确；context 1025 fail-closed 拒绝 |
| PD 导出后新进程导入 | 文本与视觉 seam 的语义步骤和 token 全部精确 |
| 重载稳定性 | 20/20 生成序列相同；runner failure 为 0 |
| V0.2 纯文本配对结果 | 继承相对物理 V0.1 的 **35.350%** 加速 |

V0.2 纯文本相对性能来自同一块板上的 12 组 AB/BA 配对。V0.2.1 没有新增多模态
配对性能声明；绝对值仍只代表单次 session，不是跨板 SLA。

## 下载与校验

大模型文件通过 GitHub Release 发布，不进入 Git 历史：

```bash
gh release download v0.2.1 -R GitBubble/pico-qwen3.5
shasum -a 256 -c pico-qwen3.5-v0.2.1.tar.zst.sha256
zstd -d --stdout pico-qwen3.5-v0.2.1.tar.zst | tar -xf -
cd pico-qwen3.5-v0.2.1
shasum -a 256 -c SHA256SUMS
```

`prefill.om` 与 `decode.om` 是有意分开的两个文件；只有提供 prepared vision rows
时 runtime 才会加载图像 handle。

## 板端冒烟测试

板端需要 `/dev/svp_npu`，以及 `/opt/lib/svp_npu`、`/opt/lib` 下匹配的厂商库；
这些厂商库不随本仓库分发。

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

fixed256 路径使用 `fixtures/fixed256_prompt.json` 和
`fixtures/fixed256_vision_rows.f32.bin`，并传入 `--vision-rows`。

## 调用架构

```text
图像 patch 矩阵 -> vision_encoder.om -> 64 行预处理图像特征
prompt token/图像行 -> 文本核心（逻辑 prefill，按位置重复 M=1）
final hidden -> lm_head.om -> 首个生成 token
生成 token -> 文本核心 -> lm_head.om -> 下一个 token
```

V0.2.1 使用 response-first 的 8 输入/21 输出 ABI。每个位置只有 6 对 attention K/V
经过响应管道，final hidden 与压缩 recurrent state 留在设备链中。逻辑 PD 分离
使用约 32.8 MB 的 fail-closed 状态容器。runtime 在 decode/image 物理 handle
切换时播种完整主机 K/V 镜像，补齐 handle 私有 cache 的历史缺口。

## 仓库目录

```text
runtime/                 已验证的 Python 板端运行时
executor/                常驻 SVP_ACL 执行器源码
native/host_k_replay/    精确的原生 K-cache replay
qwen35pico/              编译使能辅助代码
specs/                   模型几何规格
qualification/v0.2.1/    公开版、已脱敏的资格证据
release/v0.2.1/          发布元数据与校验和
docs/                    调优经验与中英文发布说明
```

本版本不包含可完全再分发的一键 ATC 重建环境；厂商 SDK/DDK 是外部依赖。

## 明确边界

- 单请求，固定且按哈希绑定的 SS928 软件栈。
- 总调度位置不超过 1024。
- 文本和图像行 prefill 均为顺序 M=1，不是宽 prefill 或 chunked prefill。
- 多模态只评估固定 256×256 几何。
- 运行时输入是 token ID 与预处理后的 vision rows；不包含原始图像处理器、tokenizer
  UI 和服务 API。
- 随包 vision encoder 仅为开发者工件，不构成生产精度声明。
- 公开资格 JSON 保留测量值与哈希，但替换本机目录、内网板地址和临时板端目录；
  每个被脱敏的记录都携带原始 SHA256。
- 这是开发者版本，不是 production/SLA 声明。

## 许可证与来源

仓库源码和上游 Qwen3.5-0.8B 模型均使用 Apache-2.0，见 [LICENSE](LICENSE) 与
[NOTICE](NOTICE)。厂商运行时库不在交付中，仍受厂商协议约束。

上游模型：[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)。
