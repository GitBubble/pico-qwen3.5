# Qwen3.5-0.8B PICO V0.2.1

V0.2.1 是面向 SS928 / Hi3403 的哈希绑定开发者版本。本版新增 position-0
文本 requant 候选与 fixed256 逐 token 模态切换：图像行走专用 prefill handle
（主机除以 8，再配合 18 个读侧 affine 参数字节），文本行与 decode 走
decode handle。

## 发布结论

`public_developer_release_eligible=true`，`production_eligible=false`。

编译器/容器门全部通过：两个 packed handle 分别与各自 24-owner 顺序参考
21/21 逐字节一致；两者仅相差预期的 18 个参数字节；单体与 PD seam 语义
步骤一致；context 越界 fail-closed；板端清理无泄漏。但扩展准确率门仍为
HOLD：

- 文本：首 token 17/26、对齐 token 84/208、整段完全一致 5/26；
- prepared fixed256 vision rows：首 token 1/8、对齐 token 15/64、
  整段完全一致 0/8；
- context：5 个合成边界中 4 个与 FP32 输出一致；context 1025 按要求在执行前拒绝。

因此，即使把范围收窄，也不能声明 production eligible。原始记录完整放在
`qualification/v021_production.json`。

prepared-row runtime 还会在 decode/image 物理 handle 切换时播种完整的主机
K/V 镜像，修复原先 handle 私有 cache 的历史缺口；vision_00 的首 token 因此
恢复到 FP32 金标 1919，但更广的视觉语料仍未过门。

## 本次冻结的评估范围

- 单请求；
- 固定商业 SS928 runtime（哈希见资格记录）；
- 总调度位置不超过 1024；
- 输入为 token IDs 或 prepared `[64,1024]` FP32 vision rows；
- 多模态固定为 256×256。

原图预处理、tokenizer/服务 API、并发服务、宽/分块 prefill、内置视觉编码器的
生产精度，以及跨板性能 SLA 均不在承诺内。`vision_encoder.om` 只作为开发者
工件保留，不升级为生产能力。

## 冒烟运行

在匹配软件栈的板上解包后执行：

```bash
python3 runtime/qwen35_four_role_runner.py \
  --bundle runtime_manifest.json \
  --executor bin/pico_persistent_acl_executor.aarch64 \
  --library-path /opt/lib/svp_npu --library-path /opt/lib \
  --prompt-ids-file fixtures/p1_prompt.json \
  --max-new 2 --golden-ids 11751 13 \
  --profile --report p1_report.json
```

这是带完整 HOLD 证据的开发者版本，不是生产或 SLA 声明。
