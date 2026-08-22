# Qwen3.5 → PICO：实测调优经验

[English](RECIPE.md) | 简体中文

本文总结由 funcsim、板端数值门、逐算子 profiling 与整链 self-fed replay 支持的经验。

硬件为 SS928（Hi3403），当前交付采用厂商 ATC 与 A16W8 IFMR。

## 1. 先排除 AICPU cliff

最初 DeltaNet 单层约 62 ms，主因不是权重或 Cube，而是 `softplus` 和双轴
broadcast 外积落到 AICPU。NPU profiler 只解释约 10% wall time 本身就是线索。
把外积改写为 NPU 接受的单轴 broadcast，并将 Softplus 写成 `Log(1+Exp)` 后，
单层降到约 7 ms。

规则：CPU fallback 的优先级高于小幅量化调参；NPU 时间总和远小于 wall time 时，
先查 AICPU 或 host 回退。任何改写都必须同时过单步数值门和整链 greedy 门。

## 2. high-precision 与 requant seam 不是越多越好

扩大高精度节点集合会增加 high-precision ↔ quantized 边界，每个边界都是 requant
seam；更多 seam 可能让 next-hidden 更差，而且不一定更快。实测中，小而连续的
高精度核心优于全图高精度。

精确 requant 门应分三层：

1. 固定输入验证单节点/单层输出、scale、zero-point 与饱和情况。
2. 整层 self-fed 必须使用模型自己的上一拍状态，不能一直喂参考状态。
3. 整模比较 greedy token、top-k 裕量和首次分歧位置。

不要用单步 cosine 代替最终目标。误差方向与 seam 分布经常比总误差幅度更重要。

## 3. per-channel 量化

per-channel 落地必须把通道轴、scale 排列、权重物理布局和消费该权重的 Cube
描述符绑定成一个契约。只修改 scale 而不核对布局，局部门可能合理，整层却会发生
系统性通道错位。

推荐流程：

- 从逻辑权重形状明确通道轴，再映射到 OM 的物理行顺序。
- 以 owner-controlled mapper 输出或合格 emitter 为基线做单字段差分。
- 逐通道检查 scale 有限、非零、量化范围与饱和率。
- 依次通过离线反量化误差、funcsim 数值门和板端逐 token 门。
- manifest 同时记录权重 SHA、scale SHA、轴、dtype、packing 与消费者 OM SHA。
- 回滚必须恢复整个契约，不能只恢复权重或 scale 的一半。

LM head 这类带宽受限节点使用 per-channel 通常主要购买准确率；只有位宽或实际数据量
下降，吞吐才可能提高。

## 4. 多模态资格要覆盖交界面

只证明 vision encoder 单独正确不够。需要固定图像预处理和 patch/row 排列，记录
vision 输入输出哈希；检查 image token 的数量、位置和替换行数；在 position 0、
图像边界和最后一行图像之后做 frame 字节门；同时比较首 token 与后续 token。

PD export 必须由新进程 import 后与单体链比较，避免同进程残留状态掩盖缺陷。分辨率
也是资格契约的一部分：V0.2 只声明固定 256×256。改变默认分辨率需要新的预处理、
shape、fixture、数值与性能资格，但不应默认等同于重新训练上游模型。

当前 runtime 接收预处理后的 vision rows，而不是原始图片；原始图像 processor、
tokenizer UI 和服务层属于产品封装，不应和 OM 数值资格混成一门。

## 5. 板端机械成本要单独建账

每次 execute 包含主机写入、等待、响应读取和协议成本。设备内 hidden/state 自链
很便宜，大状态经主机往返则很贵。时间应拆成 OM execute、主机组帧、传输/回读、
host replay 与 head，而不是只看一个总 tok/s。

V0.2 的 response-first ABI 只发布六对 attention K/V，final hidden 与 recurrent
state 保持设备链；这也为逻辑 PD 分离提供了明确状态边界。

## 6. funcsim、板端和整链门职责不同

funcsim 与板端并非逐位相同的执行器。门的顺序应是：离线字节/结构门 → funcsim
数值门 → 板端 token 门 → 同 session 配对性能门。若两端分歧，固定相同输入逐层
定位，而不是继续调全局 scale。

长记忆 DeltaNet 状态会累积噪声，中间 state cosine 可能很低，但 residual、RMSNorm
和 gate 仍可能让最终 token 完全正确。先用单步门排除明显错误，再以 self-fed 整链
和板端 greedy 作为真正验收，不要为一个中间 cosine 数字无限增加 requant seam。

## 7. 发布门

一次可发布优化至少包含：不可变的 OM/运行时/fixture SHA256，token 与 logits/top-k、
host-state、PD seam 结果，同板同 session 交替 AB/BA 的配对性能与 95% CI，以及
可关闭的新路径或等价 control。

同时要写清非声明项，例如顺序 M=1 prefill、固定 256×256 和
`production_eligible=false`。绝对 baseline 异常时可以保留有统计支持的配对 delta，
但绝对 tok/s 只能标为 session observation，不能升级为跨板承诺。
