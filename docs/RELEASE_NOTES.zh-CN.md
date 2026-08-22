# V0.2.0 发布说明

V0.2.0 用 exact-base class-C、quad-rs0 栈和 12 条 dense-W1 attention edge 替换
V0.1 的物理文本核心。新的 response-first ABI 每个位置只返回 6 对 attention K/V
发布量，final hidden 与压缩 recurrent state 继续留在设备链中。

正确性门覆盖：21/21 position-0 输出逐字节精确、LM-head logits 逐字节精确、
P1/P3/fixed256 板端 token，以及单体运行与逻辑 PD 导出后新进程导入的一致性。
性能门以物理 V0.1 release OM 为 control，P1 和 P3 各跑 6 组 AB/BA 配对。

平均配对加速为 **35.350%**；V0.2-V0.1 总延迟差的 95% 置信区间为
**[-75.516, -72.780] ms/token**。该次 session 的 V0.2 中位数为
135.574 ms/token（7.376 tok/s），它不是跨板 SLA。

本版本可作为公开开发者版本发布；production/SLA 资格仍为 false。
