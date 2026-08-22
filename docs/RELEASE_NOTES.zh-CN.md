# V0.2.1 发布说明

V0.2.1 更新了两个 text-core 二进制：`decode.om` 携带 position-0 文本 requant
候选；`prefill.om` 是独立的 fixed256 图像行 handle，与 decode 仅相差 18 个
读侧参数字节。LM head、token embedding、host-K replay 和 vision encoder
保持不变。

新增内容：

- 40-case FP32 参考语料：26 个文本、8 个 prepared-row 多模态、5 个 context
  边界和 1 个越界负例；
- 商业板全量运行、文本/视觉 PD seam、20 次独立加载/执行/卸载稳定性循环；
- runtime 在接受生产 manifest 前逐字段核验冻结 scope；
- 条件常驻：纯文本只加载 decode+head，prepared fixed256 加载
  prefill+decode+head；
- decode/image 物理 handle 切换时全量播种 K/V 镜像，补齐多模态 cache 历史，
  并让两个 PD seam 都精确通过；
- 同步的英文与简体中文发布文档。

扩展文本和多模态准确率未达到预注册阈值，因此生产门为 HOLD；V0.2.1 仍是
公开开发者版本。
