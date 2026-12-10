---
name: paddle18-metal-vision-fp32-fusion
description: M2 上大图已使用融合注意力，但视觉编码仍占约 8.6 秒时，优先检查 FP32 旋转位置编码和归一化，而非改投影精度
---

## Symptom
在 `8ea4ffb` 上用同一进程识别 1600×960 中文图，排除预热后，五轮热延迟中位数为 11.94 秒。开启单独的 GPU 同步诊断后，视觉编码中位数为 8.616 秒，文本预填充至首 token 为 2.562 秒。

## Cause
融合注意力没有覆盖前面的旋转位置编码或层归一化。二者仍由多步 FP32 张量运算组成，每个视觉层都要对大张量进行多次读写。单独将视觉线性投影改用 FP16，端到端只降到 11.56 秒，峰值 footprint 反而略升。

## Fix
保留视觉 FP32、像素预算及注意力同步点。Apple Silicon Metal 对连续 FP32 张量使用 Candle 的融合层归一化；大图 72 维头使用融合 RoPE，给内核传重复频率表的一半。CPU 保留原算法。

## Verification
最终 release 五轮热中位数为 8.72 秒，峰值 footprint 为 8.47 GiB。四张合成样本以及 NIST 数字正文和 scikit-image 扫描页的输出与基线逐字一致。真实 Metal 数值测试与本地 HTTP 大图请求均通过。复现命令及测量数据见 `docs/zh/03_performance/02.md` 的「五轮热测与真实文档对照」。
