---
name: paddle18-metal-operator-trace
description: M2 上默认 Metal trace 把多个算子合并计时；如何在真实 OCR 请求里分清文本预填充和视觉热点
---

## Symptom
在 PaddleOCR-VL 1.8 的 1600×960 中文图上，默认 Metal System Trace 中的一个约 0.20 秒 GPU 区间同时标有 `full_attention`、`matmul`、`binary`、`copy_strided` 等名字。不能把该区间的耗时全部归给视觉注意力，也不能只按调用次数排序。

## Cause
Candle 0.9.2 的 `CANDLE_METAL_COMPUTE_PER_BUFFER` 默认为 50。Instruments 在这台机器上导出的 GPU 区间可能覆盖多个算子；应用侧编码时长也不是 GPU 执行时长。

## Fix
保留默认配置做端到端基准。另起一次同样的 release CLI，在 `xcrun xctrace record --template 'Metal System Trace'` 中用 `--env CANDLE_METAL_COMPUTE_PER_BUFFER=1` 启动目标；这改变提交节奏，只用于诊断。从 `metal-gpu-intervals` 表筛选 **CLI 进程**，按时间排序，在每层的重复序列内结合源码解释通用标签。若记录器只报告系统日志流不完整，不要据此宣布采集成功或整份不可用：分别核对 CLI 输出、目标进程、导出的 GPU 行以及预期层数。

## Verification
在 16 GiB M2、官方 1.8 模型、Metal F16 和默认像素预算下，默认采集的两次识别和拆分采集的一次识别均给出相同中文、1255 个输入和 11 个输出 token。拆分记录实际导出 16655 个目标 GPU 区间，包含 27 次视觉 `full_attention`；在 18 个文本预填充层各匹配到一次 `matmul → affine → binary → reduce → binary → uexp → reduce → binary → matmul`。其中三次 `binary` 在 18 层合计约 1.60 秒，对应加注意力偏置、softmax 减最大值和除以总和。这是带诊断设置的算子区间，不是移除这些步骤后能省下的秒数。生产对照口径见 `docs/zh/03_performance/02.md`。
