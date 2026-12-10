---
name: paddle18-metal-large-image-footprint
description: Apple M2 上 PaddleOCR-VL 1.8 大图输出正确但内存 footprint 接近 16 GiB
---

## Symptom
同一进程连续识别短文本和 1600×960 中文图，Metal F16 大图耗时 63.80 秒。RSS 只有 3.52 GiB，macOS 报告的峰值 footprint 却达到 16.00 GiB。

## Cause
SigLIP 在 F16 模型上仍按 FP32 计算。该大图有 4968 个视觉块，旧 Metal 路径在每层显式构造完整分数矩阵（单张约 1.47 GiB）并做 softmax。只替换矩阵计算仍不能限制异步 GPU 工作的临时缓冲区生命周期。

## Fix
在 Apple Silicon macOS 上对 72 维头、至少 1024 个视觉块使用 Candle 的非因果 Metal SDPA，并在这条大图路径等待前序 GPU 工作完成。不改像素预算，也不改 CPU 分块算法。

## Verification
在 M2 上用 release CLI、同一官方 1.8 权重、6 个线程、每图上限 48 token，四图文本与 CPU 逐字相同；大图降至 11.71 秒，四图峰值 footprint 为 8.80 GiB。真实 Metal 1025 位置数值回归与完整 softmax 的最大绝对误差小于 `1e-4`。复现和计量口径见 `docs/zh/03_performance/02.md`。
