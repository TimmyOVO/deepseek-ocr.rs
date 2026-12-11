# deepseek-ocr.rs 中文使用手册

`deepseek-ocr.rs` 提供本地 OCR 命令行和兼容 OpenAI 请求格式的 HTTP 服务。项目包含 DeepSeek‑OCR、PaddleOCR‑VL 和 DotsOCR 后端。下面的可运行示例使用 **PaddleOCR‑VL 1.8**；旧模型仍用 `paddleocr-vl`，不用迁移已有配置。

| 我想做什么 | 从哪里开始 |
| --- | --- |
| 从源码编译，在 CPU 上跑第一张图片 | [构建与首次运行](01_getting_started/01.md) |
| 离线运行，固定权重版本 | [准备模型文件](01_getting_started/02.md) |
| 一次识别多张图，输出 JSON Lines | [使用 paddle18-fast](02_inference/01.md) |
| 从自己的程序发送图片、读取识别结果 | [调用 HTTP 服务](02_inference/02.md) |
| 内存不够，或者想判断换精度值不值得 | [CPU 实测与排查](03_performance/01.md) |

如果有一张多栏页面，先分清任务：这里的 1.8 命令接收图片或已裁好的区域；它不会替你给 PDF 分页、检测整页版面，再按阅读顺序拼回结果。若已知表格的位置，可以直接裁出表格并选择 `table` 任务。

[完整模型矩阵与项目概览](https://github.com/litongjava/deepseek-ocr.rs/blob/master/README_CN.md) · [文档维护方法](../README.md)
