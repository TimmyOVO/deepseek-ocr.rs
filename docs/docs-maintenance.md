# 文档维护记录

## 2026-12-10：补充 Metal 视觉编码优化方法

在性能章增加[从分段计时到算子验证的方法](zh/03_performance/02.md#如何在-metal-上保留-fp32-并加速视觉编码)，列出两种 FP32 融合的触发条件、实现和数值回归入口。验证命令：`npm --prefix docs run docs:build && npm --prefix docs run docs:check`。

## 2026-12-10：补充 M2 视觉编码五轮热测

在 [Apple M2 复测](zh/03_performance/02.md#五轮热测与真实文档对照) 中分开记录同步诊断与普通 release 的端到端延迟，补充 FP16 投影对照、两张公开文档裁片的来源和复现命令。

验证：`npm --prefix docs run docs:build && npm --prefix docs run docs:check` 通过，`pages=14 problems=0`。

## 2026-12-10：增加 Apple M2 实测

在性能章新增 [Apple M2 复测](zh/03_performance/02.md) 和三张合成中文图。区分准备、逐图耗时、峰值 RSS 和 macOS 内存 footprint，给出使用固定官方权重的 CLI、Metal 数值回归和回环 HTTP 请求命令。站点检查命令：在 `docs/` 运行 `npm run docs:build && npm run docs:check`。

## 2026-12-09：建立中文使用手册

参考 `deepseek-code-docs` 的首页、按任务导航和本地预览方式，新增快速入门、命令行与 HTTP 接口、性能与诊断三章。命令使用仓库附带的合成图片，不包含用户文档、模型权重或推理日志。

- **内容验证：** 固定快照的五个文件通过 SHA-256 校验。按手册运行的 release CLI、Chat Completions 和 Responses 示例均读出 `HELLO 123`。性能一章列出基线的机器、精度、轮数和输入，不把短文本的结果推广到其他设备或任务。
- **站点验证：** 在 `docs/` 执行 `npm ci`、`npm run docs:build` 和 `npm run docs:check`；根路径与 `DOCS_BASE=/deepseek-ocr.rs/` 均得到 `pages=13 problems=0`。浏览器从子路径首页进入 HTTP 指南，能通过默认展开的侧栏定位到带中文冒号的「发送图片」一节。
