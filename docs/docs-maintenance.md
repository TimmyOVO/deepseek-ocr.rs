# 文档维护记录

## 2026-12-09：建立中文使用手册

参考 `deepseek-code-docs` 的首页、按任务导航和本地预览方式，新增快速入门、命令行与 HTTP 接口、性能与诊断三章。命令使用仓库附带的合成图片，不包含用户文档、模型权重或推理日志。

- **内容验证：** 固定快照的五个文件通过 SHA-256 校验。按手册运行的 release CLI、Chat Completions 和 Responses 示例均读出 `HELLO 123`。性能一章列出基线的机器、精度、轮数和输入，不把短文本的结果推广到其他设备或任务。
- **站点验证：** 在 `docs/` 执行 `npm ci`、`npm run docs:build` 和 `npm run docs:check`；根路径与 `DOCS_BASE=/deepseek-ocr.rs/` 均得到 `pages=13 problems=0`。浏览器从子路径首页进入 HTTP 指南，能通过默认展开的侧栏定位到带中文冒号的「发送图片」一节。
