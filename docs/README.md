# 维护中文使用手册

读者从[中文手册](zh/index.md)开始。直接在 GitHub 上阅读无需安装依赖。本目录也是一个独立的 VitePress 站点；构建文档不需要 Rust 或模型权重。

## 本地预览

使用 Node.js 20 或更新版本及 npm。从仓库根目录运行：

```bash
cd docs
npm ci
npm run docs:dev -- --host 127.0.0.1
```

打开终端显示的地址。这个端口提供文档网页，不是 OCR API。在 `docs/` 下运行以下命令生成静态站点并检查链接、标题锚点和侧边栏：

```bash
npm run docs:build && npm run docs:check
```

如果站点将部署到子路径，在构建和检查时使用同一前缀，例如 `DOCS_BASE=/deepseek-ocr.rs/`。生成目录是 `.vitepress/dist/`；不要提交生成物或 `node_modules/`。这里不自动部署或开放 HTTP 推理服务。

## 添加一篇文档

在 `zh/NN_topic/` 新建两位编号的 Markdown 文件，用一个 H1 命名页面，用 H2、H3 标出读者要找的操作。在同章 `readme.md` 添加链接，并检查[中文入口](zh/index.md)是否需要新的任务入口。侧边栏从这些标题生成，不需要再录入一份节标题。结构调整和验证结果记录在[维护记录](docs-maintenance.md)。
