---
layout: home
hero:
  name: deepseek-ocr.rs
  text: 在本地识别文档图片
  tagline: 从源码构建 Rust CLI 或 HTTP 服务，用同一张示例图片验证识别结果。
  actions:
    - theme: brand
      text: 开始使用
      link: /zh/01_getting_started/01
    - theme: alt
      text: 接入 HTTP 服务
      link: /zh/02_inference/02
    - theme: alt
      text: 浏览中文手册
      link: /zh/
features:
  - title: 一次处理多张图片
    details: PaddleOCR-VL 1.8 专用命令只加载一次权重，每张图片输出一行 JSON。
    link: /zh/02_inference/01
  - title: 选择 CPU 精度
    details: 对照相同图片的 FP32 和 FP16 实测，按内存余量和等待时间做选择。
    link: /zh/03_performance/01
---
