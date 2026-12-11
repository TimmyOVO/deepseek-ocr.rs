---
name: github-push-ssh-fallback
description: ghfast.top HTTPS remote 在 SSH 会话里无法读取凭据时，改用 GitHub SSH 地址推送
---

## Symptom
在本机 SSH 登录会话中执行 `git push origin`，报 `fatal: could not read Username for 'https://ghfast.top': Device not configured`，但该账号已有可用的 GitHub SSH 密钥。

## Cause
`origin` 使用 `https://ghfast.top/https://github.com/...` 代理地址；当前会话无法访问桌面钥匙串中的 HTTPS 凭据，代理地址也没有可用的凭据输入方式。

## Fix
保留 `origin` 用于 fetch，推送时显式指定 SSH 远端：`git push git@github.com:litongjava/deepseek-ocr.rs.git <branch>`。不要为此把 token 发给第三方代理。

## Verification
`git ls-remote git@github.com:litongjava/deepseek-ocr.rs.git refs/heads/master refs/heads/feat/paddle18-macos-m2` 返回的提交与本地一致；随后 `git rev-list --left-right --count origin/master...master` 为 `0 0`。
