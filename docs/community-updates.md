# 社区版更新

各版本的完整说明见 [`desktop/release-notes/`](../desktop/release-notes/v2.0.0.md) 和
[GitHub Releases](https://github.com/alikon-art/DeterminFlow/releases)。

## v2

- 定位为免费给个人使用的 agent 框架，许可证改为 Sustainable Use License 1.0，见 [LICENSING.md](../LICENSING.md)。
- 界面源码不再公开，只随 Windows x64 和 Apple 芯片 Mac 的官方桌面安装包提供；不再提供 Docker 启动方式。
- 新增 CLI 供应商，会话检查点默认打开。
- 只支持单进程执行器，默认只监听本机，只用 SQLite。
- 去掉的功能：插件中间件、插件后台进程、记忆、持久工作区、任务级模型配置、产品助手会话。

从 v1 升级可能破坏原有工作区，请先备份，再完整卸载后重装。步骤见
[README 的“从 v1 升级”](../README.md#upgrade-from-v1)。

## v1.x

v1.x 不再维护：不再发布新版本，也不再修复其中的问题，包括安全问题。需要修复请升级到 v2。

v1.1.1 及以前的版本仍按 AGPL-3.0-only 提供，已发布的安装包、标签和签名保持不变。

- [v1.1.1](../desktop/release-notes/v1.1.1.md)：内置社区插件源、设置分类、`@` 引用资源、Skill 多文件包，以及记忆和工作区的宿主接口。
- [v1.1.0](../desktop/release-notes/v1.1.0.md)：资源广场、统一账户和 macOS 安装包。
