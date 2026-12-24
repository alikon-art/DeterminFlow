# Security Policy

## 受支持的版本 / Supported versions

| 版本 / Version | 安全修复 / Security fixes |
|---|---|
| v2 | 提供 / Yes |
| v1.x | 不提供 / No |

v1.x 不再维护：不再发布新版本，也不再修复其中的问题，包括安全问题。需要修复请升级到 v2，
升级前先看 [README 的“从 v1 升级”](README.md#upgrade-from-v1)。

v1.x is no longer maintained: there will be no new v1.x releases and no further fixes, including security
fixes. To get fixes, upgrade to v2. Read [Upgrade from v1](README.en.md#upgrade-from-v1) first.

## 报告安全问题

请使用 GitHub 仓库的 **Security → Report a vulnerability** 私密报告功能，不要把漏洞、
凭据或可复现攻击细节发到公开 Issue。

报告中请包含受影响版本、复现条件、影响范围和你已经尝试过的缓解方法。维护者确认后会
在修复完成前与你保持沟通。

## 运行边界

DeterminFlow Plugin 当前是本机可信代码，会继承 Core 进程的系统权限。只安装你信任且
审查过来源的 Plugin，并使用独立运行账户、最小化环境变量和节点级工具权限。更强的
Plugin 与 LLM 工作区沙箱仍在 Roadmap。

DeterminFlow 供个人在本机使用，默认只监听本机。社区版不支持服务器部署，请不要把本机接口暴露到局域网或公网。

使用 CLI 供应商时，DeterminFlow 只调用你自己安装和登录的官方 CLI，不读取登录凭据。这些 CLI 同样以你的
系统权限运行。

请始终通过环境变量或 Secret File 提供凭据，不要把凭据写入仓库配置。
