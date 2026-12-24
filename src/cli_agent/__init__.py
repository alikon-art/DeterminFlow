"""外部 CLI Agent 作为委托会话运行时。

Session 仍是统一上层对象；本包只提供 CLI 委托运行时的能力声明、资格门禁、
通用启动配置以及工具桥。保持轻量导入：桥子进程与
`bridge_server` 不依赖本包的其他模块。
"""

# 打包后的后端程序以此为第一个参数时只运行工具桥，见 desktop/python/entrypoint.py。
FROZEN_BRIDGE_ARGUMENT = "--cli-tool-bridge"
