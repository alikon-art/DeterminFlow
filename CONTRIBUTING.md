# Contributing to DeterminFlow

感谢你关注 DeterminFlow。

本仓库目前不接受外部代码贡献，只收问题反馈。请不要提交 Pull Request，收到后会说明原因并关闭。

## 反馈问题

- Bug 和功能建议请开 [Issue](https://github.com/alikon-art/DeterminFlow/issues)，写明 DeterminFlow 版本、
  操作系统、复现步骤、预期结果和实际结果。
- 不要在 Issue、日志或附件中放入 API Key、密码和真实业务数据。
- 安全问题请按 [SECURITY.md](SECURITY.md) 私密报告。
- 许可证和商业授权见 [LICENSING.md](LICENSING.md)。

自己开发的 Plugin 可以投稿到
[社区插件目录](https://github.com/alikon-art/DeterminFlow-Community-Plugins)，规则见该仓库的说明。

## 在本机修改和验证

许可证允许为个人用途和公司内部用途修改源码。按 [README](README.md#从源码运行) 准备好 Python 环境后运行：

```bash
uv pip install -r requirements-dev.lock
.venv/bin/python -m pytest -q -n 3 --dist=loadfile
```

本仓库不含界面源码，从源码运行只启动本机接口。
