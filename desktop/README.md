# DeterminFlow Desktop

本目录包含将 Python 后端打包为桌面运行时的脚本与配置。完整桌面安装包请到
[GitHub Releases](https://github.com/alikon-art/DeterminFlow/releases/latest) 下载。

从源码直接运行后端不需要这里的内容，见仓库根目录的 [README](../README.md#从源码运行)。

## 目录

| 路径 | 作用 |
|---|---|
| `python/` | 冻结后端的入口和运行目录处理 |
| `pyinstaller/determinflow-backend.spec` | PyInstaller `onedir` 配置 |
| `scripts/stage_defaults.py` | 从 Git `HEAD` 的白名单文件生成默认配置 |
| `scripts/build_backend.py` | 构建后端，`--flavor core` 或 `--flavor full` |
| `scripts/stage_official_plugins.py` | 按锁文件准备 Full 预装的官方插件 |
| `scripts/refresh_official_plugin_lock.py` | 更新 `official-plugins.lock.json`，`--check` 只检查 |
| `scripts/install_macos_build_dependencies.py` | 在 macOS 上安装按 11.0 兼容目标构建的依赖，Apple 芯片和 Intel 各用自己的 |
| `scripts/sign_macos_backend.py` | 对 macOS 后端内的二进制签名 |
| `scripts/verify_backend.py` | 检查暂存的默认配置、构建好的后端和预装插件 |
| `scripts/smoke_backend.py` | 启动构建好的后端，检查任务执行和数据库 |
| `scripts/smoke_cli_sessions.py` | 启动构建好的 Full 后端，用假的 CLI 程序走一遍 CLI 会话，不需要安装或登录任何 CLI |
| `scripts/fake_claude_cli.py` | 上一项用的假 CLI 程序 |
| `release-notes/` | 各版本发行说明 |

## Core 与 Full

| 类型 | 内容 |
|---|---|
| Core | 只有 DeterminFlow Core，不捆绑插件 |
| Full | 同一个 Core，加 `official-plugins.lock.json` 锁定的官方插件 |

两者使用同样的数据目录和更新方式。Full 首次启动时把预装插件合并进用户数据并启用一次；已安装的插件保持原版本，
只有与当前后端不兼容的官方插件（`python/runtime.py` 的 `MINIMUM_PLUGIN_VERSIONS`）会换成预装的版本，旧版本留作回退。
用户停用的插件不会被重新启用，卸载过的不会被装回。

Windows 自动更新使用 Full 安装包：原来有预装插件的继续保留，原来是 Core 的更新后仍不带插件。

官方插件可以在插件页单独更新，优先使用带签名的 HTTPS 下载；下载不可用、签名或内容校验失败时回退到 Git。

## 构建后端

构建只读取 Git `HEAD` 中的白名单配置。模型配置由 `models_config.example.json` 生成，MCP Server 和插件默认关闭。
本机的 `config/models_config.json`、工作数据、插件状态和凭据不会进入产物。

打包用的 Python 自带的 SQLite 会进入产物，必须满足根目录 [README](../README.md#从源码运行) 写明的版本要求。
很多系统自带的 Python 不满足，打包脚本会直接报错。请用 uv 安装钉住的 Python 3.11.16（SQLite 3.53.1），在仓库根目录运行：

```bash
uv python install 3.11.16
uv venv --managed-python --python 3.11.16 --seed desktop/.build/venv
source desktop/.build/venv/bin/activate
python -m pip install -r requirements.lock pyinstaller==6.21.0 pyinstaller-hooks-contrib==2026.11 claude-agent-sdk==0.2.179
python desktop/scripts/build_backend.py --flavor core
python desktop/scripts/verify_backend.py
python desktop/scripts/smoke_backend.py
```

Windows 上用 `desktop\.build\venv\Scripts\Activate.ps1` 激活环境，其余命令相同。

产物在 `desktop/runtime/backend/`。`--flavor full` 会从官方插件仓库取得锁定的版本，需要联网；打好后再运行：

```bash
python desktop/scripts/verify_backend.py --expected-flavor full
python desktop/scripts/smoke_cli_sessions.py
```

### `claude-agent-sdk`

官方插件 `cli-agents` 需要 Python 包 `claude-agent-sdk`。打包后的后端不能再安装依赖，所以 Core 和 Full 都带上它的 Python 模块。
这个包自带的 Claude Code 程序不进入产物，`verify_backend.py` 会检查。打包环境里的版本与插件要求的不一致时，Full 打包失败。

### 从本机仓库取官方插件

锁定的提交还没有推送到公开仓库时，可以改从本机的 Git 仓库取：

```bash
python desktop/scripts/build_backend.py --flavor full --plugin-repository <本机插件仓库路径>
```

脚本仍按锁文件核对提交号和各插件版本，产物里记录的来源仍是官方仓库。
`refresh_official_plugin_lock.py` 也接受这个参数，这时锁定该仓库当前检出的提交。

### macOS 兼容目标

macOS 需要兼容 11.0 时，先准备单独的环境：

```bash
uv venv --managed-python --python 3.11.16 --seed desktop/.build/macos-venv
desktop/.build/macos-venv/bin/python desktop/scripts/install_macos_build_dependencies.py
MACOSX_DEPLOYMENT_TARGET=11.0 desktop/.build/macos-venv/bin/python \
  desktop/scripts/build_backend.py --flavor core
desktop/.build/macos-venv/bin/python desktop/scripts/smoke_backend.py
```

## 限制

- 不内置 Node.js、npm、Git、Git Bash 和各家 CLI 程序。CLI 会话使用用户自己安装并登录的 CLI，查找方式见根目录 [README](../README.md#cli-供应商)。
- Windows 上 `execute_command` 使用 `cmd.exe`；Python Workflow 由冻结后端执行；Shell Workflow 需要另行安装 Git Bash。
