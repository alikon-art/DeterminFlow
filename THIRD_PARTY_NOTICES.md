# 第三方声明 / Third-party notices

这里只列许可证要求单独声明的第三方内容，它们继续适用自己的许可证，不受本仓库 [LICENSE](LICENSE) 约束。
其他依赖及其版本见 `pyproject.toml` 和 `requirements.lock`，各自适用自己的许可证。

This page lists only third-party material whose license calls for a separate notice. It remains under its own
license rather than this repository's [LICENSE](LICENSE). Other dependencies and their versions are listed in
`pyproject.toml` and `requirements.lock`, each under its own license.

## 随包安装的依赖 / Installed dependencies

DeterminFlow 运行时使用下面的组件，均未经修改。从源码安装时，它们由包管理器作为独立的 Python 包安装，
许可证全文在各自的 `<包名>-<版本>.dist-info` 目录中；打包后的桌面后端里，这些目录在 `_internal` 下。

其中 `pyte` 0.8.2 为 LGPL-3.0 组件：打包后的桌面后端将其 `.py` 源文件直接放在 `_internal/pyte` 目录下（不封入二进制归档），
便于用户依据 LGPL-3.0 查看、修改或就地替换；后端自身的完整对应源码与打包脚本也都在本公开仓库中。
`pyte` 0.8.2 上游发布的包里只附带了 LGPL-3.0 补充条款文本（`LICENSE`），其引用的 GNU GPL-3.0 全文保存在
[`desktop/pyinstaller/licenses`](desktop/pyinstaller/licenses/sources.json)，打包时一并放进 `pyte-0.8.2.dist-info/licenses/COPYING.GPL3`。

DeterminFlow uses the following unmodified components at runtime. When installed from source, the package manager
installs them as separate Python packages, with the full license text in each `<name>-<version>.dist-info`
directory. In the packaged desktop backend these directories are under `_internal`.

In particular, `pyte` 0.8.2 is licensed under LGPL-3.0: the packaged desktop backend keeps its `.py` source files
directly under `_internal/pyte` (outside the compiled bytecode archive) so that users can inspect, modify, or
replace it in place under LGPL-3.0, and the complete corresponding backend source code and packaging scripts are
also available in this public repository. Because the published wheel of `pyte` 0.8.2 carries only the LGPL-3.0
supplemental terms (`LICENSE`), the full GNU GPL-3.0 text incorporated by reference is kept in
[`desktop/pyinstaller/licenses`](desktop/pyinstaller/licenses/sources.json) and placed in
`pyte-0.8.2.dist-info/licenses/COPYING.GPL3` in the package.

| 组件 / Component | 版本 / Version | 许可证 / License | 源码 / Source |
|---|---|---|---|
| pyte | 0.8.2 | LGPL-3.0 | <https://github.com/selectel/pyte> |
| certifi | 2026.6.17 | MPL-2.0 | <https://github.com/certifi/python-certifi> |
| orjson | 3.11.9 | MPL-2.0 AND (Apache-2.0 OR MIT) | <https://github.com/ijl/orjson> |
| tqdm | 4.68.4 | MPL-2.0 AND MIT | <https://github.com/tqdm/tqdm> |

## 桌面后端附带的组件 / Components added to the packaged desktop backend

打包后的桌面后端除上面的依赖外，还仅分发 `claude-agent-sdk` 包中受 MIT 许可证保护的 Python 模块，供官方插件 `cli-agents` 使用；
MIT 许可证全文在产物的 `claude_agent_sdk-0.2.179.dist-info/licenses` 目录中。上游包内捆绑的专有 Claude Code 程序已在打包时移除，不包含在产物里。
上游说明文件同时提示：除组件自带 `LICENSE`（MIT）另有规定外，用户通过该 SDK 连接或使用本机 Claude Code 及 Anthropic 服务时，需自行遵守适用的 Anthropic 服务条款（如 Commercial Terms of Service 或消费者服务条款）。

In addition to the dependencies above, the packaged desktop backend distributes only the MIT-licensed Python
modules of `claude-agent-sdk` for the official plugin `cli-agents`; the full MIT license text is in
`claude_agent_sdk-0.2.179.dist-info/licenses` in the package. The proprietary Claude Code program bundled upstream
is stripped during packaging and is not included. Upstream documentation also notes that, except where a specific
component is covered by a different license as indicated in its `LICENSE` file (MIT), connecting to or using local
Claude Code and Anthropic services through the SDK is subject to the applicable Anthropic terms of service (such
as Anthropic's Commercial Terms of Service or consumer terms).

打包后的桌面后端含有 PyInstaller 的启动程序和加载脚本。PyInstaller 的许可证是 GPL-2.0-or-later，并带有 Bootloader Exception：
作者允许把编译好的启动程序及相关文件链接或嵌入到与其他程序的组合中，分发这样的组合不因使用这些文件而受限制；
GPL 的限制在其他方面仍然适用，例如修改这些文件，或者不链接进组合的可执行文件而单独分发它们。
PyInstaller 自带的运行时脚本，以及来自 `pyinstaller-hooks-contrib` 的运行时脚本，适用 Apache-2.0。
两者的许可证全文在产物 `_internal` 下各自的 `dist-info/licenses` 目录中。

The packaged desktop backend contains the bootloader and loader scripts of PyInstaller. PyInstaller is licensed under
GPL-2.0-or-later with a Bootloader Exception: its authors permit linking or embedding the compiled bootloader and
related files into combinations with other programs, and distributing those combinations without any restriction coming
from the use of those files. The GPL restrictions do apply in other respects, for example to modification of the files
and to distribution when not linked into a combined executable. The run-time hooks from PyInstaller itself and from
`pyinstaller-hooks-contrib` are licensed under Apache-2.0. The full license texts of both are in their
`dist-info/licenses` directories under `_internal` in the package.

产物还包含构建所用的 Python（来自 `python-build-standalone`）。Python 本身的许可证全文在 `_internal/licenses/python/LICENSE.txt`；
该 Python 发行版静态链接或随附的第三方 C 库（OpenSSL、SQLite、bzip2、Expat、libffi、mpdecimal、XZ/liblzma、zlib、libuuid、libedit、ncurses）的版权声明与许可证全文在
`_internal/licenses/python/THIRD_PARTY_LICENSES.txt`（源文件保存在 `desktop/pyinstaller/licenses/python/THIRD_PARTY_LICENSES.txt`）。

The package also contains the Python runtime it was built with (from `python-build-standalone`). Python's own
license is in `_internal/licenses/python/LICENSE.txt`, and the copyright notices and full license texts of the
third-party C libraries statically linked into or bundled with that Python build (OpenSSL, SQLite, bzip2, Expat,
libffi, mpdecimal, XZ/liblzma, zlib, libuuid, libedit, and ncurses) are in
`_internal/licenses/python/THIRD_PARTY_LICENSES.txt` (kept in
`desktop/pyinstaller/licenses/python/THIRD_PARTY_LICENSES.txt`).

`pillow` 12.3.0（MIT-CMU）的包里含有 libjpeg-turbo、FreeType、libwebp、LittleCMS 等图片库。
Pillow 和这些库的许可证全文都在产物的 `pillow-12.3.0.dist-info/licenses/LICENSE` 中。

The `pillow` 12.3.0 package (MIT-CMU) contains imaging libraries such as libjpeg-turbo, FreeType, libwebp, and
LittleCMS. The full license texts of Pillow and these libraries are in `pillow-12.3.0.dist-info/licenses/LICENSE` in
the package.

`langchain-core` 1.4.8 和 `langsmith` 0.10.3（均为 MIT）发布的包里没有许可证文件。它们的许可证全文取自上游仓库对应版本的标签，
保存在 [`desktop/pyinstaller/licenses`](desktop/pyinstaller/licenses/sources.json)，打包时放进产物里各自的 `dist-info/licenses` 目录。

The published packages of `langchain-core` 1.4.8 and `langsmith` 0.10.3, both MIT, contain no license file. Their full
license texts come from the matching tags of the upstream repositories, are kept in
[`desktop/pyinstaller/licenses`](desktop/pyinstaller/licenses/sources.json), and are placed in their
`dist-info/licenses` directories in the package.

| 组件 / Component | 版本 / Version | 许可证 / License | 源码 / Source |
|---|---|---|---|
| claude-agent-sdk | 0.2.179 | MIT，Copyright (c) 2025 Anthropic, PBC | <https://github.com/anthropics/claude-agent-sdk-python> |
| pyinstaller | 6.21.0 | GPL-2.0-or-later，带 / with Bootloader Exception；运行时脚本 / run-time hooks: Apache-2.0 | <https://github.com/pyinstaller/pyinstaller> |
| pyinstaller-hooks-contrib | 2026.11 | 运行时脚本 / run-time hooks: Apache-2.0 | <https://github.com/pyinstaller/pyinstaller-hooks-contrib> |

## 本仓库包含的内容 / Material included in this repository

| 内容 / Material | 位置 / Location | 版权 / Copyright | 许可证 / License |
|---|---|---|---|
| tiktoken 的 `o200k_base` 分词表 / `o200k_base` vocabulary from tiktoken | `src/core/tokenizers/o200k_base.tiktoken` | Copyright (c) 2022 OpenAI, Shantanu Jain | MIT，全文见 / full text in [LICENSE.tiktoken](src/core/tokenizers/LICENSE.tiktoken) |
| 会话标题提示词，改编自 T3 Code / Conversation title prompt, adapted from T3 Code | `src/agent/session_title.py` | Copyright (c) 2026 T3 Tools Inc. | MIT，全文见下 / full text below |

```text
MIT License

Copyright (c) 2026 T3 Tools Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
