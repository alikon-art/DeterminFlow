<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="web/public/brand/determinflow-lockup-dark.svg">
    <img src="web/public/brand/determinflow-lockup.svg" alt="DeterminFlow" width="720">
  </picture>
</h1>

<p><strong>Deterministic workflows for probabilistic AI.</strong></p>

<p>An agent framework that is free for personal use: build, validate, recover, and reliably rerun complex AI workflows.</p>

<p>
  <a href="https://github.com/alikon-art/DeterminFlow/releases"><img src="https://img.shields.io/github/v/release/alikon-art/DeterminFlow?display_name=tag&sort=semver" alt="Release"></a>
  <a href="https://github.com/alikon-art/DeterminFlow/actions/workflows/ci.yml"><img src="https://github.com/alikon-art/DeterminFlow/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/alikon-art/DeterminFlow/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Sustainable_Use_1.0-blue" alt="License: Sustainable Use License 1.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
</p>

<p>
  <a href="#why-determinflow"><u>Why DeterminFlow</u></a> ·
  <a href="#production-proof"><u>Case study</u></a> ·
  <a href="#features"><u>Features</u></a> ·
  <a href="#quick-start"><u>Quick start</u></a> ·
  <a href="#plugins"><u>Plugins</u></a> ·
  <a href="#upgrade-from-v1"><u>Upgrade from v1</u></a> ·
  <a href="#community"><u>Community</u></a>
</p>

<p><strong>English</strong> · <a href="README.md">简体中文</a></p>

</div>

<p align="center">
  <a href="https://novelbuilt.com/">
    <img src="docs/assets/screenshots/bishu-writing-workflow.png" alt="The NovelBuilt chapter-production workflow running on DeterminFlow" width="100%">
  </a>
</p>

<p align="center"><sub>A real chapter-production workflow: direction, context, specialist writers, synthesis, validation, rendering, and persistence.</sub></p>

DeterminFlow Community Edition is an agent framework that is free for personal use. It turns LLM
calls, scripts, external API calls, database operations, and human approvals into versioned, validated,
retryable, recoverable, and auditable workflows that run on your own computer.

Each Agent owns one clearly bounded node: it receives only the context and tools needed for that
step and returns a verifiable result. DeterminFlow owns control flow, data flow, retries, and recovery.

> DeterminFlow has already been validated in the real AI novel production pipeline behind
> [NovelBuilt](https://novelbuilt.com/).

> [!IMPORTANT]
> Personal use and internal use within a company are free. The Community Edition does not provide API
> integration, and server deployment is neither provided nor supported. To use DeterminFlow as the
> engine of a product (built into a product or service you offer to others), either do your own
> development on top of it and obtain a commercial license, or purchase a commercial license.
> See [LICENSING.md](LICENSING.md).

<a id="why-determinflow"></a>

## Why not just use Codex, Claude, or another single-agent framework?

Codex, Claude, and similar single-agent frameworks are excellent when the path is unknown. Once a
process is clear, asking one Agent to reread the full context, remember every step, and call every
tool usually makes the job slower, more expensive, and harder to maintain.

| Problem | Codex, Claude, and similar single-agent frameworks | DeterminFlow |
|---|---|---|
| Change the process | Edit prompts, skills, and natural-language constraints | Change versioned nodes, variables, branches, and subprocesses |
| Isolate context | Long runs typically carry a growing history forward | Each Agent Node sees only its local context |
| Enforce structured output | Rely on the model to keep following the agreement | Structured outputs, script validation, automatic repair, and targeted retries |
| Handle failures | Decide manually where to restart | Resume from the failed node without rerunning completed work |
| Limit permissions | One Agent typically receives the tools needed by the whole process | Each node receives only the tools it needs |
| Audit cost | Usage is typically aggregated around the whole task | Account for every node, attempt, and model call separately |
| Reuse the process | Describe the task again each time, or write your own scheduling scripts | Save it as a Workflow and run it manually, schedule it with Automation, or package it as a Plugin |

The difference is practical:

- **Faster development:** Combine reliable nodes, validate the flow, then run it again and again.
- **Easier maintenance:** Processes, parameters, and outputs have a stable structure instead of living in one large prompt.
- **More stable execution:** Models handle judgment while the Runtime owns control flow and data flow.
- **No full restart after failure:** Audit, retry, and recover any node without rerunning a long process from the beginning.
- **Fewer tokens:** Each model reads only the context it needs instead of repeatedly carrying the full history.
- **Smaller permissions:** Tools can be narrowed per node, with stronger LLM workspace sandboxing on the Roadmap.

<a id="production-proof"></a>

## Case study: saving 70%–89% of tokens in AI novel chapter production

[NovelBuilt](https://novelbuilt.com/) uses DeterminFlow to coordinate a chapter-production pipeline
with directors, world-state and character maintenance, specialist writers, synthesis, validation,
rendering, and persistence.

One completed production task used **11 isolated model sessions**. A single run in DeterminFlow
consumed **176,584 tokens**. If the same process were handled by one long-chain Agent carrying
repeated context, tool results, and repair loops, estimated token usage could reach **9.1×** that of
DeterminFlow:

| Single-agent scenario | Estimated total tokens | Relative to DeterminFlow | DeterminFlow saving | Terra API equivalent | Sol API equivalent |
|---|---:|---:|---:|---:|---:|
| Highly optimized, almost no extra tool loops | ~595K | 3.4× | ~70% | $0.90 | $2.26 |
| Typical tool calls and context growth | ~970K | 5.5× | ~82% | $1.47 | $3.68 |
| Validation repair, retries, or long context | ~1.61M | 9.1× | ~89% | $2.43 | $6.08 |

> Estimated from the real Workflow token ledger plus repeated context, tool output, and repair-loop
> overhead in a long-chain Agent; API prices reflect the rates used at the time of estimation.

In this real production workflow, node-level context isolation is estimated to reduce token usage by
roughly **70%–89%**.

<a id="features"></a>

## DeterminFlow's core capabilities

### Workflow authoring

- Visual Workflow Editor with variables, conditions, parallel branches, loops, approvals, and subprocesses
- Agent, Script, Approval, and Subprocess Core Nodes
- Per-node inputs, outputs, model selection, and failure policy
- A general Core Node abstraction; modify the source yourself when you need a new node type

### Reliable execution

- Frozen Workflow definitions and inputs for every running task
- Automatic retry, manual retry, skip, and resume from the failed node
- Persistent checkpoints across process restarts
- Independent attempt history for parallel branches, loops, and subprocesses

### LLM boundaries

- Isolated sessions and token ledgers for every Agent Node
- Per-node tool allowlists, denylists, workspace configuration, and maximum turns
- JSON detection, parsing, repair, and model retry
- Directed upstream rejection when a downstream node needs a specific result corrected

### Observation and reuse

- Usage and status views across Workflow, Task, Node, attempt, and model call
- Desktop interface, Cron Automation, live events, and health checks
- MCP tools, Prompt and Agent templates, Skills, and Rules as reusable Workflow building blocks
- A standalone Core that does not require any product plugin

### Resource marketplace and shared account

- Discover, install, update, and publish community Skills; this release distributes Skills only
- Check updates from the Skills page with source, version, and content verification
- Use one account for the marketplace and public model service, with browser authorization and desktop return

### One workspace around the Workflow

Conversation, Workflow authoring, Cron, Skills, Rules, and Plugins live in one desktop interface.

![DeterminFlow desktop chat view](docs/assets/screenshots/console-home.png)

## How it works

```mermaid
flowchart LR
    I["Manual / Schedule / Agent Input"] --> W["Versioned Workflow"]
    W --> A["Agent Node<br/>local context + minimum tools"]
    A --> V["Output validation"]
    V -->|"invalid"| A
    V -->|"valid"| S["Script / API / Database"]
    S --> C["Checkpoint + audit trail"]
    C --> O["Files / Data / Plugin Output"]
```

1. Freeze the Workflow, parameters, and node inputs when a task starts.
2. Run each Agent Node in an independent session with only the tools it needs.
3. Repair, retry, skip, or request human input when an output fails validation.
4. Use Script Nodes for deterministic work such as file conversion, API calls, and persistence.
5. Store every attempt, error, token record, artifact, and checkpoint so execution can resume safely.

<a id="plugins"></a>

## Extension: package complete workflows as Plugins

DeterminFlow handles process execution. Plugins package the process with everything it needs to run.
Common use cases include:

| Use case | What a Plugin can include |
|---|---|
| Share a mature process for others to install | Workflows, Agents, Prompts, Skills, Rules, and preset phrases |
| Connect a new model provider, session runtime, or settings page | Plugin routes, configuration, health checks, and lightweight pages |
| Keep data that belongs to the workflow | Script Libraries, database migrations, persistence, and recovery logic |

### Official plugins and a public case study

Official plugins live in
[`DeterminFlow-Plugins`](https://github.com/alikon-art/DeterminFlow-Plugins). The
[`bishu-novel`](https://github.com/alikon-art/DeterminFlow-Plugins/tree/main/plugins/bishu-novel)
package is a source-available AI novel Workflow case drawn from NovelBuilt's production pipeline. Its
current public release contains:

| Production Workflows | Orchestration nodes | Agent / Prompt pairs | Reusable script modules |
|---:|---:|---:|---:|
| 7 | 84 | 33 | 15 |

It covers book setup, characters, story planning, volume and near-term outlines, chapter production,
post-hoc state updates, and polishing. The public plugin uses local files and checkpoints in the
user workspace; it does not require a database, separate API service, or migrations.

The optional [`public-api`](https://github.com/alikon-art/DeterminFlow-Plugins/tree/main/plugins/public-api)
plugin provides the public model service on Windows and macOS and shares the Core account session.
Install it from the first-run guide or the Plugins page; Core loads none of its logic while it is not
installed or not enabled.

### CLI providers

The official
[`cli-agents`](https://github.com/alikon-art/DeterminFlow-Plugins/tree/main/plugins/cli-agents)
plugin lets DeterminFlow run sessions with the Claude Code, Codex, Antigravity, Cursor, and Grok CLIs
installed on your computer:

- You install and sign in to each CLI yourself. The desktop installers do not include any of these CLIs.
- You can enter the full path of the CLI program (`cli_path`) in the configuration of the CLI provider. If it is
  empty, DeterminFlow looks in `PATH` first, then in `~/.local/bin`, `/opt/homebrew/bin`, and `/usr/local/bin`.
- An app opened from the macOS graphical interface usually does not see the `PATH` entries set up in your
  terminal. If the CLI is installed elsewhere, for example by a Node version manager, enter its full path.
- Sign in with the command shown when you check the provider. DeterminFlow uses a separate account
  directory for each CLI provider, so your usual sign-in in the terminal does not carry over. Cursor on macOS is
  the exception: its sign-in is stored in the system keychain and does carry over.
- On Windows, Claude Code is supported only as the `claude.exe` from the official installer, not the npm version.
- DeterminFlow only calls the official CLI itself and does not read its login credentials.
- You are responsible for complying with each vendor's terms of use.
- When running from source, first [install the plugin](#install-plugins-when-running-from-source), then set
  `CLI_AGENT_SESSIONS_ENABLED=true` in `.env` and restart.

### Community plugins

Community submissions live in the separate
[`DeterminFlow-Community-Plugins`](https://github.com/alikon-art/DeterminFlow-Community-Plugins)
repository, not the official plugin repo. Core ships that community source so you can browse and
install from the Plugins page. Listing only means the package passed structural checks; it is not an
official security endorsement or a maintenance promise. Community plugins run with the same
privileges as the DeterminFlow process and are not sandboxed. Confirm the risk before installing.
You can also add your own Git repository.

> [!NOTE]
> Plugins compose Workflows from existing Core Nodes. If you need a new node type, modify the Core
> source yourself and extend the general Node abstraction.

> **Security note:** Plugins currently run as trusted local code without sandbox isolation. Install
> only trusted sources. Stronger per-node LLM and workspace sandboxing remains on the Roadmap.

<a id="quick-start"></a>

## Quick start

### Desktop installers

Download from [GitHub Releases](https://github.com/alikon-art/DeterminFlow/releases/latest) or the
[website download page](https://determinflow.com/download). Installers include the runtime and the
interface; Python, Node.js, and Git are not required.

| Platform | Core | Full |
|---|---|---|
| Windows x64 | `DeterminFlow_<version>_x64-setup.exe` | `DeterminFlow_<version>_x64-full-setup.exe` |
| macOS Apple Silicon (M-series) | `DeterminFlow_<version>_aarch64.dmg` | `DeterminFlow_<version>_aarch64-full.dmg` |

v2 installers are available for these two platforms only. Core bundles no plugins. Full includes
`bishu-novel`, `public-api`, and `cli-agents`. Use the first-run guide to configure your own model API or
try the public model service.

The v2 interface ships only with these two official installers. Its source code is not public; see
[INTERFACE-TERMS.md](INTERFACE-TERMS.md#english) for its terms of use. The official installers are built by a
non-public process and cannot be built from the source in this repository. From v2 onward the source of the
desktop shell is not in this repository either; the v1.x shell source remains in the Git history.

The macOS app is ad-hoc signed and has not been notarized by Apple. Drag it into Applications.
If macOS blocks opening it, use **System Settings → Privacy & Security → Open Anyway** and confirm.
macOS updates currently require downloading and installing the new package manually.

Read [Upgrade from v1](#upgrade-from-v1) before upgrading from v1. When you upgrade from one v2 version to
another, the installer does not modify the data directory, which holds your user data, model configuration,
and installed plugins. **Full does not overwrite existing plugins.** Check for plugin updates in the app and
restart after updating. Official plugins support signed HTTPS downloads, with Git as a fallback.

### Run from source

Running from source starts only the local API and has **no interface**. It is meant for people who want to
read or modify Core, or develop Plugins. For everyday use, install the desktop app.

DeterminFlow requires Python 3.11 or later, and the SQLite bundled with that Python must meet one of the
following conditions. Otherwise DeterminFlow refuses to open its database:

- 3.51.3 or later;
- 3.50.7 or later in the 3.50 series;
- 3.44.6 or later in the 3.44 series.

The Python that comes with many systems does not qualify. We recommend using
[uv](https://docs.astral.sh/uv/) to install Python 3.11.16, which bundles SQLite 3.53.1. The 3.11.15
installed by an old uv bundles 3.50.4 and does not work.

Check your version with `uv --version` first; the CI of this repository uses uv 0.14.0. The download list of an
old uv does not include 3.11.16, and the install fails with `No download found`. Upgrade uv before continuing:
run `uv self update` if you installed it with the official script, otherwise use the package manager you
installed it with.

#### macOS / Linux

```bash
git clone https://github.com/alikon-art/DeterminFlow.git
cd DeterminFlow
uv python install 3.11.16
uv venv --managed-python --python 3.11.16
uv pip install -r requirements.lock
.venv/bin/python -c "import sqlite3; print(sqlite3.sqlite_version)"
cp .env.example .env
cp config/models_config.example.json config/models_config.json
.venv/bin/python run.py
```

#### Windows PowerShell

```powershell
git clone https://github.com/alikon-art/DeterminFlow.git
Set-Location DeterminFlow
uv python install 3.11.16
uv venv --managed-python --python 3.11.16
uv pip install -r requirements.lock
.\.venv\Scripts\python.exe -c "import sqlite3; print(sqlite3.sqlite_version)"
Copy-Item .env.example .env
Copy-Item config\models_config.example.json config\models_config.json
.\.venv\Scripts\python.exe run.py
```

The example configuration contains no model provider. Before starting, set `DEEPSEEK_API_KEY` in `.env`, then
replace `"providers": {}` in `config/models_config.json` with the content below; the model configuration reads the
key through `${DEEPSEEK_API_KEY}`. The service also starts without a provider, but cannot send messages.

```json
"providers": {
  "deepseek": {
    "name": "DeepSeek",
    "provider_type": "deepseek",
    "base_url": "https://api.deepseek.com",
    "api_key": "${DEEPSEEK_API_KEY}",
    "models": ["deepseek-v4-flash"]
  }
}
```

By default the service listens only on this computer, at `127.0.0.1:8020`. The backend API is
only for the interface shipped with the installers and for local plugins. It is not a stable contract for
external integration: no integration documentation is provided, and compatibility between versions is not
guaranteed.

New configuration uses the `DETERMINFLOW_*` prefix. Existing `AI_COMPANY_*` environment variables
and the `ai_company.extensions` entry-point group remain supported as compatibility aliases; the new
name wins when both are set. v2 supports only the single-process executor, turns session checkpoints on by
default, and stores data only in a local SQLite database.

#### Install plugins when running from source

Without the interface, install and enable plugins through the local API. This example uses `cli-agents`; start
the service first:

```bash
curl -X POST http://127.0.0.1:8020/api/plugins/install \
  -H 'Content-Type: application/json' \
  -d '{"plugin_id": "cli-agents", "source": "https://github.com/alikon-art/DeterminFlow-Plugins.git", "subdirectory": "plugins/cli-agents"}'
curl -X PUT http://127.0.0.1:8020/api/plugins/cli-agents/enabled \
  -H 'Content-Type: application/json' \
  -d '{"enabled": true}'
```

- A newly installed plugin is disabled; the second request enables it.
- Restart the service after both steps for them to take effect. The Python dependencies of the plugin are
  installed during that restart, which needs network access.
- To install a third-party plugin, also add `"acknowledge_risk": true` to the request to state that you
  understand the risk.

<a id="upgrade-from-v1"></a>

## Upgrade from v1

> [!WARNING]
> Upgrading from v1 to v2 may break your existing workspace. We recommend backing up first, fully
> uninstalling v1, and then installing v2. We do not provide compatibility handling for v1 data.

v1.x is no longer maintained: there will be no new v1.x releases and no further fixes, including security
fixes. To get fixes, upgrade to v2. v1.1.1 and earlier remain available under AGPL-3.0-only, and the published
installers, tags, and signatures stay unchanged.

v2 uses a new data directory, does not read v1 data, and starts from an empty state. The v1 desktop data is
stored in:

- Windows: `%LOCALAPPDATA%\io.determinflow.desktop`
- macOS: `~/Library/Application Support/io.determinflow.desktop`

When running from source, clone v2 into a new directory and do not reuse the `data/`, `config/`, or `.env`
from v1. The v1 `.env` selects the multi-process executor by default, which conflicts with the checkpoints
that v2 turns on by default, so startup is refused.

Changes in v2 compared with v1:

| Item | v2 |
|---|---|
| License | Changed to the Sustainable Use License 1.0; v1.1.1 and earlier remain under AGPL-3.0-only |
| Interface | Source no longer public; ships only with the desktop installers for Windows x64 and Apple silicon Macs |
| Ways to start | Docker startup is no longer available; server deployment is neither provided nor supported |
| Listening address | Listens only on this computer by default |
| Executor | Single process only; the multiple executors from v1 are no longer available |
| Session checkpoints | On by default; a turn that is interrupted partway can continue from its checkpoint |
| Database | SQLite only; for the required version, see [Run from source](#run-from-source) |
| CLI providers | New, see [CLI providers](#cli-providers) above |
| Removed features | Plugin middleware, plugin background processes, memory, persistent workspaces, task-level model configuration, and product assistant sessions |
| Plugins | Routes, tools, model providers, pages, and session runtimes still work; plugins that use a feature in the previous row cannot be used on v2 |

## Documentation

The documents are mainly in Chinese.

- [Documentation index](docs/README.md)
- [Resource marketplace and Skill installation and updates](docs/resource-marketplace.md)
- [Shared account profile](docs/core-account-profile.md)
- [Community Edition updates](docs/community-updates.md)
- [Architecture](docs/architecture.md)
- [Plugin Package specification](docs/plugin-packages.md)
- [Extension development guide](docs/extension-development.md)

## Development

```bash
uv pip install -r requirements-dev.lock
.venv/bin/python -m pytest -q -n 3 --dist=loadfile
```

This groups the tests as the CI of this repository does: three processes, with all tests of a file in the same
process. Run the tests inside a Git repository: get the source with `git clone`. The ZIP from GitHub has no
`.git`, and some tests fail there.

<a id="community"></a>

## Community and collaboration

We are not accepting external code contributions at the moment, only issue reports. See
[CONTRIBUTING.md](CONTRIBUTING.md).

| If you want to... | Start here |
|---|---|
| Report a bug or suggest a feature | [GitHub Issues](https://github.com/alikon-art/DeterminFlow/issues) |
| Discuss usage, Workflows, and Plugin development | Join the QQ or WeChat group below |
| Obtain a commercial license (build DeterminFlow into a product or service you offer to others) | [alikon.art@qq.com](mailto:alikon.art@qq.com?subject=DeterminFlow%20cooperation) |
| Request custom Workflow or Plugin development | WeChat `Reactive404` · [Email](mailto:alikon.art@qq.com?subject=DeterminFlow%20cooperation) |

### Join the group chat

<table>
  <tr>
    <th align="center">QQ group</th>
    <th align="center">WeChat group</th>
  </tr>
  <tr>
    <td align="center" valign="top"><a href="http://qm.qq.com/cgi-bin/qm/qr?_wv=1027&amp;k=kRVWN5s7xlG8nc_f5fjdrpmd6mucbZoj&amp;authKey=1Xv1LWqUNiW5YgKYPvO8v%2F52s7JxRANMJ17wKrJCQSROw3%2BKf0%2B3BEIxstgEkg%2FM&amp;noverify=0&amp;group_code=945515407"><img src="https://images.determinflow.com/community/qq-group.jpg" alt="NovelBuilt and DeterminFlow QQ group: 945515407" width="260"></a></td>
    <td align="center" valign="top"><img src="https://images.determinflow.com/community/wechat-group.jpg" alt="NovelBuilt and DeterminFlow WeChat group" width="260"></td>
  </tr>
  <tr>
    <td align="center"><a href="http://qm.qq.com/cgi-bin/qm/qr?_wv=1027&amp;k=kRVWN5s7xlG8nc_f5fjdrpmd6mucbZoj&amp;authKey=1Xv1LWqUNiW5YgKYPvO8v%2F52s7JxRANMJ17wKrJCQSROw3%2BKf0%2B3BEIxstgEkg%2FM&amp;noverify=0&amp;group_code=945515407">Group ID: <code>945515407</code></a></td>
    <td align="center">The fixed image URL is updated when the QR code expires</td>
  </tr>
</table>

### Community contributors

Thank you to the community members who helped improve DeterminFlow through code, reviews, design, and
suggestions.

<table>
  <tr>
    <td align="center" width="180">
      <a href="https://github.com/Deitykiki1208">
        <img src="https://github.com/Deitykiki1208.png?size=128" width="64" height="64" alt="@Deitykiki1208"><br>
        <code>@Deitykiki1208</code>
      </a>
    </td>
    <td>Design and implementation reference for the light theme (<a href="https://github.com/alikon-art/DeterminFlow/pull/8">PR #8</a>)</td>
  </tr>
  <tr>
    <td align="center" width="180">
      <a href="https://github.com/ZLaoliu">
        <img src="https://github.com/ZLaoliu.png?size=128" width="64" height="64" alt="@ZLaoliu"><br>
        <code>@ZLaoliu</code>
      </a>
    </td>
    <td>Diagnosis and implementation suggestions for session recovery, context compression, and Agent output retries (<a href="https://github.com/alikon-art/DeterminFlow/pull/9">PR #9</a>, <a href="https://github.com/alikon-art/DeterminFlow/pull/10">#10</a>, <a href="https://github.com/alikon-art/DeterminFlow/pull/12">#12</a>)</td>
  </tr>
</table>

## Roadmap

- Complete the remaining internal compatibility-name migration to DeterminFlow
- Add stronger per-node workspace and LLM execution sandboxes
- Add more reproducible production Workflow examples

## License

The DeterminFlow source code is publicly available. Starting with v2.0.0 it is licensed under the
[Sustainable Use License 1.0](LICENSE): personal use and internal use within a company are free; building
it into a product or service you offer to others requires a commercial license. Contact
[alikon.art@qq.com](mailto:alikon.art@qq.com?subject=DeterminFlow%20cooperation).
v1.1.1 and earlier remain available under AGPL-3.0-only and are no longer maintained; see
[Upgrade from v1](#upgrade-from-v1).

See [LICENSING.md](LICENSING.md) for which uses are free and which need a license, and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party components.

---

<p align="center">
  Created and maintained by alikon-art.<br>
  Built from the production workflow needs behind <a href="https://novelbuilt.com/">NovelBuilt</a>.
</p>
