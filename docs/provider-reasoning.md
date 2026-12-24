# Provider family reasoning controls

Core selects a model family through the existing `provider_type`, including a
model's `models_config` override within a shared Provider. The family declaration
in `src/core/provider_adapters.py` owns `reasoning_control.field`, canonical
`options`, and compatibility `aliases`. No model-version capability matrix is
maintained. These declarations describe the current main model generation, not
every historical model in the family.

| Family | Upstream effort field | Canonical options | Thinking switch |
| --- | --- | --- | --- |
| DeepSeek | `reasoning_effort` | `low`, `high`, `max` | `thinking.type`: `enabled` / `disabled` |
| MiMo | None | None | `thinking.type`: `enabled` / `disabled` |
| Qwen | `reasoning_effort` | `low`, `medium`, `xhigh` | `enable_thinking`: `true` / `false` |
| GLM | `reasoning_effort` | `low`, `high`, `max` | None in this family profile |
| MiniMax | None | None | `thinking.type`: `adaptive` / `disabled` |
| Kimi | `reasoning_effort` | `low`, `high`, `max` | None in this family profile |
| OpenAI | `reasoning.effort` (Responses) | `low`, `medium`, `high`, `xhigh` | Existing adapter behavior |
| Anthropic | `output_config.effort` | `low`, `medium`, `high`, `xhigh`, `max` | Existing adaptive / budget behavior |

The SDK mapping remains in the adapter. Chat Completions fields are placed in
`extra_body` and serialized at the top level; native OpenAI and Anthropic clients
retain their protocol mappings. Unsupported inherited fields do not leak into
toggle-only or generic compatible adapters. Invalid efforts on effort-capable
adapters fail locally when effort control is active.

`GET /api/models/all` and Provider capabilities expose the declaration. The
existing `reasoning_efforts` and parameter-schema options are derived from it.
Menus read the selected model's capability, not its parent Provider's default
type. Aliases normalize to canonical values and never add menu entries.

All effort options use English raw values, including in parameter editors.
`Default` in the conversation menu removes the session/Main effort override and
inherits Core defaults; it is not an upstream value. Switching models retains an
effort only when the target family accepts it (including declared aliases).
Families without effort control have no effort menu or composer effort label.

Qwen effort and token budget are mutually exclusive. Existing configurations
containing a budget continue to send only that budget, even when an inherited
effort exists. Selecting an effort clears the budget with explicit `null`, which
also overrides a global budget. The parameter editor clears the other control
when editing either value. Anthropic continues to support effort and budget
together.

## Control-plane validation and parameter probes

`POST /api/model-providers/models/validate` accepts `{model, model_params}`.
It checks configured model membership, declared fields, types, bounds, aliases,
and adapter constraints, then returns `{model, provider_type, model_params,
fingerprint}`. It constructs no LLM client and sends no upstream request.
Normalized overrides preserve explicit `false`, zero and nullable values;
`reasoning_effort: null` means inheritance. Legacy Qwen budget mode takes
precedence over a coexisting effort. Explicit effort clears an inherited budget.

The fingerprint covers the model, resolved family, endpoint, canonical overrides
and effective request mapping, including inherited defaults. It exposes no
credentials or URL. Mapping uses the same `_merge_params` path as inference.
Consumers must persist the returned overrides rather than maintaining their own
provider mapping or treating the fingerprint as authorization by itself.

`POST /api/model-providers/models/probe` optionally accepts `model_params`.
Omitting it retains the existing minimal connectivity probe. Passing a dict,
including `{}`, validates and probes that configuration, returns its fingerprint,
and rejects configuration changes during the call. It uses a short JSON prompt,
the Provider's configured output limit, a 30-second timeout and no retries; it
does not force thinking off, downgrade effort or impose the legacy 32-token cap.
This is a real inference request, unlike static validation. A successful probe
confirms a nonempty final response to this request, not a model-version capability
matrix or streaming-timeout behavior.

Official references checked 2026-09-22:

- [DeepSeek thinking mode](https://api-docs.deepseek.com/guides/thinking_mode/)
- [MiMo Chat Completions](https://mimo.mi.com/docs/en-US/api/chat/openai-api)
- [Qwen Chat Completions](https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions)
- [GLM Chat Completion](https://docs.z.ai/api-reference/llm/chat-completion)
- [MiniMax OpenAI SDK](https://platform.minimax.io/docs/api-reference/text-openai-api)
- [Kimi reasoning effort](https://platform.kimi.ai/docs/guide/use-reasoning-effort)
