# Settings extension contract

Core owns the settings category catalog. Plugins register categories through the existing `[settings]` TOML
table. Core does not import plugin packages or hard-code plugin ids.

## Settings sections

`GET /api/settings/sections` returns `{ "sections": SettingsSection[] }`.

Each descriptor has:

| Field | Type | Notes |
|---|---|---|
| `id` | string | Core id, or `plugin:<plugin_id>:<section_id>` |
| `title` | string | Display title |
| `owner` | string | `"core"` or the plugin id |
| `kind` | string | `"core"` or `"plugin"` |
| `order` | integer | Sort key |
| `description` | string | Short explanation |
| `plugin_id` | string | Plugin descriptors only |

Core ids are fixed: `appearance`, `desktop`, `models`, `agent`, `roundtable`,
`coding`, `compression`, `storage`, `system`. The interface renders those itself. Plugin descriptors do not supply URLs or components.

Any installed plugin that declares `settings.schema` is registered, including
disabled, failed, or degraded plugins, so config remains editable. Descriptor
ids are prefixed and must not collide with Core ids. Plugins keep using the
existing `/api/plugins` list and config APIs for schema-backed fields.

## Plugin `[settings]` metadata

Existing `schema` remains required to register a category. Optional fields:

```toml
[settings]
schema = "settings.schema.json"
title = "Example"
description = "Connection and retrieval parameters"
section_id = "connection"
order = 90
```

Defaults: `title` from plugin name, `description` from plugin description,
`section_id` `"settings"`, `order` `100`. `section_id` is a local kebab-case
id. The public descriptor id is always `plugin:<plugin_id>:<section_id>`.

## Deprecated fields

Plugin schemas may mark legacy fields `deprecated: true`. They remain validated and preserved for migration but are omitted from the settings editor. Unknown fields are still rejected.
