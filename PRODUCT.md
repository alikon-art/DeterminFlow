# Product

## Register

product

## Users

DeterminFlow Community Edition serves individuals who work with agents day to day on their own computer and turn work worth repeating into reliable AI workflows and reusable resources. They work in a dense desktop application and expect state, ownership, recovery, and next actions to be obvious without reading internal implementation details.

## Product Purpose

DeterminFlow Community Edition is an agent framework that is free for personal use. It turns probabilistic model behavior into workflows with explicit control flow, validation, recovery, and auditability. Its product interface should help users create and operate workflows, manage trusted local resources, and participate in the community marketplace without confusing local runtime state with website-hosted publishing state.

The Community Edition is licensed for personal use and for internal use within a company or other organization. Using it as the engine of a product or service offered to others requires a commercial license: do your own development and obtain a license, or purchase one. The Community Edition does not provide API integration, and does not provide or support server deployment. See [LICENSING.md](LICENSING.md).

## Information Architecture

The app is organized by a left rail of areas: Sessions (the default), Automations, Workflows,
Roundtable, Library (agents, skills, rules, tools) and Marketplace, with Settings and the
account at the bottom. Each agent owns a prompt of the same name, edited on the agent's 提示词
tab; the two prompts that belong to no agent (user-message injection, CLI sessions) live in
Settings › 提示词. Each area has a second column for its list or type
navigation. Library areas follow type › list › editor.

The interface ships only with the official desktop installers and its source is not public. Rules
for pages supplied by plugins are in [DESIGN.md](DESIGN.md).

## Brand Personality

Precise, calm, capable. The product should feel like a mature developer tool: compact enough for daily work, clear under failure, and confident without decorative spectacle.

## Anti-references

- Generic SaaS dashboards that wrap every fact in an identical card.
- Interfaces that expose schemas, database or runtime terminology instead of user decisions.
- Decorative gradients, glass effects, oversized metrics, or motion that delays work.
- Marketplace pages that treat a submission receipt as the resource's complete management surface.
- Controls that imply immediate behavior when the underlying operation is staged, reviewed, or restart-dependent.

## Design Principles

1. Make the managed object and its lifecycle explicit.
2. Keep authoritative state and the next valid action adjacent.
3. Preserve failure reasons, recovery paths, and irreversible consequences at the decision point.
4. Prefer familiar developer-tool patterns and progressive disclosure over explanatory copy.
5. Never present planned or remote capabilities as locally completed facts.

## Accessibility & Inclusion

Target WCAG 2.1 AA for contrast, keyboard access, focus visibility, labels, and status announcements. Do not rely on color alone. Respect reduced-motion preferences and keep primary workflows usable at narrow window widths.
