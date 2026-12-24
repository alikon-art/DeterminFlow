# DeterminFlow Design Notes

[PRODUCT.md](PRODUCT.md) defines purpose and personality. This file covers what plugin authors need so that
their pages and settings fit the DeterminFlow interface.

The interface itself ships only with the official desktop installers. Its source is not public and is not part
of this repository. Plugins extend it through the declarations below and cannot add compiled interface modules.

## Choose the lightest surface

1. **Settings schema.** Use `[settings]` in `extension.toml` for ordinary configuration. DeterminFlow renders
   the form, validates values and handles saving. See
   [the settings contract](docs/settings-extension-contract.md).
2. **Static page.** Use `[page]` only when a form is not enough, for example for a sign-in flow or a
   connection overview. See [the plugin package specification](docs/plugin-packages.md).
3. **Header status.** Use `[header_status]` for a short, live state that opens the plugin's page.

## Rules for plugin pages

- Design for the 960×660 settings-sized dialog. Leave about 60px at the top right for the close button that
  DeterminFlow draws.
- Follow the `?theme=dark` or `?theme=light` parameter and support both themes.
- Use relative asset URLs.
- Keep the page's title and sections inside the page. It is not added to the top-level navigation.
- Do not present planned or unavailable capabilities as done. Show the failure reason and the next valid action.
- Say explicitly when a change needs a restart to take effect.
- Do not rely on color alone. Keep keyboard focus visible, label every control, and respect reduced-motion
  preferences.
