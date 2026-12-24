"""Resource write contracts without importing the extension Host or runtime config."""

from __future__ import annotations

AGENT_MODEL_FIELDS = frozenset({"model", "model_params"})


def editable_plugin_fields(resource_type: str, section: str) -> frozenset[str]:
    return AGENT_MODEL_FIELDS if resource_type == "agents" and section == "agents" else frozenset()


def resource_access(owner: str | None, resource_type: str, section: str) -> dict:
    """Response-only policy metadata; never persisted in resource definitions."""
    if not owner:
        return {}
    return {"resource_access": {
        "owner": owner,
        "editable_fields": sorted(editable_plugin_fields(resource_type, section)),
    }}


class ResourceReadOnlyError(PermissionError):
    """A caller tried to change a resource owned by an installed plugin."""

    def __init__(self, resource_type, section, item_id, owner, fields, operation="update"):
        super().__init__("插件资源只读；请修改插件并发布，Agent 仅允许修改 model 和 model_params。")
        self.detail = {
            "code": "extension_resource_read_only",
            "message": str(self),
            "resource_type": resource_type,
            "section": section,
            "resource_id": item_id,
            "resource_owner": owner,
            "fields": sorted(fields),
            "operation": operation,
        }


class ResourceWritePolicy:
    """Shared pre-mutation check for managers, including bundle-only items."""

    def owners(self, section: str, *, include_inactive: bool = True) -> dict[str, str]:
        """Use the same layered and bundle ownership as the write guard."""
        owners = {} if section == "groups" else dict(getattr(self, "resource_owners", {}))
        store = self._config_store
        if store is not None:
            owners.update(store.owners(section, include_inactive=include_inactive))
        return owners

    def assert_writable(self, section, item_id, fields=(), *, operation="update"):
        store = self._config_store
        if store is not None:
            store.assert_writable(section, item_id, fields, operation=operation)
        if section != "groups":
            owner = getattr(self, "resource_owners", {}).get(item_id)
            if owner:
                raise ResourceReadOnlyError(
                    self.resource_type, section, item_id, owner, fields, operation,
                )

    def plugin_item_ids(self) -> set[str]:
        ids = set(getattr(self, "resource_owners", {}))
        if self._config_store is not None:
            for section in (self.resource_type, f"{self.resource_type[:-1]}_configs"):
                ids.update(self._config_store.owners(section, include_inactive=True))
        return ids
