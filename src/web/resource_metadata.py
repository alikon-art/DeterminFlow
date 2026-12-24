"""Attach response-only access metadata using the existing resource policies."""

from src.resources.policy import resource_access


def with_resource_access(items, policy, resource_type, section, id_field="id"):
    owners = {} if section == "groups" else dict(getattr(policy, "resource_owners", {}))
    config_policy = getattr(policy, "config_manager", policy)
    if config_policy is not None:
        owners.update(config_policy.owners(section, include_inactive=True))
    if isinstance(items, dict):
        return {item_id: {**item, **resource_access(owners.get(item_id), resource_type, section)}
                for item_id, item in items.items()}
    return [{**item, **resource_access(owners.get(item[id_field]), resource_type, section)}
            for item in items]


def agent_config_with_access(manager):
    config = manager.get_config()
    return {**config, "agents": with_resource_access(config.get("agents", {}), manager, "agents", "agents")}


def prompt_template_list(manager):
    names = manager.list_agent_types()
    owners = manager.owners("agents")
    return {"templates": names, "resource_access": {
        name: resource_access(owners[name], "prompts", "agents")["resource_access"]
        for name in names if name in owners
    }}


def prompt_access(manager, name):
    return resource_access(manager.owners("agents").get(name), "prompts", "agents")
