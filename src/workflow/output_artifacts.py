"""Opt-in lifecycle for an Agent's output file at the start of an attempt."""
from pathlib import Path

from .variable_resolution import resolve_placeholders, resolve_workspace_file_path

OUTPUT_CLEANUP_ERROR_PREFIX = "[output_cleanup_failed]"


def _reject_output_symlinks(shared_ws: str, target: str) -> None:
    workspace = Path(shared_ws).absolute()
    requested = Path(target)
    if ".." in requested.parts:
        raise ValueError("Output cleanup rejects parent traversal")
    if requested.is_absolute():
        if requested.is_relative_to(workspace):
            relative = requested.relative_to(workspace)
        else:
            relative = requested.relative_to(workspace.resolve())
    else:
        relative = requested
    # The configured workspace may itself be an alias. Below its trusted root,
    # inspect every original component before resolve() can hide a symlink.
    current = workspace.resolve()
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Output cleanup rejects symbolic links")


async def clear_output_before_attempt(node_def, values: dict, shared_ws: str, variables=None) -> None:
    if (node_def.node_params or {}).get("clear_output_before_attempt") is not True:
        return
    if not node_def.save_output_to_file or not node_def.output_file_path:
        raise ValueError("clear_output_before_attempt requires an output file")
    # Resolve path declarations, never file bodies. Cleanup must also happen
    # when reading a required prompt file or starting the session later fails.
    path_values = dict(values)
    for variable in variables or []:
        kind = variable.get("type") if isinstance(variable, dict) else variable.type
        key = variable.get("key") if isinstance(variable, dict) else variable.key
        if kind == "file" and key in path_values:
            # Reading a file to discover the output path is not safe at this
            # lifecycle boundary. In particular, never delete its source path.
            path_values[key] = "{{file content unavailable in output path}}"
    target = await resolve_placeholders(node_def.output_file_path, path_values)
    if not target.strip() or "{{" in target:
        raise ValueError("Output cleanup path is empty or unresolved")
    path = resolve_workspace_file_path(shared_ws, target)
    _reject_output_symlinks(shared_ws, target)
    path.unlink(missing_ok=True)
