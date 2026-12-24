"""Compact inspection metadata derived from the formal JSON Schema."""

from langchain_core.utils.function_calling import convert_to_openai_tool


def provider_tool_schema(tool) -> dict:
    """Preserve optional action arguments when a tool explicitly opts out.

    Provider strict mode makes all object properties required. Multiplexed
    action tools can retain their actual optional fields by setting the trusted
    registration metadata below. This never changes local input validation.
    """
    strict = (getattr(tool, "metadata", None) or {}).get("provider_schema_strict") is not False
    return convert_to_openai_tool(tool, strict=strict)


def bind_agent_tools(llm, tools):
    if not tools:
        return llm
    if not any((getattr(tool, "metadata", None) or {}).get("provider_schema_strict") is False
               for tool in tools):
        return llm.bind_tools(tools, strict=True)
    # Do not pass one global strict flag: LangChain would override the per-tool
    # schema or reject mixed settings. Unmarked tools remain strict.
    return llm.bind_tools([provider_tool_schema(tool) for tool in tools])


def schema_type_label(schema: dict) -> str:
    variants = schema.get("anyOf") or schema.get("oneOf")
    if variants:
        return " | ".join(dict.fromkeys(schema_type_label(item) for item in variants))
    kind = schema.get("type")
    if isinstance(kind, list):
        return " | ".join(kind)
    if kind == "array":
        return f"array<{schema_type_label(schema.get('items', {}))}>"
    return kind or ("object" if "properties" in schema else "unknown")


def parameter_summary(schema: dict, required: bool) -> dict:
    summary = {
        "type": schema_type_label(schema),
        "description": schema.get("description", ""),
        "required": required,
    }
    # Retain the formal branches and constraints instead of flattening nullable
    # integers/arrays to string. Existing consumers can still use the type label.
    for key in ("anyOf", "oneOf", "items", "enum", "default", "minimum", "maximum",
                "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems"):
        if key in schema:
            summary[key] = schema[key]
    return summary
