"""API routes for schema registry endpoints."""

from fastapi import APIRouter
from schema_registry.registry import registry

router = APIRouter()


@router.get("/schemas/traces")
async def list_trace_schemas() -> list[dict[str, object]]:
    """List all registered trace schemas."""
    return [
        {
            "schema_id": schema.schema_id.value,
            "required_node_types": [node.value for node in schema.required_node_types],
            "forbidden_node_types": [node.value for node in schema.forbidden_node_types],
            "description": registry.get_trace_description(schema.schema_id),
        }
        for schema in registry.list_trace_schemas()
    ]


@router.get("/schemas/nodes")
async def list_node_types() -> list[dict[str, str]]:
    """List all registered node types."""
    return [{"node_type": node.value} for node in registry.list_node_types()]
