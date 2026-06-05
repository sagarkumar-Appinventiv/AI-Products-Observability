"""Schema registry — singleton for accessing all schema definitions."""

from typing import Optional

from schema_registry.node_schemas import NodeType
from schema_registry.trace_schemas import (
    TraceSchemaId,
    TraceSchemaDefinition,
    TRACE_SCHEMA_DEFINITIONS,
    TRACE_SCHEMA_DESCRIPTIONS,
)


class SchemaRegistry:
    """
    Central registry for accessing node and trace schema definitions.
    
    This class provides methods to query all canonical schema information.
    It has zero external dependencies (no DB, no Groq, no LangSmith).
    """

    def __init__(self):
        """Initialize the registry with all schema definitions."""
        self._node_types = list(NodeType)
        self._trace_schemas = TRACE_SCHEMA_DEFINITIONS
        self._trace_descriptions = TRACE_SCHEMA_DESCRIPTIONS

    def get_node_schema(self, node_type: NodeType) -> dict:
        """
        Get the schema definition for a node type.

        Args:
            node_type: The NodeType to query.

        Returns:
            Dictionary with node type metadata (minimal - just enum info for now).
        """
        return {"node_type": node_type, "value": node_type.value}

    def get_trace_schema(self, schema_id: TraceSchemaId) -> Optional[TraceSchemaDefinition]:
        """
        Get the detailed definition of a trace schema.

        Args:
            schema_id: The TraceSchemaId to query.

        Returns:
            TraceSchemaDefinition if found, None otherwise.
        """
        return self._trace_schemas.get(schema_id)

    def list_trace_schemas(self) -> list[TraceSchemaDefinition]:
        """
        List all trace schema definitions.

        Returns:
            List of TraceSchemaDefinition objects.
        """
        return list(self._trace_schemas.values())

    def list_node_types(self) -> list[NodeType]:
        """
        List all node types.

        Returns:
            List of all NodeType enum values.
        """
        return self._node_types

    def get_trace_description(self, schema_id: TraceSchemaId) -> Optional[str]:
        """
        Get the human-readable description of a trace schema for analysis prompts.

        Args:
            schema_id: The TraceSchemaId to query.

        Returns:
            Description string if found, None otherwise.
        """
        return self._trace_descriptions.get(schema_id)

    def node_type_exists(self, node_type: NodeType) -> bool:
        """Check if a node type exists in the registry."""
        return node_type in self._node_types

    def trace_schema_exists(self, schema_id: TraceSchemaId) -> bool:
        """Check if a trace schema exists in the registry."""
        return schema_id in self._trace_schemas


# ── Singleton Instance ──

registry = SchemaRegistry()
