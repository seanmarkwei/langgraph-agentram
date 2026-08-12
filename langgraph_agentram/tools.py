"""LangChain memory tools backed by AgentRAM.

These wrap AgentRAM as agent-callable tools, so any LangChain or LangGraph agent
can save and recall long-term memory by calling a tool. Where ``AgentRAMStore``
plugs into LangGraph's native store slot, these tools work in plain LangChain
too: pass them to ``create_agent`` or ``bind_tools`` like any other tool.

    from langgraph_agentram import create_agentram_tools

    tools = create_agentram_tools(api_key="agentram_your_key_here")
    agent = create_agent("claude-sonnet-4-6", tools=tools)

They are backed by the same store, so the same honest limits apply (text search,
not semantic; a value caps at 5,000 characters).
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from .store import DEFAULT_BASE_URL, AgentRAMError, AgentRAMStore

DEFAULT_NAMESPACE = ("memories",)


def _format_value(value: Any) -> str:
    """Render a stored value back to a plain string for the agent."""
    if isinstance(value, dict) and isinstance(value.get("value"), str):
        return value["value"]
    return json.dumps(value)


def create_agentram_tools(
    api_key: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    namespace: tuple[str, ...] = DEFAULT_NAMESPACE,
) -> list[BaseTool]:
    """Build AgentRAM-backed memory tools for a LangChain or LangGraph agent.

    Returns four tools: ``save_memory``, ``recall_memory``, ``search_memory``,
    and ``list_memories``. All share one AgentRAM account (your ``api_key``)
    under a single ``namespace``. Give separate agents separate namespaces to
    keep their memories apart.
    """
    store = AgentRAMStore(api_key, base_url=base_url)

    def save_memory(key: str, value: str) -> str:
        """Save a fact to long-term memory under a short key so it can be recalled in a later session. Use a stable, descriptive key such as "user_name" or "preferred_language"."""
        try:
            store.put(namespace, key, {"value": value})
            return f"Saved memory '{key}'."
        except (AgentRAMError, ValueError) as exc:
            return f"Could not save memory: {exc}"

    def recall_memory(key: str) -> str:
        """Recall a specific fact from long-term memory by its exact key. Returns the saved value, or a note that nothing is stored under that key."""
        try:
            item = store.get(namespace, key)
        except AgentRAMError as exc:
            return f"Could not read memory: {exc}"
        if item is None:
            return f"No memory is stored under the key '{key}'."
        return _format_value(item.value)

    def search_memory(query: str) -> str:
        """Search long-term memory for saved facts matching a query. Use this when you do not know the exact key. Returns matching key and value pairs."""
        try:
            hits = store.search(namespace, query=query)
        except AgentRAMError as exc:
            return f"Could not search memory: {exc}"
        if not hits:
            return f"No memories match '{query}'."
        return "\n".join(f"{hit.key}: {_format_value(hit.value)}" for hit in hits)

    def list_memories() -> str:
        """List everything currently in long-term memory. Use this to see what has already been saved. Returns all key and value pairs."""
        try:
            hits = store.search(namespace)
        except AgentRAMError as exc:
            return f"Could not list memory: {exc}"
        if not hits:
            return "Long-term memory is empty."
        return "\n".join(f"{hit.key}: {_format_value(hit.value)}" for hit in hits)

    return [
        StructuredTool.from_function(
            func=save_memory, name="save_memory", description=save_memory.__doc__
        ),
        StructuredTool.from_function(
            func=recall_memory, name="recall_memory", description=recall_memory.__doc__
        ),
        StructuredTool.from_function(
            func=search_memory, name="search_memory", description=search_memory.__doc__
        ),
        StructuredTool.from_function(
            func=list_memories, name="list_memories", description=list_memories.__doc__
        ),
    ]
