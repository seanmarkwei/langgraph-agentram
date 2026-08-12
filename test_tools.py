"""Honest test for the AgentRAM LangChain memory tools against the LIVE API.

Run (in the same venv where langgraph-agentram is installed):
    export AGENTRAM_API_KEY=agentram_your_key_here
    python test_tools.py

Builds the four memory tools and invokes each one against the live AgentRAM API,
exactly as a LangChain agent would call them. No LLM key needed.

Every tool call spends 1 AgentRAM credit; this run uses about a dozen. Test data
lives under the 'toolstest' namespace and is cleaned up at the end.
"""

import os

from langgraph_agentram import AgentRAMStore, create_agentram_tools

API_KEY = os.environ.get("AGENTRAM_API_KEY")
if not API_KEY:
    raise SystemExit("Set AGENTRAM_API_KEY first: export AGENTRAM_API_KEY=agentram_...")

NS = ("toolstest",)
tools = create_agentram_tools(API_KEY, namespace=NS)
by_name = {t.name: t for t in tools}

print("=" * 60)
print("tool set")
print("=" * 60)
print("built:", list(by_name))
assert set(by_name) == {"save_memory", "recall_memory", "search_memory", "list_memories"}
for tool in tools:
    assert tool.description and len(tool.description) > 20, tool.name
    print(f"  {tool.name}  args={list(tool.args)}")
print("\ntool set looks right\n")

print("=" * 60)
print("live round-trip through the tools")
print("=" * 60)

print(by_name["save_memory"].invoke({"key": "pet", "value": "a dog named Biscuit"}))
print(by_name["save_memory"].invoke({"key": "city", "value": "Accra"}))

recalled = by_name["recall_memory"].invoke({"key": "pet"})
print("recall pet     ->", recalled)
assert recalled == "a dog named Biscuit", "recall did not round-trip"

missing = by_name["recall_memory"].invoke({"key": "does_not_exist"})
print("recall missing ->", missing)
assert "No memory" in missing

found = by_name["search_memory"].invoke({"query": "dog"})
print("search 'dog'   ->", found.replace("\n", " | "))
assert "pet" in found and "Biscuit" in found

listed = by_name["list_memories"].invoke({})
print("list           ->", listed.replace("\n", " | "))
assert "pet" in listed and "city" in listed

print("\nall tool round-trips passed\n")

print("cleaning up test data...")
store = AgentRAMStore(API_KEY)
store.delete(NS, "pet")
store.delete(NS, "city")
print("done. all tool tests passed.")
