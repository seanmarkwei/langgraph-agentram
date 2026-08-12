"""Honest test for AgentRAMStore against the LIVE AgentRAM API.

Run:
    pip install -e .            # installs langgraph-agentram + langgraph
    export AGENTRAM_API_KEY=agentram_your_key_here
    python test_agent.py

Part 1 exercises the store directly (put / get / search / delete).
Part 2 wires the store into a real LangGraph graph and proves a node can
recall what an earlier node stored, all through AgentRAM. No LLM key needed.

Every store call spends 1 AgentRAM credit. This run uses roughly a dozen.
Test data lives under the 'lgtest' namespace and is cleaned up at the end.
"""

import os
from typing import TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.store.base import BaseStore

from langgraph_agentram import AgentRAMStore

API_KEY = os.environ.get("AGENTRAM_API_KEY")
if not API_KEY:
    raise SystemExit("Set AGENTRAM_API_KEY first: export AGENTRAM_API_KEY=agentram_...")

store = AgentRAMStore(API_KEY)
NS = ("lgtest", "user-01")  # note: LangGraph reserves 'langgraph' as a root label, so we avoid it

print("=" * 60)
print("PART 1  direct store exercise")
print("=" * 60)

print("put   color = blue")
store.put(NS, "color", {"value": "blue"})

item = store.get(NS, "color")
print("get   color ->", item.value, "| created_at:", item.created_at)
assert item is not None and item.value == {"value": "blue"}, "get did not round-trip"

print("put   food = jollof")
store.put(NS, "food", {"value": "jollof"})

listed = store.search(NS)
print("list  ->", [(i.key, i.value) for i in listed])
assert {i.key for i in listed} >= {"color", "food"}, "list missing keys"

found = store.search(NS, query="blue")
print("search q='blue' ->", [(i.key, i.value) for i in found])
assert any(i.key == "color" for i in found), "text search did not find the value"

print("delete color")
store.delete(NS, "color")
gone = store.get(NS, "color")
print("get   color after delete ->", gone)
assert gone is None, "delete did not remove the item"

print("\nPART 1 PASSED\n")

print("=" * 60)
print("PART 2  LangGraph graph reads/writes through AgentRAM (no LLM)")
print("=" * 60)


class State(TypedDict):
    user: str
    recalled: str


def remember(state: State, *, store: BaseStore) -> dict:
    store.put(("lgtest", state["user"]), "language", {"value": "French"})
    return {}


def recall(state: State, *, store: BaseStore) -> dict:
    item = store.get(("lgtest", state["user"]), "language")
    return {"recalled": item.value["value"] if item else "MISSING"}


graph = StateGraph(State)
graph.add_node("remember", remember)
graph.add_node("recall", recall)
graph.add_edge(START, "remember")
graph.add_edge("remember", "recall")
graph.add_edge("recall", END)
app = graph.compile(store=store)

result = app.invoke({"user": "u1", "recalled": ""})
print("graph result ->", result)
assert result["recalled"] == "French", "graph did not recall through AgentRAM"

print("\nPART 2 PASSED\n")

print("cleaning up test data...")
store.delete(NS, "food")
store.delete(("lgtest", "u1"), "language")
print("done. all tests passed.")
