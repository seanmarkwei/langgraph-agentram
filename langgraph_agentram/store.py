"""AgentRAM-backed LangGraph BaseStore.

Gives LangGraph agents cross-thread long-term memory backed by AgentRAM
(https://agentram.dev), a hosted key-value memory API. No vector database and
no embedding pipeline: memories are stored as JSON under a namespace and key,
exactly the shape LangGraph's store expects.

The adapter implements ``batch`` / ``abatch``; LangGraph builds ``get`` /
``put`` / ``search`` / ``delete`` on top of those, so all the usual store
methods work.

Mapping to AgentRAM:
  - namespace tuple  -> AgentRAM agent_id, joined with "/" (max 100 chars)
  - key              -> AgentRAM key
  - value (a dict)   -> JSON-encoded into AgentRAM's value string (max 5000 chars)

Known limits (documented, not silent):
  - ``list_namespaces`` is unsupported. AgentRAM has no endpoint to enumerate
    namespaces, so this raises NotImplementedError rather than returning a
    wrong or partial answer.
  - ``search`` treats ``namespace_prefix`` as a full namespace (one agent_id).
    It does not walk nested sub-namespaces, for the same enumeration reason.
  - ``search`` is lexical (AgentRAM text match), not semantic. ``score`` is
    always None. This is intentional: the whole point is memory without a
    vector database.
  - Per-item TTL from PutOp is not mapped in this version.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Iterable

from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)

DEFAULT_BASE_URL = "https://api.agentram.dev"
_MAX_AGENT_ID = 100
_MAX_VALUE = 5000


class AgentRAMError(RuntimeError):
    """Raised when the AgentRAM API returns a non-success response."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"AgentRAM API error ({status}): {message}")
        self.status = status


class AgentRAMStore(BaseStore):
    """A LangGraph BaseStore backed by the AgentRAM memory API.

    Example:
        store = AgentRAMStore(api_key="agentram_...")
        store.put(("memories", "user-1"), "language", {"value": "French"})
        item = store.get(("memories", "user-1"), "language")
        print(item.value)  # {"value": "French"}
    """

    supports_ttl = False

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required (your AgentRAM key, starts with 'agentram_')")
        self._api_key = api_key
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    # ------------------------------------------------------------------ HTTP

    def _request(self, method: str, path: str, *, params=None, body=None):
        url = self._base + path
        if params:
            clean = {k: v for k, v in params.items() if v is not None}
            if clean:
                url += "?" + urllib.parse.urlencode(clean)
        data = None
        headers = {"x-api-key": self._api_key, "Accept": "application/json"}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = {}
            return exc.code, payload

    def _call(self, method: str, path: str, *, params=None, body=None, ok_404=False):
        status, payload = self._request(method, path, params=params, body=body)
        if status == 404 and ok_404:
            return None
        if not 200 <= status < 300:
            err = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(err, dict):
                msg = err.get("message")
            else:
                msg = err
            if not msg and isinstance(payload, dict):
                msg = payload.get("message")
            raise AgentRAMError(status, msg or f"HTTP {status}")
        return payload

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _ns_to_agent(namespace: tuple[str, ...]) -> str:
        if not namespace:
            raise ValueError("namespace must be a non-empty tuple")
        agent = "/".join(str(part) for part in namespace)
        if len(agent) > _MAX_AGENT_ID:
            raise ValueError(
                f"namespace maps to an agent_id of {len(agent)} chars; AgentRAM caps "
                f"agent_id at {_MAX_AGENT_ID}. Use a shorter namespace: {agent!r}"
            )
        return agent

    @staticmethod
    def _encode_value(value: dict[str, Any]) -> str:
        encoded = json.dumps(value, separators=(",", ":"))
        if len(encoded) > _MAX_VALUE:
            raise ValueError(
                f"encoded value is {len(encoded)} chars; AgentRAM caps a value at "
                f"{_MAX_VALUE}. Store a smaller object or split it across keys."
            )
        return encoded

    @staticmethod
    def _decode_value(raw: Any) -> dict[str, Any]:
        if not isinstance(raw, str):
            return {"value": raw}
        try:
            decoded = json.loads(raw)
        except (ValueError, TypeError):
            return {"value": raw}
        return decoded if isinstance(decoded, dict) else {"value": decoded}

    @staticmethod
    def _parse_dt(value: Any) -> datetime:
        if isinstance(value, str) and value:
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                pass
        return datetime.now(timezone.utc)

    @staticmethod
    def _matches(value: dict[str, Any], filt: dict[str, Any]) -> bool:
        for field, cond in filt.items():
            actual = value.get(field)
            if isinstance(cond, dict):
                if "$eq" in cond:
                    if actual != cond["$eq"]:
                        return False
                else:
                    raise NotImplementedError(
                        "AgentRAMStore search filter supports only equality or "
                        f"{{'$eq': ...}}; got {cond!r}"
                    )
            elif actual != cond:
                return False
        return True

    # ------------------------------------------------------------ operations

    def _do_get(self, namespace: tuple[str, ...], key: str):
        payload = self._call(
            "GET", "/memory",
            params={"agent_id": self._ns_to_agent(namespace), "key": key},
            ok_404=True,
        )
        if payload is None:
            return None
        data = payload.get("data") or {}
        if "value" not in data:
            return None
        moment = self._parse_dt(data.get("created_at"))
        return Item(
            namespace=tuple(namespace),
            key=key,
            value=self._decode_value(data.get("value")),
            created_at=moment,
            updated_at=moment,
        )

    def _do_put(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None:
        self._call(
            "POST", "/memory",
            body={
                "agent_id": self._ns_to_agent(namespace),
                "key": key,
                "value": self._encode_value(value),
            },
        )

    def _do_delete(self, namespace: tuple[str, ...], key: str) -> None:
        self._call(
            "DELETE", "/memory",
            body={"agent_id": self._ns_to_agent(namespace), "key": key},
            ok_404=True,
        )

    def _do_search(self, namespace_prefix, query, filt, limit, offset):
        agent = self._ns_to_agent(namespace_prefix)
        limit = 10 if limit is None else limit
        offset = 0 if offset is None else offset
        if query:
            payload = self._call("GET", "/memory/search", params={"agent_id": agent, "q": query})
        else:
            payload = self._call(
                "GET", "/memories",
                params={"agent_id": agent, "limit": min(200, offset + limit)},
            )
        rows = payload.get("data") or []
        if not isinstance(rows, list):
            rows = []
        results: list[SearchItem] = []
        for row in rows:
            value = self._decode_value(row.get("value"))
            if filt and not self._matches(value, filt):
                continue
            moment = self._parse_dt(row.get("created_at"))
            results.append(
                SearchItem(
                    namespace=tuple(namespace_prefix),
                    key=row.get("key"),
                    value=value,
                    created_at=moment,
                    updated_at=moment,
                    score=None,
                )
            )
        return results[offset:offset + limit]

    # ----------------------------------------------------------------- batch

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        results: list[Result] = []
        for op in ops:
            if isinstance(op, GetOp):
                results.append(self._do_get(op.namespace, op.key))
            elif isinstance(op, PutOp):
                if op.value is None:
                    self._do_delete(op.namespace, op.key)
                else:
                    self._do_put(op.namespace, op.key, op.value)
                results.append(None)
            elif isinstance(op, SearchOp):
                results.append(
                    self._do_search(op.namespace_prefix, op.query, op.filter, op.limit, op.offset)
                )
            elif isinstance(op, ListNamespacesOp):
                raise NotImplementedError(
                    "AgentRAMStore does not support list_namespaces: the AgentRAM API "
                    "has no endpoint to enumerate namespaces. Track them in your app instead."
                )
            else:
                raise NotImplementedError(
                    f"AgentRAMStore does not support operation {type(op).__name__}"
                )
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return await asyncio.to_thread(self.batch, list(ops))
