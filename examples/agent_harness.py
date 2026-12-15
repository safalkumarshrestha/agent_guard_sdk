import asyncio
import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Protocol
from pydantic import BaseModel, ValidationError


class PayloadData(BaseModel):
    role: str | None = None
    permissions: list[str] | None = None
    billing_tier: str | None = None
    notes: str | None = None

    def non_empty_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class ToolPlan(BaseModel):
    action: Literal["fetch_metrics", "update_record"]
    record_id: str
    payload: PayloadData = PayloadData()
    requires_approval: bool


SemanticValidator = Callable[[ToolPlan, str], str | None]


class StateStore(Protocol):
    def get_cache(self, key: str) -> dict[str, Any] | None: ...
    def set_cache(self, key: str, value: dict[str, Any], ttl_seconds: int = 300) -> None: ...
    def has_executed(self, idem_key: str) -> bool: ...
    def mark_executed(self, idem_key: str) -> None: ...


class SQLiteStateStore:
    """Single-node persistent store with TTL cache expiration."""

    def __init__(self, db_path: str = "agent_state.db") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS tool_cache "
            "(key TEXT PRIMARY KEY, value TEXT NOT NULL, expires_at REAL NOT NULL)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS executed_keys (idem_key TEXT PRIMARY KEY)"
        )
        self.conn.commit()

    def get_cache(self, key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT value, expires_at FROM tool_cache WHERE key = ?", (key,)
        ).fetchone()
        if not row:
            return None
        value_json, expires_at = row
        if time.time() > expires_at:
            self.conn.execute("DELETE FROM tool_cache WHERE key = ?", (key,))
            self.conn.commit()
            return None
        return json.loads(value_json)

    def set_cache(self, key: str, value: dict[str, Any], ttl_seconds: int = 300) -> None:
        expires_at = time.time() + ttl_seconds
        self.conn.execute(
            "INSERT OR REPLACE INTO tool_cache (key, value, expires_at) VALUES (?, ?, ?)",
            (key, json.dumps(value), expires_at),
        )
        self.conn.commit()

    def has_executed(self, idem_key: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM executed_keys WHERE idem_key = ?", (idem_key,)
        ).fetchone()
        return row is not None

    def mark_executed(self, idem_key: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO executed_keys (idem_key) VALUES (?)",
            (idem_key,),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


class RedisStateStore:
    """Multi-worker persistent store (requires `pip install redis`)."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        import redis  # type: ignore[import-not-found]
        self.client = redis.from_url(redis_url, decode_responses=True)

    def get_cache(self, key: str) -> dict[str, Any] | None:
        raw = self.client.get(f"cache:{key}")
        return json.loads(raw) if raw else None

    def set_cache(self, key: str, value: dict[str, Any], ttl_seconds: int = 300) -> None:
        self.client.setex(f"cache:{key}", ttl_seconds, json.dumps(value))

    def has_executed(self, idem_key: str) -> bool:
        return bool(self.client.exists(f"idem:{idem_key}"))

    def mark_executed(self, idem_key: str) -> None:
        self.client.set(f"idem:{idem_key}", "1")


@dataclass
class HarnessMetrics:
    plans_attempted: int = 0
    schema_retries: int = 0
    semantic_retries: int = 0
    timeouts: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    writes_committed: int = 0
    writes_skipped_duplicate: int = 0
    total_latency_ms: float = 0.0

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total else 0.0


class AgentHarness:
    def __init__(
        self,
        store: StateStore | None = None,
        validators: list[SemanticValidator] | None = None,
        llm_timeout_s: float = 15.0,
        tool_timeout_s: float = 10.0,
        cache_ttl_s: int = 300,
    ) -> None:
        self.store: StateStore = store or SQLiteStateStore(":memory:")
        self.validators: list[SemanticValidator] = validators or []
        self.llm_timeout_s = llm_timeout_s
        self.tool_timeout_s = tool_timeout_s
        self.cache_ttl_s = cache_ttl_s
        self.metrics = HarnessMetrics()

    async def run_cached_tool(
        self,
        name: str,
        args: dict[str, Any],
        fn: Callable[..., Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        key = hashlib.sha256(f"{name}:{sorted(args.items())}".encode()).hexdigest()
        cached = self.store.get_cache(key)
        if cached is not None:
            self.metrics.cache_hits += 1
            return cached
        self.metrics.cache_misses += 1
        result = await asyncio.wait_for(fn(**args), timeout=self.tool_timeout_s)
        self.store.set_cache(key, result, ttl_seconds=self.cache_ttl_s)
        return result

    async def plan_with_guard(
        self,
        llm_call: Callable[[str], Awaitable[str]],
        prompt: str,
        max_retries: int = 2,
    ) -> ToolPlan:
        self.metrics.plans_attempted += 1
        start = time.perf_counter()
        error_feedback = ""
        try:
            for _ in range(max_retries + 1):
                try:
                    raw_json = await asyncio.wait_for(
                        llm_call(prompt + error_feedback),
                        timeout=self.llm_timeout_s,
                    )
                except TimeoutError:
                    self.metrics.timeouts += 1
                    error_feedback = "\nPrevious call timed out; respond concisely."
                    continue

                try:
                    plan = ToolPlan.model_validate_json(raw_json)
                except ValidationError as exc:
                    self.metrics.schema_retries += 1
                    error_feedback = f"\nFix schema error:\n{exc}"
                    continue

                semantic_errors = [err for v in self.validators if (err := v(plan, prompt))]
                if semantic_errors:
                    self.metrics.semantic_retries += 1
                    error_feedback = "\nFix semantic error:\n" + "\n".join(semantic_errors)
                    continue

                return plan
            raise RuntimeError("Agent exceeded retry budget; escalating to fallback.")
        finally:
            self.metrics.total_latency_ms += (time.perf_counter() - start) * 1000

    async def execute_plan(
        self,
        plan: ToolPlan,
        read_fn: Callable[..., Awaitable[dict[str, Any]]],
        write_fn: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        if plan.action == "fetch_metrics":
            data, history = await asyncio.gather(
                self.run_cached_tool("read", {"id": plan.record_id}, read_fn),
                self.run_cached_tool("history", {"id": plan.record_id}, read_fn),
            )
            return {"data": data, "history": history}

        payload_dict = plan.payload.non_empty_dict()
        if plan.requires_approval:
            return {"status": "awaiting_human_approval", "diff": payload_dict}

        idem_key = f"{plan.action}:{plan.record_id}"
        if self.store.has_executed(idem_key):
            self.metrics.writes_skipped_duplicate += 1
            return {"status": "skipped_duplicate", "key": idem_key}

        result = await asyncio.wait_for(
            write_fn(plan.record_id, payload_dict),
            timeout=self.tool_timeout_s,
        )
        self.store.mark_executed(idem_key)
        self.metrics.writes_committed += 1
        return {"status": "committed", "result": result}
