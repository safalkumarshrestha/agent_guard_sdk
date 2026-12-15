import asyncio
import json
import time
import pytest
from pydantic import BaseModel
from agent_guard import AgentHarness, SQLiteStateStore


class CustomOrderPlan(BaseModel):
    action: str
    order_id: str
    requires_approval: bool


def test_generic_schema_and_grounding():
    def check_order_in_prompt(plan: CustomOrderPlan, prompt: str) -> str | None:
        if plan.order_id not in prompt:
            return f"order_id '{plan.order_id}' not found in prompt."
        return None

    harness = AgentHarness(schema=CustomOrderPlan, validators=[check_order_in_prompt])
    responses = iter([
        '{"action": "refund", "order_id": "ord_999", "requires_approval": true}',
        '{"action": "refund", "order_id": "ord_101", "requires_approval": true}',
    ])

    async def mock_llm(_: str) -> str:
        return next(responses)

    plan = asyncio.run(harness.plan_with_guard(mock_llm, "Refund ord_101", max_retries=2))
    assert plan.order_id == "ord_101"
    assert harness.metrics.semantic_retries == 1


def test_idempotent_write_and_ttl_cache(tmp_path):
    store = SQLiteStateStore(str(tmp_path / "sdk_state.db"))
    harness = AgentHarness(schema=CustomOrderPlan, store=store, cache_ttl_s=60)
    writes = 0

    async def do_write() -> dict:
        nonlocal writes
        writes += 1
        return {"refunded": True}

    res1 = asyncio.run(harness.execute_idempotent_write("refund:ord_101", do_write))
    res2 = asyncio.run(harness.execute_idempotent_write("refund:ord_101", do_write))
    assert res1["status"] == "committed"
    assert res2["status"] == "skipped_duplicate"
    assert writes == 1

    reads = 0

    async def do_read(order_id: str) -> dict:
        nonlocal reads
        reads += 1
        return {"order_id": order_id}

    asyncio.run(harness.run_cached_tool("order", {"order_id": "ord_101"}, do_read))
    asyncio.run(harness.run_cached_tool("order", {"order_id": "ord_101"}, do_read))
    assert reads == 1
    assert harness.metrics.cache_hits == 1
    store.close()


def test_cached_tool_nested_dict_key_order():
    harness = AgentHarness(schema=CustomOrderPlan, cache_ttl_s=60)
    reads = 0

    async def do_read(filter: dict) -> dict:
        nonlocal reads
        reads += 1
        return {"filter": filter}

    asyncio.run(harness.run_cached_tool("search", {"filter": {"a": 1, "b": 2}}, do_read))
    asyncio.run(harness.run_cached_tool("search", {"filter": {"b": 2, "a": 1}}, do_read))
    assert reads == 1
    assert harness.metrics.cache_hits == 1
