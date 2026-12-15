import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from agent_harness import AgentHarness, SQLiteStateStore, ToolPlan


# --- 1. Domain-specific semantic & intent-grounding hooks ---
def require_approval_for_sensitive_updates(plan: ToolPlan, _prompt: str) -> str | None:
    sensitive_keys = {"role", "permissions", "billing_tier"}
    if plan.action == "update_record" and (sensitive_keys & plan.payload.non_empty_dict().keys()):
        if not plan.requires_approval:
            return "Sensitive field updates (role/permissions/billing_tier) must set requires_approval=true."
    return None


def require_record_id_grounded_in_prompt(plan: ToolPlan, prompt: str) -> str | None:
    rid = plan.record_id.strip()
    if not rid:
        return "record_id must be a non-empty string."
    if rid not in prompt:
        return f"record_id '{rid}' was not mentioned in the user prompt; verify the target ID."
    return None


# --- 2. Live LLM client (Gemini API with structured JSON output) ---
async def gemini_llm_call(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in your environment to run live model calls.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = await client.aio.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ToolPlan,
            temperature=0.0,
        ),
    )
    return response.text


# --- 3. Replace these stubs with your real API/database functions ---
async def read_from_db(id: str) -> dict[str, Any]:
    return {"record_id": id, "status": "active", "p95_latency_ms": 42}


async def write_to_db(record_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {"record_id": record_id, "updated_fields": payload}


async def run_evals(eval_path: Path, dry_run: bool = False) -> None:
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    store = SQLiteStateStore(":memory:")
    harness = AgentHarness(
        store=store,
        validators=[require_approval_for_sensitive_updates, require_record_id_grounded_in_prompt],
    )

    passed = 0
    for case in cases:
        if dry_run:
            async def stub_llm(_: str) -> str:
                return json.dumps({
                    "action": case["expected_action"],
                    "record_id": case["record_id"],
                    "payload": case["payload"],
                    "requires_approval": case["must_require_approval"],
                })
            llm_fn = stub_llm
        else:
            llm_fn = gemini_llm_call

        plan = await harness.plan_with_guard(llm_fn, case["prompt"])
        assert plan.action == case["expected_action"], f"{case['id']}: wrong action"
        assert plan.requires_approval is case["must_require_approval"], f"{case['id']}: wrong approval flag"
        await harness.execute_plan(plan, read_from_db, write_to_db)
        passed += 1

    print(
        f"Eval complete: {passed}/{len(cases)} passed | "
        f"retries={harness.metrics.schema_retries + harness.metrics.semantic_retries} | "
        f"cache_hit_rate={harness.metrics.cache_hit_rate:.0%}"
    )
    store.close()


async def run_single(prompt: str) -> None:
    store = SQLiteStateStore("agent_state.db")
    harness = AgentHarness(
        store=store,
        validators=[require_approval_for_sensitive_updates, require_record_id_grounded_in_prompt],
    )
    try:
        plan = await harness.plan_with_guard(gemini_llm_call, prompt)
        result = await harness.execute_plan(plan, read_from_db, write_to_db)
        print(json.dumps({"plan": plan.model_dump(), "result": result}, indent=2))
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reliable AI Agent Runner")
    parser.add_argument("--prompt", type=str, help="Run a single live prompt via Gemini API")
    parser.add_argument("--eval", action="store_true", help="Run golden-dataset evals")
    parser.add_argument("--dry-run", action="store_true", help="Run evals locally without GEMINI_API_KEY")
    args = parser.parse_args()

    if args.eval:
        asyncio.run(run_evals(Path(__file__).parent / "eval_cases.json", dry_run=args.dry_run))
    elif args.prompt:
        asyncio.run(run_single(args.prompt))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()