# agent-guard

Lightweight Python SDK for turning probabilistic LLM calls into reliable, idempotent, observable workflows.

## Install

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
from pydantic import BaseModel
from agent_guard import AgentHarness, SQLiteStateStore

class OrderPlan(BaseModel):
    action: str
    order_id: str
    requires_approval: bool

harness = AgentHarness(schema=OrderPlan, store=SQLiteStateStore("state.db"))
```
# agent_guard_sdk
