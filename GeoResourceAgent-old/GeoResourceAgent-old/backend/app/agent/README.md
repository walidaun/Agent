# Agents

This folder contains all AI agents for the GeoResourceAgent system.

## Structure

```
agent/
├── __init__.py              # Registers all agents (add yours here)
├── base.py                  # BaseAgent class — every agent inherits from this
├── registry.py              # AgentRegistry — register/get agents by name
├── store.py                 # Shared state/checkpoints (placeholder)
├── README.md                # You are here
│
├── orchestrator/            # Main orchestrator agent (routes to other agents)
│   ├── __init__.py
│   └── orchestrator.py
│
├── mem_agent/               # Example: mem agent (coming soon)
│   ├── __init__.py
│   └── agent.py
│
└── your_agent/              # Your new agent goes here
    ├── __init__.py
    └── agent.py
```

## How to Create a New Agent

### Step 1: Create a folder

```bash
mkdir backend/app/agent/your_agent
```

### Step 2: Create your agent class

Create `agent.py` inside your folder:

```python
# backend/app/agent/your_agent/agent.py

from app.agent.base import BaseAgent


class YourAgent(BaseAgent):
    name = "your_agent"
    description = "What your agent does"

    async def run(self, messages: list[dict]) -> str:
        """
        messages is a list of:
            {"role": "user", "content": "..."}
            {"role": "assistant", "content": "..."}

        Return a string response.
        """
        # Your logic here
        return "Hello from YourAgent!"
```

### Step 3: Create `__init__.py` to export your class

```python
# backend/app/agent/your_agent/__init__.py

from app.agent.your_agent.agent import YourAgent

__all__ = ["YourAgent"]
```

### Step 4: Register your agent

Open `backend/app/agent/__init__.py` and add two lines:

```python
from app.agent.your_agent import YourAgent

registry.register("your_agent", YourAgent())
```

### Step 5: Use it

Your agent is now available anywhere via the registry:

```python
from app.agent.registry import registry

agent = registry.get("your_agent")
response = await agent.run(messages)
```

## Rules

- Every agent **must** inherit from `BaseAgent`
- Every agent **must** implement the `async run(messages) -> str` method
- Every agent **must** be registered in `agent/__init__.py`
- Keep your agent in its own folder
- One agent per folder
