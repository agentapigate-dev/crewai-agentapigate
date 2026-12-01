# crewai-agentapigate

Official [CrewAI](https://www.crewai.com/) integration for [AgentAPIGate](https://agentapigate.ai), equipping CrewAI agents with **400+ normalized real-time APIs** (`$0.00` charged on empty results or upstream 4xx/5xx errors, with `-60%` to `-88%` token compression).

## Installation

```bash
pip install -U crewai-agentapigate
export AGENTAPIGATE_API_KEY="aag_live_..."
```

## Quickstart

```python
from crewai import Agent
from crewai_agentapigate import (
    AgentAPIGateExtractTool,
    AgentAPIGateSearchTool,
    AgentAPIGateToolkit,
)

toolkit = AgentAPIGateToolkit()
researcher = Agent(
    role="Senior Market Intelligence Analyst",
    goal="Synthesize real-time web, social, and corporate intelligence",
    backstory="Expert analyst equipped with live web search and clean Markdown extraction.",
    tools=toolkit.get_tools(),
)
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
