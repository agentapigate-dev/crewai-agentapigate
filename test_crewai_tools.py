from __future__ import annotations

import json
import unittest
from typing import Any, Dict, List, Optional, Tuple

from crewai_agentapigate import (
    AgentAPIGateCompanyEnrichTool,
    AgentAPIGateExtractTool,
    AgentAPIGateInvokeTool,
    AgentAPIGateSearchTool,
    AgentAPIGateToolkit,
)


class TestCrewAIAgentAPIGate(unittest.TestCase):
    def setUp(self) -> None:
        self.calls: List[Tuple[str, str, Dict[str, str], Optional[bytes]]] = []

        def fake_transport(
            method: str,
            url: str,
            headers: Dict[str, str],
            body: Optional[bytes],
            timeout: float,
        ) -> Any:
            self.calls.append((method, url, headers, body))
            if "/v1/web/extract/markdown" in url:
                return {"ok": True, "data": {"markdown": "## CrewAI Extracted\nClean MD"}}
            return {"ok": True, "data": {"items": [{"title": "CrewAI Search Hit"}]}}

        self.transport = fake_transport

    def test_search_and_extract_tools_send_crewai_header(self) -> None:
        search = AgentAPIGateSearchTool(
            api_key="aag_live_crewai_test",
            transport=self.transport,
        )
        res_search = search.run(query="autonomous agents", limit=5)
        self.assertIn("CrewAI Search Hit", res_search)

        extract = AgentAPIGateExtractTool(
            api_key="aag_live_crewai_test",
            transport=self.transport,
        )
        res_md = extract.run(url="https://agentapigate.ai/docs")
        self.assertEqual(res_md, "## CrewAI Extracted\nClean MD")

        self.assertEqual(len(self.calls), 2)
        for method, _, headers, _ in self.calls:
            self.assertEqual(method, "GET")
            self.assertEqual(headers["Authorization"], "Bearer aag_live_crewai_test")
            self.assertEqual(headers["X-Client-Source"], "crewai")
        self.assertIn("/v1/search/google/web?", self.calls[0][1])
        self.assertIn("/v1/web/extract/markdown?", self.calls[1][1])

    def test_toolkit_and_invoke_tool(self) -> None:
        toolkit = AgentAPIGateToolkit(
            api_key="aag_live_crewai_test",
            transport=self.transport,
        )
        tools = toolkit.get_tools()
        self.assertEqual(len(tools), 4)

        enrich = AgentAPIGateCompanyEnrichTool(
            api_key="aag_live_crewai_test",
            transport=self.transport,
        )
        enrich.run(domain="stripe.com")

        invoke = AgentAPIGateInvokeTool(
            api_key="aag_live_crewai_test",
            transport=self.transport,
        )
        invoke.run(capability="sec.company.filings", params={"ticker": "AAPL"})

        self.assertEqual(len(self.calls), 2)
        self.assertIn("/v1/b2b/crunchbase/company_by_domain?", self.calls[0][1])
        self.assertEqual(self.calls[1][0], "POST")
        self.assertTrue(self.calls[1][1].endswith("/v1/invoke"))
        body = json.loads((self.calls[1][3] or b"{}").decode("utf-8"))
        self.assertEqual(body["capability"], "sec.company.filings")
        self.assertEqual(self.calls[1][2]["X-Client-Source"], "crewai")


if __name__ == "__main__":
    unittest.main()
