from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Type

DEFAULT_BASE_URL = "https://api.agentapigate.ai"
CREWAI_CLIENT_SOURCE = "crewai"

TransportCallable = Callable[[str, str, Dict[str, str], Optional[bytes], float], Any]

try:
    from crewai.tools import BaseTool  # type: ignore[import-not-found]
    from pydantic import BaseModel, Field  # type: ignore[import-not-found]
except ImportError:

    def Field(default: Any = None, **kwargs: Any) -> Any:  # type: ignore[misc]
        return default

    class BaseModel:  # type: ignore[no-redef]
        def __init__(self, **data: Any) -> None:
            for k, v in data.items():
                setattr(self, k, v)

    class BaseTool(BaseModel):  # type: ignore[no-redef]
        name: str = ""
        description: str = ""
        args_schema: Optional[Type[BaseModel]] = None

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)

        def run(self, *args: Any, **kwargs: Any) -> Any:
            if args and isinstance(args[0], dict):
                return self._run(**args[0])
            return self._run(*args, **kwargs)

        def _run(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError


def _urllib_transport(
    method: str,
    url: str,
    headers: Dict[str, str],
    body: Optional[bytes],
    timeout: float,
) -> Any:
    req = urllib.request.Request(url=url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"AgentAPIGate HTTP {exc.code} for {method} {url}: {detail[:300]}"
        ) from exc


def _resolve_api_key(api_key: Optional[str]) -> str:
    resolved = (api_key or os.environ.get("AGENTAPIGATE_API_KEY", "")).strip()
    if not resolved:
        raise ValueError(
            "Missing AgentAPIGate API key. Pass `api_key=...` or set "
            "`AGENTAPIGATE_API_KEY` (https://agentapigate.ai)."
        )
    return resolved


def _request_gateway(
    *,
    method: str,
    path: str,
    api_key: Optional[str],
    base_url: str = DEFAULT_BASE_URL,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    transport: Optional[TransportCallable] = None,
) -> str:
    key = _resolve_api_key(api_key)
    runner = transport or _urllib_transport
    headers: Dict[str, str] = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "X-Client-Source": CREWAI_CLIENT_SOURCE,
    }
    url = f"{base_url.rstrip('/')}{path}"
    if params:
        clean: Dict[str, str] = {}
        for k, v in params.items():
            if v is not None and v != "":
                clean[k] = ("true" if v else "false") if isinstance(v, bool) else str(v)
        qs = urllib.parse.urlencode(clean)
        if qs:
            url = f"{url}?{qs}"
    encoded_body: Optional[bytes] = None
    if json_body is not None:
        headers["Content-Type"] = "application/json"
        encoded_body = json.dumps(json_body).encode("utf-8")
    payload = runner(method, url, headers, encoded_body, 30.0)
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("markdown"), str):
            return data["markdown"]
    return json.dumps(payload, ensure_ascii=False)


class AgentAPIGateSearchInput(BaseModel):
    query: str = Field(..., description="Search query for real-time Google Web SERP.")
    limit: int = Field(default=8, description="Maximum number of results (1-30).")
    gl: str = Field(default="us", description="Two-letter country code (e.g. us, gb).")
    hl: str = Field(default="en", description="Language code (e.g. en, es).")


class AgentAPIGateExtractInput(BaseModel):
    url: str = Field(..., description="Public webpage or PDF URL to convert to Markdown.")
    include_links: bool = Field(default=True, description="Include outbound links array.")


class AgentAPIGateCompanyEnrichInput(BaseModel):
    domain: str = Field(..., description="Corporate root domain (e.g. stripe.com).")


class AgentAPIGateInvokeInput(BaseModel):
    capability: str = Field(
        ...,
        description="Canonical AgentAPIGate capability ID (e.g. sec.company.filings, reddit.search.posts).",
    )
    params: Optional[Dict[str, Any]] = Field(
        default=None, description="Arguments dictionary for the capability."
    )


class AgentAPIGateSearchTool(BaseTool):
    """CrewAI tool for real-time Google Web SERP search via AgentAPIGate."""

    name: str = "AgentAPIGate Web Search"
    description: str = (
        "Search live Google Web SERP results for real-time facts, news, and links "
        "using AgentAPIGate."
    )
    args_schema: Type[BaseModel] = AgentAPIGateSearchInput
    api_key: Optional[str] = Field(default=None)
    base_url: str = Field(default=DEFAULT_BASE_URL)
    output_format: str = Field(default="compact")
    transport: Optional[TransportCallable] = Field(default=None, exclude=True)

    def _run(
        self,
        query: str,
        limit: int = 8,
        gl: str = "us",
        hl: str = "en",
        **_: Any,
    ) -> str:
        return _request_gateway(
            method="GET",
            path="/v1/search/google/web",
            api_key=self.api_key,
            base_url=self.base_url,
            params={
                "q": query,
                "limit": limit,
                "gl": gl,
                "hl": hl,
                "format": self.output_format,
            },
            transport=self.transport,
        )


class AgentAPIGateExtractTool(BaseTool):
    """CrewAI tool for converting any public URL or PDF into clean Markdown."""

    name: str = "AgentAPIGate Webpage Markdown Extractor"
    description: str = (
        "Extract clean LLM-ready Markdown from any public webpage or PDF URL "
        "using AgentAPIGate."
    )
    args_schema: Type[BaseModel] = AgentAPIGateExtractInput
    api_key: Optional[str] = Field(default=None)
    base_url: str = Field(default=DEFAULT_BASE_URL)
    output_format: str = Field(default="md")
    transport: Optional[TransportCallable] = Field(default=None, exclude=True)

    def _run(
        self,
        url: str,
        include_links: bool = True,
        **_: Any,
    ) -> str:
        return _request_gateway(
            method="GET",
            path="/v1/web/extract/markdown",
            api_key=self.api_key,
            base_url=self.base_url,
            params={
                "url": url,
                "include_links": include_links,
                "format": self.output_format,
            },
            transport=self.transport,
        )


class AgentAPIGateCompanyEnrichTool(BaseTool):
    """CrewAI tool for B2B company enrichment by domain."""

    name: str = "AgentAPIGate Company Enrichment"
    description: str = (
        "Enrich corporate venture profile, headcount, and funding by domain "
        "(e.g. stripe.com) via AgentAPIGate."
    )
    args_schema: Type[BaseModel] = AgentAPIGateCompanyEnrichInput
    api_key: Optional[str] = Field(default=None)
    base_url: str = Field(default=DEFAULT_BASE_URL)
    output_format: str = Field(default="compact")
    transport: Optional[TransportCallable] = Field(default=None, exclude=True)

    def _run(self, domain: str, **_: Any) -> str:
        return _request_gateway(
            method="GET",
            path="/v1/b2b/crunchbase/company_by_domain",
            api_key=self.api_key,
            base_url=self.base_url,
            params={"domain": domain, "format": self.output_format},
            transport=self.transport,
        )


class AgentAPIGateInvokeTool(BaseTool):
    """CrewAI tool to invoke any of the 400+ AgentAPIGate catalog capabilities."""

    name: str = "AgentAPIGate Invoke Capability"
    description: str = (
        "Execute any of the 400+ AgentAPIGate capabilities (e.g. sec.company.filings, "
        "youtube.video.transcript, reddit.search.posts) by capability ID."
    )
    args_schema: Type[BaseModel] = AgentAPIGateInvokeInput
    api_key: Optional[str] = Field(default=None)
    base_url: str = Field(default=DEFAULT_BASE_URL)
    output_format: str = Field(default="compact")
    transport: Optional[TransportCallable] = Field(default=None, exclude=True)

    def _run(
        self,
        capability: str,
        params: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> str:
        return _request_gateway(
            method="POST",
            path="/v1/invoke",
            api_key=self.api_key,
            base_url=self.base_url,
            json_body={
                "capability": capability,
                "params": params or {},
                "format": self.output_format,
            },
            transport=self.transport,
        )


class AgentAPIGateToolkit:
    """CrewAI Toolkit returning preconfigured AgentAPIGate tools for CrewAI agents."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        include_dynamic_invoke: bool = True,
        transport: Optional[TransportCallable] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.include_dynamic_invoke = include_dynamic_invoke
        self.transport = transport

    def get_tools(self) -> List[BaseTool]:
        shared = {
            "api_key": self.api_key,
            "base_url": self.base_url,
            "transport": self.transport,
        }
        tools: List[BaseTool] = [
            AgentAPIGateSearchTool(**shared),
            AgentAPIGateExtractTool(**shared),
            AgentAPIGateCompanyEnrichTool(**shared),
        ]
        if self.include_dynamic_invoke:
            tools.append(AgentAPIGateInvokeTool(**shared))
        return tools
