# Copyright (c) 2026 verl-project authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Thin streamable-http MCP server shell delegating all logic to rl_insight.query."""

import hmac
import json
import urllib.parse
from collections.abc import Iterable
from typing import Annotated, Any

from ..query import (
    DEFAULT_MAX_RESPONSE_BYTES,
    QueryClient,
    enforce_json_budget,
    is_loopback_host,
)

DEFAULT_MCP_HOST = "127.0.0.1"
DEFAULT_MCP_PORT = 18081
DEFAULT_MCP_PATH = "/mcp"


def validate_bind_security(*, host: str, auth_token: str | None) -> None:
    """Enforce B4 bind-address security: non-loopback binds unconditionally require --auth-token."""
    if is_loopback_host(host) or (auth_token and auth_token.strip()):
        return
    raise ValueError(
        f"Refusing to bind non-loopback address {host!r} without --auth-token. "
        "Provide --auth-token <secret>."
    )


def _extract_host_only(header_value: str) -> str:
    """Extract lowercase hostname without port from a Host header."""
    val = header_value.strip().lower()
    if not val:
        return ""
    if val.startswith("["):
        end = val.find("]")
        return val[1:end] if end != -1 else val
    return val.split(":", 1)[0]


class _SecurityASGIMiddleware:
    """Per-request Bearer auth + Host/Origin header validation middleware (B4)."""

    def __init__(
        self,
        app: Any,
        *,
        bind_host: str,
        auth_token: str | None = None,
        allowed_hosts: Iterable[str] | None = None,
        allowed_origins: Iterable[str] | None = None,
    ) -> None:
        self.app = app
        self.bind_host = bind_host
        self.auth_token = auth_token.strip() if auth_token else None
        self.allowed_hosts = {
            h.strip().lower().strip("[]") for h in (allowed_hosts or []) if h.strip()
        }
        self.allowed_origins = {
            o.strip().lower().rstrip("/") for o in (allowed_origins or []) if o.strip()
        }

    def _is_host_allowed(self, host_header: str) -> bool:
        hostname = _extract_host_only(host_header)
        if not hostname:
            return False
        if is_loopback_host(hostname):
            return True
        bind_norm = self.bind_host.strip().lower().strip("[]")
        return (
            bind_norm not in {"0.0.0.0", "::"} and hostname == bind_norm
        ) or hostname in self.allowed_hosts

    def _is_origin_allowed(self, origin_header: str) -> bool:
        cleaned = origin_header.strip().lower().rstrip("/")
        if cleaned in self.allowed_origins:
            return True
        parsed = urllib.parse.urlparse(cleaned)
        return parsed.scheme in {"http", "https"} and is_loopback_host(parsed.hostname)

    async def _send_json_error(self, send: Any, status: int, message: str) -> None:
        body = json.dumps({"error": message}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
        if status == 401:
            headers.append((b"www-authenticate", b"Bearer"))
        await send(
            {"type": "http.response.start", "status": status, "headers": headers}
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers_map = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in (scope.get("headers") or [])
        }
        host_hdr = headers_map.get("host", "")
        if not self._is_host_allowed(host_hdr):
            await self._send_json_error(
                send, 403, f"Forbidden Host header: {host_hdr!r}"
            )
            return
        origin_hdr = headers_map.get("origin")
        if origin_hdr is not None and not self._is_origin_allowed(origin_hdr):
            await self._send_json_error(
                send, 403, f"Forbidden Origin header: {origin_hdr!r}"
            )
            return
        if self.auth_token:
            auth_hdr = headers_map.get("authorization", "")
            provided = auth_hdr[7:] if auth_hdr.startswith("Bearer ") else ""
            if not provided or not hmac.compare_digest(provided, self.auth_token):
                await self._send_json_error(
                    send, 401, "Unauthorized: invalid or missing Bearer token"
                )
                return
        await self.app(scope, receive, send)


def _dump_compact_json(payload: dict[str, Any]) -> str:
    """Serialize payload as compact UTF-8 JSON so FastMCP does not re-indent past 32 KiB."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _create_mcp_server(
    client: QueryClient, *, host: str = DEFAULT_MCP_HOST, path: str = DEFAULT_MCP_PATH
) -> Any:
    """Create a FastMCP (mcp v1) server delegating all tool calls to *client*."""
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError
    from mcp.server.transport_security import TransportSecuritySettings
    from mcp.types import Tool
    from pydantic import Field

    class StrictFastMCP(FastMCP):
        """Reject unknown options before FastMCP can silently discard them."""

        async def list_tools(self) -> list[Tool]:
            tools = await super().list_tools()
            for tool in tools:
                tool.inputSchema["additionalProperties"] = False
            return tools

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            for tool in await self.list_tools():
                if tool.name == name:
                    unknown = arguments.keys() - tool.inputSchema["properties"].keys()
                    if unknown:
                        raise ToolError(
                            f"Unknown arguments for {name}: {', '.join(sorted(unknown))}"
                        )
                    break
            return await super().call_tool(name, arguments)

    # Outer _SecurityASGIMiddleware is the single authoritative Host/Origin enforcer;
    # disable FastMCP's internal loopback-only check so outer-authorized LAN hosts pass.
    mcp = StrictFastMCP(
        name="rl-insight",
        host=host,
        stateless_http=True,
        json_response=True,
        streamable_http_path=path,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )

    def _call(method: str, bound_locals: dict[str, Any]) -> str:
        # Tool locals can include closure variables. Forward only arguments to the client method.
        kwargs = {
            k: v
            for k, v in bound_locals.items()
            if k not in {"client", "_call"} and v is not None
        }
        kwargs["max_response_bytes"] = min(
            kwargs.get("max_response_bytes", DEFAULT_MAX_RESPONSE_BYTES),
            DEFAULT_MAX_RESPONSE_BYTES,
        )
        payload = getattr(client, method)(**kwargs)
        return _dump_compact_json(
            enforce_json_budget(payload, max_bytes=DEFAULT_MAX_RESPONSE_BYTES)
        )

    Timeout = Annotated[
        float | None,
        Field(
            description="HTTP seconds per request. Defaults to server timeout (normally 15), clamped between 0.5 and that timeout."
        ),
    ]

    ByteBudget = Annotated[
        int | None,
        Field(
            description="Positive compact JSON byte budget. Defaults to server cap (at most 32768). Larger values are capped. Too small to fit a result raises an error."
        ),
    ]

    @mcp.tool(
        name="list_experiments",
        description="Discover distinct (project, experiment_name) pairs from Prometheus and Tempo (read-only).",
    )
    def list_experiments(
        project: Annotated[
            str | None, Field(description="Exact project label. Omit for all projects.")
        ] = None,
        experiment_name: Annotated[
            str | None,
            Field(
                description="Exact experiment name. Omit for all experiments. Include project to disambiguate names."
            ),
        ] = None,
        lookback_hours: Annotated[
            float,
            Field(
                description="Hours before end when start is absent. Defaults to 168, clamped to 0.05–720."
            ),
        ] = 168.0,
        start: Annotated[
            float | str | None,
            Field(
                description="Unix seconds or ISO 8601 (UTC if naive). Must be at or before end. Defaults to end minus lookback."
            ),
        ] = None,
        end: Annotated[
            float | str | None,
            Field(
                description="Unix seconds or ISO 8601 (UTC if naive). Defaults to now for an explicit window."
            ),
        ] = None,
        limit: Annotated[
            int,
            Field(
                description="Maximum experiment pairs, default 100, clamped to 1–500."
            ),
        ] = 100,
        timeout: Timeout = None,
        max_response_bytes: ByteBudget = None,
    ) -> str:
        return _call("list_experiments", locals())

    @mcp.tool(
        name="query_metrics",
        description="Read Prometheus. Prefer metric or experiment-scoped discovery. Provide exactly one of 'metric', 'promql', or 'discover_pattern'.",
    )
    def query_metrics(
        metric: Annotated[
            str | None,
            Field(
                description="Bare Prometheus name matching [a-zA-Z_:][a-zA-Z0-9_:]*. Omit for promql or discover_pattern."
            ),
        ] = None,
        promql: Annotated[
            str | None,
            Field(
                description="Raw PromQL expression with its own selectors. Excludes metric, discover_pattern, project and experiment_name. Omit for structured queries."
            ),
        ] = None,
        discover_pattern: Annotated[
            str | None,
            Field(
                description="Python regex searched against unique series names. Invalid regex fails. Omit for metric or promql. Use both labels to scope discovery."
            ),
        ] = None,
        project: Annotated[
            str | None,
            Field(
                description="Exact project label. Omit for all projects. Excludes promql."
            ),
        ] = None,
        experiment_name: Annotated[
            str | None,
            Field(
                description="Exact experiment name. Omit for all experiments. Include project to disambiguate names. Excludes promql."
            ),
        ] = None,
        mode: Annotated[
            str | None,
            Field(
                description="instant or range for metric/promql only. Defaults to range with start, end or lookback_seconds, otherwise instant."
            ),
        ] = None,
        time: Annotated[
            float | str | None,
            Field(
                description="Instant evaluation only. Unix seconds or ISO 8601 (UTC if naive), default now. Excludes range options."
            ),
        ] = None,
        start: Annotated[
            float | str | None,
            Field(
                description="Unix seconds or ISO 8601 (UTC if naive). Must be at or before end. Defaults to end minus lookback. Range or discovery only. Unbounded discovery uses backend defaults."
            ),
        ] = None,
        end: Annotated[
            float | str | None,
            Field(
                description="Unix seconds or ISO 8601 (UTC if naive). Defaults to now for an explicit window. Range or discovery only. Unbounded discovery uses backend defaults."
            ),
        ] = None,
        lookback_seconds: Annotated[
            float | None,
            Field(
                description="Seconds before end. Excludes start. Minimum 1, default 3600 for an explicit window. Range or discovery only. Unbounded discovery uses backend defaults."
            ),
        ] = None,
        step: Annotated[
            float | str | None,
            Field(
                description="Range only. Positive seconds or duration with s/m/h/d suffix. Invalid values fail. Computed or raised to respect max_points."
            ),
        ] = None,
        max_points: Annotated[
            int | None,
            Field(
                description="Samples per series for metric or promql, default 120, clamped to 1–500. Excess samples are downsampled."
            ),
        ] = None,
        max_series: Annotated[
            int | None,
            Field(
                description="Instant or range series count, default 20, clamped to 1–100."
            ),
        ] = None,
        max_window_seconds: Annotated[
            float | None,
            Field(
                description="Range or discovery window cap in seconds, default 604800, clamped to 60–604800. Longer windows move start forward."
            ),
        ] = None,
        limit: Annotated[
            int | None,
            Field(
                description="Discovery only. Maximum metric names, default 100, clamped to 1–500."
            ),
        ] = None,
        timeout: Timeout = None,
        max_response_bytes: ByteBudget = None,
    ) -> str:
        return _call("query_metrics", locals())

    @mcp.tool(
        name="query_traces",
        description="Read Tempo. Choose trace_id detail, raw traceql or structured search filters. Search can be partial. Follow next_span_offset until null for a static trace.",
    )
    def query_traces(
        trace_id: Annotated[
            str | None,
            Field(
                description="16–32 hexadecimal characters for detail. Omit for search. Excludes traceql, search filters, time bounds, limit and spss."
            ),
        ] = None,
        span_offset: Annotated[
            int | None,
            Field(
                description="Detail only. Zero-based span index, default 0. Negative values fail. Beyond the end returns an empty page. Reuse next_span_offset for the same trace_id."
            ),
        ] = None,
        # FastMCP JSON-decodes "{}" to a dict for union annotations. Keep raw TraceQL a string.
        traceql: str = Field(  # type: ignore[assignment]
            default=None,
            description="Raw TraceQL search expression. Excludes trace_id and structured filters. Omit to build a query from filters.",
        ),
        project: Annotated[
            str | None,
            Field(
                description="Exact project label. Omit for all projects. Omit for no filter. Excludes traceql and trace_id."
            ),
        ] = None,
        experiment_name: Annotated[
            str | None,
            Field(
                description="Exact experiment name. Omit for all experiments. Include project to disambiguate names. Omit for no filter. Excludes traceql and trace_id."
            ),
        ] = None,
        span_name: Annotated[
            str | None,
            Field(
                description="Exact span name. Omit for no filter. Excludes traceql and trace_id."
            ),
        ] = None,
        trace_segment: Annotated[
            str | None,
            Field(
                description="Exact monitor.trace_segment string. Omit for no filter. Excludes traceql and trace_id."
            ),
        ] = None,
        global_step: Annotated[
            int | None,
            Field(
                description="Integer training step matching span.global_step. Omit for no filter. Excludes traceql and trace_id."
            ),
        ] = None,
        metric_name: Annotated[
            str | None,
            Field(
                description="Exact metric.name from a metric_log span. Omit for no filter. Excludes traceql and trace_id."
            ),
        ] = None,
        service_name: Annotated[
            str | None,
            Field(
                description="Exact resource.service.name string. Omit for no filter. Excludes traceql and trace_id."
            ),
        ] = None,
        start: Annotated[
            float | str | None,
            Field(
                description="Unix seconds or ISO 8601 (UTC if naive). Must be at or before end. Defaults to end minus lookback. Search only. Without a window Tempo chooses the interval."
            ),
        ] = None,
        end: Annotated[
            float | str | None,
            Field(
                description="Unix seconds or ISO 8601 (UTC if naive). Defaults to now for an explicit window. Search only. Without a window Tempo chooses the interval."
            ),
        ] = None,
        lookback_seconds: Annotated[
            float | None,
            Field(
                description="Seconds before end. Excludes start. Minimum 1, default 3600 for an explicit window. Search only. Without a window Tempo chooses the interval."
            ),
        ] = None,
        limit: Annotated[
            int | None,
            Field(
                description="Search only. Maximum traces, default 20, clamped to 1–100."
            ),
        ] = None,
        spss: Annotated[
            int | None,
            Field(
                description="Search only. Requested spans per span set, default 3, clamped to 1–20."
            ),
        ] = None,
        max_spans: Annotated[
            int | None,
            Field(
                description="Detail only. Spans per page, default 50, clamped to 1–200 before byte truncation."
            ),
        ] = None,
        max_attr_chars: Annotated[
            int,
            Field(
                description="Characters per string attribute value, default 256, clamped to 16–4096. Longer values are shortened."
            ),
        ] = 256,
        timeout: Timeout = None,
        max_response_bytes: ByteBudget = None,
    ) -> str:
        return _call("query_traces", locals())

    return mcp


def create_http_app(
    *,
    prometheus_url: str = "http://127.0.0.1:9090",
    tempo_url: str = "http://127.0.0.1:3200",
    host: str = DEFAULT_MCP_HOST,
    path: str = DEFAULT_MCP_PATH,
    auth_token: str | None = None,
    allowed_hosts: Iterable[str] | None = None,
    allowed_origins: Iterable[str] | None = None,
    timeout: float = 15.0,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> Any:
    """Build the secured streamable-http ASGI app for RL-Insight MCP."""
    validate_bind_security(host=host, auth_token=auth_token)
    client = QueryClient(
        prometheus_url=prometheus_url,
        tempo_url=tempo_url,
        timeout=timeout,
        max_response_bytes=min(max_response_bytes, DEFAULT_MAX_RESPONSE_BYTES),
    )
    mcp = _create_mcp_server(client, host=host, path=path)
    return _SecurityASGIMiddleware(
        mcp.streamable_http_app(),
        bind_host=host,
        auth_token=auth_token,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )


def serve_http(
    *,
    prometheus_url: str = "http://127.0.0.1:9090",
    tempo_url: str = "http://127.0.0.1:3200",
    host: str = DEFAULT_MCP_HOST,
    port: int = DEFAULT_MCP_PORT,
    path: str = DEFAULT_MCP_PATH,
    auth_token: str | None = None,
    allowed_hosts: Iterable[str] | None = None,
    allowed_origins: Iterable[str] | None = None,
    timeout: float = 15.0,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> int:
    """Run the streamable-http MCP server via uvicorn."""
    import uvicorn

    app = create_http_app(
        prometheus_url=prometheus_url,
        tempo_url=tempo_url,
        host=host,
        path=path,
        auth_token=auth_token,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
        timeout=timeout,
        max_response_bytes=max_response_bytes,
    )
    uvicorn.run(app, host=host, port=int(port), log_level="info")
    return 0
