# Copyright (c) 2026 verl-project authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Unit and subprocess E2E tests for rl_insight.mcp and rl_insight.cli query/mcp."""

from __future__ import annotations

import asyncio
import builtins
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import pytest

import rl_insight.mcp as rl_insight_mcp
from rl_insight.cli import main as cli_main
from rl_insight.mcp.server import (
    _create_mcp_server,
    create_http_app,
    validate_bind_security,
)
from rl_insight.query import DEFAULT_MAX_RESPONSE_BYTES, QueryClient
from tests.monitor.ut.test_query_core import (
    _json_resp,
    _MockBackendServer,
    _search_span,
    _search_trace,
)


async def _call_asgi(
    app: Any,
    *,
    method: str = "POST",
    path: str = "/mcp",
    headers: list[tuple[bytes, bytes]] | None = None,
    body: bytes = b"{}",
) -> tuple[int, dict[str, str], bytes]:
    """Minimal ASGI caller without requiring extra test dependencies."""
    sent_body = False
    status_code = 0
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers") or []:
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body") or b"")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 54321),
        "server": ("127.0.0.1", 18081),
    }
    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _default_mock_handler(path: str, _params: dict[str, list[str]]):
    if path == "/api/v1/series":
        return _json_resp(
            {
                "status": "success",
                "data": [{"project": "e2e-proj", "experiment_name": "e2e-exp-001"}],
            }
        )
    if path == "/api/v1/query":
        return _json_resp(
            {
                "status": "success",
                "data": {
                    "resultType": "vector",
                    "result": [
                        {"metric": {"__name__": "up"}, "value": [1700000000, "1"]}
                    ],
                },
            }
        )
    if path == "/api/search":
        sp = _search_span(
            "1111222233334444",
            name="actor_step",
            dur_ns="5000000",
            attrs={"project": "e2e-proj", "experiment_name": "e2e-exp-001"},
        )
        tr = _search_trace(
            "abcdef1234567890",
            [sp],
            rootServiceName="verl-worker",
            rootTraceName="actor_step",
        )
        return _json_resp({"traces": [tr]})
    return 404, {}, b""


# ---------------------------------------------------------------------------
# Gate 6 (B4): Non-loopback bind unconditionally requires --auth-token
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("host", ["::", "0.0.0.0", "192.168.1.50", "10.0.0.8"])
def test_gate6_non_loopback_requires_auth_token(host: str) -> None:
    with pytest.raises(ValueError, match="--auth-token"):
        validate_bind_security(host=host, auth_token=None)
    validate_bind_security(host=host, auth_token="secret-token")


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_gate6_loopback_allowed_without_token(host: str) -> None:
    validate_bind_security(host=host, auth_token=None)


def test_gate6_cli_rejects_removed_allow_insecure_no_auth() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["mcp", "--host", "0.0.0.0", "--allow-insecure-no-auth"])
    assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# Gate 7 (B4): Per-request 401 in stateless mode + Host/Origin validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("headers", "expected_status", "expect_bearer_hdr"),
    [
        (
            [(b"host", b"127.0.0.1:18081"), (b"content-type", b"application/json")],
            401,
            True,
        ),
        (
            [(b"host", b"127.0.0.1:18081"), (b"authorization", b"Bearer wrong-token")],
            401,
            True,
        ),
        (
            [
                (b"host", b"evil.attacker.com:18081"),
                (b"authorization", b"Bearer super-secret-token"),
            ],
            403,
            False,
        ),
        (
            [
                (b"host", b"127.0.0.1:18081"),
                (b"origin", b"https://evil.example.com"),
                (b"authorization", b"Bearer super-secret-token"),
            ],
            403,
            False,
        ),
    ],
)
def test_gate7_unauthorized_http_returns_401_and_validates_host_origin(
    headers: list[tuple[bytes, bytes]], expected_status: int, expect_bearer_hdr: bool
) -> None:
    app = create_http_app(host="127.0.0.1", auth_token="super-secret-token")
    status, resp_headers, body = asyncio.run(_call_asgi(app, headers=headers))
    assert status == expected_status
    if expect_bearer_hdr:
        assert resp_headers.get("www-authenticate") == "Bearer"
        assert "Unauthorized" in json.loads(body.decode("utf-8"))["error"]


def test_mcp_tools_schema_no_backend_url_overrides_or_aggregate_lanes() -> None:
    tools = asyncio.run(_create_mcp_server(QueryClient()).list_tools())
    assert {t.name for t in tools} == {
        "list_experiments",
        "query_metrics",
        "query_traces",
    }
    for tool in tools:
        props = (getattr(tool, "inputSchema", None) or {}).get("properties") or {}
        assert not (
            {"prometheus_url", "tempo_url", "prom_url", "aggregate_lanes"} & set(props)
        )


def test_cli_mcp_missing_dependency_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any):
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError("No module named 'mcp'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert cli_main(["mcp"]) == 2
    assert "rl-insight[mcp]" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Gate 9: Real process-level streamable-http E2E
# ---------------------------------------------------------------------------
def test_gate9_real_process_streamable_http_e2e() -> None:
    """Spawn real `rl_insight.cli mcp`, verify 401 + initialize/tools/list/tools/call + error parity."""
    mcp_port = _find_free_port()
    token, mcp_url = "e2e-secret-token", f"http://127.0.0.1:{mcp_port}/mcp"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post_mcp(
        req_id: int,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        auth: str | None,
    ) -> tuple[int, dict[str, Any]]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if auth is not None:
            headers["Authorization"] = auth
        req = urllib.request.Request(
            mcp_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with opener.open(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(raw)
            except json.JSONDecodeError:
                return exc.code, {"raw": raw}

    with _MockBackendServer(_default_mock_handler) as mock_srv:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "rl_insight.cli",
                "mcp",
                "--host",
                "127.0.0.1",
                "--port",
                str(mcp_port),
                "--prom-url",
                mock_srv.base_url,
                "--tempo-url",
                mock_srv.base_url,
                "--auth-token",
                token,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            ready, deadline = False, time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    stderr_out = (
                        proc.stderr.read().decode("utf-8", errors="replace")
                        if proc.stderr
                        else ""
                    )
                    raise AssertionError(
                        f"MCP server exited early ({proc.returncode}): {stderr_out}"
                    )
                try:
                    if _post_mcp(0, "ping", auth=None)[0] == 401:
                        ready = True
                        break
                except Exception:  # noqa: BLE001
                    time.sleep(0.15)
            assert ready, "MCP server did not become ready in time"

            assert _post_mcp(1, "tools/list", {}, auth="Bearer wrong-token")[0] == 401
            auth_hdr = f"Bearer {token}"

            st_init, res_init = _post_mcp(
                2,
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-e2e", "version": "0.1"},
                },
                auth=auth_hdr,
            )
            assert st_init == 200 and "result" in res_init

            st_list, res_list = _post_mcp(3, "tools/list", {}, auth=auth_hdr)
            assert st_list == 200 and {
                t["name"] for t in res_list["result"]["tools"]
            } == {"list_experiments", "query_metrics", "query_traces"}

            schemas = {t["name"]: t for t in res_list["result"]["tools"]}
            for name, count in (
                ("list_experiments", 8),
                ("query_metrics", 17),
                ("query_traces", 19),
            ):
                tool = schemas[name]
                assert tool["description"].strip()
                assert tool["inputSchema"]["additionalProperties"] is False
                fields = tool["inputSchema"]["properties"]
                assert len(fields) == count
                assert all(field["description"].strip() for field in fields.values())
                assert "32768" in fields["max_response_bytes"]["description"]
            traces = schemas["query_traces"]["inputSchema"]["properties"]
            assert "trace_id" in traces["span_offset"]["description"]
            assert "traceql" in traces["project"]["description"]
            assert traces["limit"]["default"] is None

            st_exp, res_exp = _post_mcp(
                4,
                "tools/call",
                {"name": "list_experiments", "arguments": {}},
                auth=auth_hdr,
            )
            exp_data = json.loads(res_exp["result"]["content"][0]["text"])
            assert (
                st_exp == 200
                and exp_data["experiments"][0]["project"] == "e2e-proj"
                and "response_bytes" not in exp_data
            )

            st_met, res_met = _post_mcp(
                5,
                "tools/call",
                {"name": "query_metrics", "arguments": {"metric": "up"}},
                auth=auth_hdr,
            )
            assert (
                st_met == 200
                and json.loads(res_met["result"]["content"][0]["text"])[
                    "returned_series"
                ]
                == 1
            )

            st_tr, res_tr = _post_mcp(
                6,
                "tools/call",
                {"name": "query_traces", "arguments": {"project": "e2e-proj"}},
                auth=auth_hdr,
            )
            tr_data = json.loads(res_tr["result"]["content"][0]["text"])
            assert (
                st_tr == 200
                and tr_data["returned_traces"] == 1
                and tr_data["traces"][0]["trace_id"] == "abcdef1234567890"
            )

            # Invalid params error parity & tiny budget rejection
            for req_id, tool_name, arguments, needle in (
                (
                    7,
                    "query_metrics",
                    {"promql": "up", "project": "e2e-proj"},
                    "cannot be combined",
                ),
                (12, "list_experiments", {"unknown_arg": None}, "unknown_arg"),
                (
                    13,
                    "query_metrics",
                    {"metric": "up", "unknown_arg": 1},
                    "unknown_arg",
                ),
                (14, "query_traces", {"prom_url": "ignored"}, "prom_url"),
                (8, "list_experiments", {"max_response_bytes": 64}, "too small"),
                (9, "query_traces", {"traceql": "{}", "project": "p"}, "project"),
                (
                    10,
                    "query_traces",
                    {"trace_id": "abcdef1234567890", "limit": 3},
                    "limit",
                ),
                (
                    11,
                    "query_metrics",
                    {"discover_pattern": ".*", "max_series": 5},
                    "max_series",
                ),
            ):
                st_err, res_err = _post_mcp(
                    req_id,
                    "tools/call",
                    {"name": tool_name, "arguments": arguments},
                    auth=auth_hdr,
                )
                assert st_err == 200 and (
                    res_err.get("result", {}).get("isError") is True
                    or "error" in res_err
                )
                assert needle in json.dumps(res_err)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


# ---------------------------------------------------------------------------
# Wildcard bind Host allowlist & FastMCP LAN alignment
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bind_host", ["0.0.0.0", "::"])
def test_wildcard_bind_enforces_host_allowlist_and_lan_alignment(
    bind_host: str,
) -> None:
    evil_hdrs = [
        (b"host", b"evil.attacker.com:18081"),
        (b"authorization", b"Bearer wildcard-secret"),
    ]
    app_default = create_http_app(host=bind_host, auth_token="wildcard-secret")
    assert asyncio.run(_call_asgi(app_default, headers=evil_hdrs))[0] == 403

    app_lan = create_http_app(
        host=bind_host,
        auth_token="wildcard-secret",
        allowed_hosts=["10.0.0.5", "rl-insight.internal"],
    )
    assert asyncio.run(_call_asgi(app_lan, headers=evil_hdrs))[0] == 403

    init_body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-lan", "version": "0.1"},
            },
        }
    ).encode("utf-8")

    async def _run_with_lifespan() -> tuple[int, dict[str, str], bytes]:
        startup_done, shutdown_trigger = asyncio.Event(), asyncio.Event()

        async def lifespan_receive() -> dict[str, Any]:
            if not startup_done.is_set():
                return {"type": "lifespan.startup"}
            await shutdown_trigger.wait()
            return {"type": "lifespan.shutdown"}

        async def lifespan_send(msg: dict[str, Any]) -> None:
            if msg["type"] == "lifespan.startup.complete":
                startup_done.set()

        lifespan_task = asyncio.create_task(
            app_lan(
                {"type": "lifespan", "asgi": {"version": "3.0"}},
                lifespan_receive,
                lifespan_send,
            )
        )
        await asyncio.wait_for(startup_done.wait(), timeout=5.0)
        try:
            return await _call_asgi(
                app_lan,
                headers=[
                    (b"host", b"10.0.0.5:18081"),
                    (b"content-type", b"application/json"),
                    (b"accept", b"application/json, text/event-stream"),
                    (b"authorization", b"Bearer wildcard-secret"),
                ],
                body=init_body,
            )
        finally:
            shutdown_trigger.set()
            await asyncio.wait_for(lifespan_task, timeout=5.0)

    st_lan, _, lan_body = asyncio.run(_run_with_lifespan())
    assert st_lan == 200, (
        f"Expected 200 for allowed LAN host, got {st_lan}: {lan_body!r}"
    )
    assert "result" in json.loads(lan_body.decode("utf-8"))


# ---------------------------------------------------------------------------
# CLI JSON-only output, 32 KiB cap & error parity
# ---------------------------------------------------------------------------
def test_cli_query_json_output_and_budget_cap(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _MockBackendServer(_default_mock_handler) as mock_srv:
        base_args = [
            "query",
            "experiments",
            "--prom-url",
            mock_srv.base_url,
            "--tempo-url",
            mock_srv.base_url,
        ]
        assert (
            cli_main(
                [
                    *base_args,
                    "--max-response-bytes",
                    str(DEFAULT_MAX_RESPONSE_BYTES * 2),
                ]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert len(out.encode("utf-8")) <= DEFAULT_MAX_RESPONSE_BYTES
        parsed = json.loads(out)
        assert (
            parsed["experiments"][0]["project"] == "e2e-proj"
            and "response_bytes" not in parsed
        )

        assert cli_main([*base_args, "--max-response-bytes", "1"]) == 1
        assert "too small" in capsys.readouterr().err


def test_cli_error_contract_matches_mcp(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["query", "metrics", "--promql", "up", "--project", "p1"]) == 1
    assert "cannot be combined" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Review regression: B1 (32 KiB wire cap for UTF-8 JSON) & B2 (no raw factory export)
# ---------------------------------------------------------------------------
def test_b2_public_api_does_not_export_raw_create_mcp_server() -> None:
    assert (
        not hasattr(rl_insight_mcp, "create_mcp_server")
        and "create_mcp_server" not in rl_insight_mcp.__all__
    )


def test_b1_mcp_tool_text_enforces_32kib_hard_cap_with_chinese_records() -> None:
    chinese_series = [
        {
            "project": f"强化学习项目-{i:03d}",
            "experiment_name": f"中文实验记录-超长名称测试-{i:03d}-对照组",
        }
        for i in range(400)
    ]

    def handler(path: str, _params: dict[str, list[str]]):
        if path == "/api/v1/series":
            return _json_resp({"status": "success", "data": chinese_series})
        if path == "/api/search":
            return _json_resp({"traces": []})
        return 404, {}, b""

    with _MockBackendServer(handler) as srv:
        mcp = _create_mcp_server(
            QueryClient(prometheus_url=srv.base_url, tempo_url=srv.base_url)
        )
        result = asyncio.run(mcp.call_tool("list_experiments", {"limit": 400}))
        text = (result[0] if isinstance(result, tuple) else result)[0].text
        assert len(text.encode("utf-8")) <= DEFAULT_MAX_RESPONSE_BYTES
        parsed = json.loads(text)
        assert parsed["truncated"] is True and parsed["returned_experiments"] < 400


@pytest.mark.parametrize(
    "args", [[], ["query"], ["query", "traces"], ["mcp"], ["server"]]
)
def test_help_without_optional_imports(args):
    result = subprocess.run(
        [sys.executable, "-S", "-m", "rl_insight.cli", *args, "--help"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def _tool_json(server, name, **kwargs):
    result = asyncio.run(server.call_tool(name, kwargs))
    return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)


def test_scoped_discovery_empty_and_truncated_results():
    def handler(path, params):
        if path == "/api/v1/series":
            assert params["match[]"] == ['{project="p",experiment_name="e"}']
            return _json_resp(
                {
                    "status": "success",
                    "data": [{"__name__": "custom_a"}, {"__name__": "custom_b"}],
                }
            )
        if path == "/api/search":
            return _json_resp({"traces": []})
        return 503, {}, b"unavailable"

    with _MockBackendServer(handler) as srv:
        server = _create_mcp_server(
            QueryClient(prometheus_url=srv.base_url, tempo_url=srv.base_url)
        )
        scope = {"project": "p", "experiment_name": "e"}
        found = _tool_json(
            server, "query_metrics", discover_pattern="^custom_", limit=1, **scope
        )
        assert found["metrics"] == ["custom_a"] and found["truncated"]
        assert "metric_limit" in found["truncation_reasons"]
        empty = _tool_json(
            server, "query_metrics", discover_pattern="^missing", **scope
        )
        assert empty["metrics"] == [] and not empty["truncated"]
        assert _tool_json(server, "query_traces", **scope)["traces"] == []
        from mcp.server.fastmcp.exceptions import ToolError

        with pytest.raises(ToolError, match="503"):
            _tool_json(server, "query_metrics", metric="up")
        with pytest.raises(ToolError, match="503"):
            _tool_json(server, "query_traces", trace_id="abcdef1234567890")


def test_detail_pages_and_unlimited_cli(capsys):
    trace_id = "abcdef1234567890"
    spans = [
        {
            "traceId": trace_id,
            "spanId": f"{i:016x}",
            "name": "训练" * 100,
            "startTimeUnixNano": str(i + 1),
            "endTimeUnixNano": str(i + 2),
            "attributes": [],
        }
        for i in reversed(range(215))
    ]

    def handler(path, params):
        assert path == f"/api/traces/{trace_id}"
        return _json_resp({"batches": [{"scopeSpans": [{"spans": spans}]}]})

    with _MockBackendServer(handler) as srv:
        server = _create_mcp_server(QueryClient(tempo_url=srv.base_url))
        offset = 0
        ids = []
        while offset is not None:
            page = _tool_json(
                server,
                "query_traces",
                trace_id=trace_id,
                span_offset=offset,
                max_spans=200,
                max_response_bytes=999999,
            )
            assert (
                len(
                    json.dumps(page, ensure_ascii=False, separators=(",", ":")).encode()
                )
                <= 32768
            )
            assert page["span_offset"] == offset and page["returned_spans"] > 0
            ids.extend(s["span_id"] for s in page["spans"])
            offset = page["next_span_offset"]
            assert offset is None or offset == len(ids)
        assert ids == [f"{i:016x}" for i in range(215)]
        args = [
            "query",
            "traces",
            "--tempo-url",
            srv.base_url,
            "--trace-id",
            trace_id,
            "--max-spans",
            "200",
            "--span-offset",
            "1",
        ]
        assert cli_main(args) == 0
        out = capsys.readouterr().out
        assert len(out.encode()) > 32768 and json.loads(out)["next_span_offset"] == 201
        assert cli_main([*args, "--max-response-bytes", "40000"]) == 0
        assert 32768 < len(capsys.readouterr().out.encode()) <= 40000


def test_cli_yaml_and_flag_precedence(tmp_path, monkeypatch):
    config = tmp_path / "server.yaml"
    config.write_text(
        "prometheus:\n  prometheus_port: 9109\ntempo:\n  query_port: 3222\n"
    )
    calls = []

    def serve(**kwargs):
        calls.append(kwargs)
        return 0

    monkeypatch.setattr("rl_insight.mcp.server.serve_http", serve)
    assert (
        cli_main(
            ["mcp", "--config", str(config), "--tempo-url", "http://localhost:3333"]
        )
        == 0
    )
    assert calls[0]["prometheus_url"] == "http://127.0.0.1:9109"
    assert calls[0]["tempo_url"] == "http://localhost:3333"
    assert calls[0]["max_response_bytes"] == DEFAULT_MAX_RESPONSE_BYTES
