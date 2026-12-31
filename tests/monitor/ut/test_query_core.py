# Copyright (c) 2026 verl-project authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Unit tests for rl_insight.query stdlib read-only query core."""

from __future__ import annotations

import http.server
import json
import threading
import urllib.parse
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing_extensions import Self

import pytest

from rl_insight.query import (
    DEFAULT_MAX_RESPONSE_BYTES,
    QueryClient,
    ReadOnlyBackendError,
    encode_json_bytes,
    enforce_json_budget,
    is_loopback_host,
)


def _json_resp(
    payload: Any, status: int = 200, headers: dict[str, str | None] | None = None
) -> tuple[int, dict[str, str | None], bytes]:
    hdrs: dict[str, str | None] = {"Content-Type": "application/json; charset=utf-8"}
    if headers:
        hdrs.update(headers)
    return status, hdrs, json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _otlp_attrs(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for k, v in mapping.items():
        val: dict[str, Any] = (
            {"intValue": str(v)}
            if isinstance(v, int) and not isinstance(v, bool)
            else {"doubleValue": v}
            if isinstance(v, float)
            else {"stringValue": str(v)}
        )
        out.append({"key": k, "value": val})
    return out


def _search_span(
    span_id: str,
    *,
    name: str = "step",
    start_ns: str = "1000000000",
    dur_ns: str = "10000000",
    attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "spanID": span_id,
        "name": name,
        "startTimeUnixNano": start_ns,
        "durationNanos": dur_ns,
        "attributes": _otlp_attrs(attrs or {}),
    }


def _search_trace(
    trace_id: str,
    spans: list[dict[str, Any]],
    *,
    matched: int | None = None,
    **extra: Any,
) -> dict[str, Any]:
    ss: dict[str, Any] = {"spans": spans}
    if matched is not None:
        ss["matched"] = matched
    return {"traceID": trace_id, "spanSets": [ss], **extra}


class _MockBackendServer:
    """Lightweight stdlib HTTP server for testing Prometheus/Tempo read-only clients."""

    def __init__(self, handler_fn) -> None:
        self._handler_fn = handler_fn
        self.requests: list[tuple[str, str, dict[str, list[str]]]] = []
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                outer.requests.append(("GET", parsed.path, params))
                status, headers, body = outer._handler_fn(parsed.path, params)
                self.send_response(status)
                for k, v in headers.items():
                    if v is not None:
                        self.send_header(k, v)
                if "Content-Length" not in headers and body is not None:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Gate 1 (B1): Cross-project same-name experiments & Tempo span.* alignment
# ---------------------------------------------------------------------------
def test_gate1_cross_project_experiments_and_suffix_preservation() -> None:
    def prom_handler(path: str, _params: dict[str, list[str]]):
        if path == "/api/v1/series":
            return _json_resp(
                {
                    "status": "success",
                    "data": [
                        {
                            "project": "proj-a",
                            "experiment_name": "run-01-20261221_1000",
                        },
                        {
                            "project": "proj-b",
                            "experiment_name": "run-01-20261221_1000",
                        },
                    ],
                }
            )
        return 404, {}, b"{}"

    def tempo_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/search":
            q = params.get("q", [""])[0]
            assert (
                "span.project" in q
                and "span.experiment_name" in q
                and "resource.experiment_name" not in q
            )
            sp = _search_span(
                "1111111111111111",
                attrs={"project": "proj-a", "experiment_name": "run-01-20261221_1000"},
            )
            return _json_resp({"traces": [_search_trace("aaaaaaaaaaaaaaaa", [sp])]})
        return 404, {}, b"{}"

    with (
        _MockBackendServer(prom_handler) as prom,
        _MockBackendServer(tempo_handler) as tempo,
    ):
        res = QueryClient(
            prometheus_url=prom.base_url, tempo_url=tempo.base_url
        ).list_experiments()
        exps = {(e["project"], e["experiment_name"]): e for e in res["experiments"]}
        assert exps[("proj-a", "run-01-20261221_1000")]["sources"] == [
            "prometheus",
            "tempo",
        ]
        assert exps[("proj-b", "run-01-20261221_1000")]["sources"] == ["prometheus"]


def test_b1_single_source_degradation_and_both_failed() -> None:
    prom_ok = lambda _p, _q: _json_resp(
        {"status": "success", "data": [{"project": "p1", "experiment_name": "e1"}]}
    )
    fail_500 = lambda _p, _q: (500, {"Content-Type": "text/plain"}, b"boom")

    with _MockBackendServer(prom_ok) as prom, _MockBackendServer(fail_500) as tempo:
        res = QueryClient(
            prometheus_url=prom.base_url, tempo_url=tempo.base_url
        ).list_experiments()
        assert res["source_status"] == {"prometheus": "ok", "tempo": "error"}
        assert len(res["experiments"]) == 1 and res["warnings"]

    with (
        _MockBackendServer(fail_500) as prom_bad,
        _MockBackendServer(fail_500) as tempo_bad,
        pytest.raises(ReadOnlyBackendError, match="Both Prometheus and Tempo failed"),
    ):
        QueryClient(
            prometheus_url=prom_bad.base_url, tempo_url=tempo_bad.base_url
        ).list_experiments()


# ---------------------------------------------------------------------------
# Gate 4 (B2): Zero-duration metric_log events
# ---------------------------------------------------------------------------
def test_gate4_metric_log_filtering_and_detail_recognition() -> None:
    def tempo_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/search":
            q = params.get("q", [""])[0]
            assert 'span."metric.name" = "loss"' in q and "span.global_step = 42" in q
            projection = q.partition("| select(")[2]
            assert (
                "span.global_step" in projection and 'span."metric.value"' in projection
            )
            spans = [
                _search_span(
                    "s_metric",
                    name="metric_log",
                    dur_ns="0",
                    attrs={
                        "monitor.trace_segment": "metric_log",
                        "metric.name": "loss",
                        "global_step": 42,
                        "metric.value": 0.125,
                        "project": "p",
                        "experiment_name": "e",
                    },
                ),
                _search_span(
                    "s_work",
                    name="actor_step",
                    attrs={"project": "p", "experiment_name": "e"},
                ),
            ]
            return _json_resp(
                {"traces": [_search_trace("1234567890abcdef", spans, matched=2)]}
            )
        if path == "/api/traces/1234567890abcdef":
            spans = [
                {
                    "traceId": "1234567890abcdef",
                    "spanId": "s_metric",
                    "name": "metric_log",
                    "startTimeUnixNano": "1000000000",
                    "endTimeUnixNano": "1000000000",
                    "attributes": _otlp_attrs(
                        {"monitor.trace_segment": "metric_log", "metric.name": "loss"}
                    ),
                },
                {
                    "traceId": "1234567890abcdef",
                    "spanId": "s_work",
                    "name": "actor_step",
                    "startTimeUnixNano": "1000000000",
                    "endTimeUnixNano": "1010000000",
                    "attributes": [],
                },
            ]
            return _json_resp(
                {
                    "batches": [
                        {
                            "resource": {"attributes": []},
                            "scopeSpans": [{"spans": spans}],
                        }
                    ]
                }
            )
        return 404, {}, b"{}"

    with _MockBackendServer(tempo_handler) as tempo:
        client = QueryClient(tempo_url=tempo.base_url)
        res_search = client.query_traces(metric_name="loss", global_step=42)
        assert "lanes" not in res_search
        by_id = {sp["span_id"]: sp for sp in res_search["traces"][0]["spans"]}
        assert by_id["s_metric"]["attributes"]["global_step"] == 42
        assert by_id["s_metric"]["attributes"]["metric.value"] == 0.125
        assert (
            by_id["s_metric"]["is_metric_log"] is True
            and by_id["s_work"]["is_metric_log"] is False
        )

        detail = client.query_traces(trace_id="1234567890abcdef")
        detail_by_id = {sp["span_id"]: sp for sp in detail["spans"]}
        assert set(detail_by_id) == {"s_metric", "s_work"}
        assert (
            detail_by_id["s_metric"]["is_metric_log"] is True
            and detail_by_id["s_work"]["is_metric_log"] is False
        )


# ---------------------------------------------------------------------------
# Gate 5 (B4): Upstream HTTP response exceeding 10 MiB (Content-Length + stream)
# ---------------------------------------------------------------------------
def test_gate5_upstream_response_cap_content_length_and_streaming() -> None:
    def handler(path: str, _params: dict[str, list[str]]):
        if path == "/api/v1/query":
            return (
                200,
                {
                    "Content-Type": "application/json",
                    "Content-Length": str(20 * 1024 * 1024),
                },
                b"{}",
            )
        if path == "/api/v1/series":
            big_body = (
                b'{"status":"success","data":['
                + (b'{"a":"' + b"x" * 2000 + b'"},') * 10
                + b"{}]}"
            )
            return 200, {"Content-Type": "application/json"}, big_body
        return 404, {}, b"{}"

    with _MockBackendServer(handler) as srv:
        with pytest.raises(ReadOnlyBackendError, match="Content-Length"):
            QueryClient(prometheus_url=srv.base_url).prometheus.query("up")
        with pytest.raises(
            ReadOnlyBackendError, match="exceeds hard cap|exceeded hard cap"
        ):
            QueryClient(
                prometheus_url=srv.base_url, max_upstream_bytes=4096
            ).prometheus.series(["up"])


# ---------------------------------------------------------------------------
# Gate 6 (B4): Chinese UTF-8 budget, optional limits and tiny budget rejection
# ---------------------------------------------------------------------------
def test_gate6_chinese_utf8_json_budget_and_optional_cap() -> None:
    items = [
        {
            "project": f"项目-{i}",
            "experiment_name": f"强化学习训练实验_{i}_" + ("中文测试" * 20),
        }
        for i in range(40)
    ]
    payload = {
        "experiments": items,
        "total_experiments": len(items),
        "returned_experiments": len(items),
        "truncated": False,
        "truncation_reasons": [],
    }
    trimmed = enforce_json_budget(payload, list_key="experiments", max_bytes=1024)
    raw_bytes = encode_json_bytes(trimmed)
    assert len(raw_bytes) <= 1024 and "response_bytes" not in trimmed
    assert (
        trimmed["truncated"] is True
        and "response_bytes_budget" in trimmed["truncation_reasons"]
    )
    parsed = json.loads(raw_bytes.decode("utf-8"))
    assert parsed["returned_experiments"] == len(parsed["experiments"])

    with pytest.raises(ValueError, match="too small"):
        enforce_json_budget(
            {"experiments": [{"project": "p", "experiment_name": "x" * 100}]},
            list_key="experiments",
            max_bytes=32,
        )
    with pytest.raises(ValueError, match="positive"):
        QueryClient(max_response_bytes=0)

    client_over = QueryClient(max_response_bytes=DEFAULT_MAX_RESPONSE_BYTES * 4)
    assert client_over.max_response_bytes == DEFAULT_MAX_RESPONSE_BYTES * 4
    assert (
        client_over._resolve_max_bytes(DEFAULT_MAX_RESPONSE_BYTES * 2)
        == DEFAULT_MAX_RESPONSE_BYTES * 2
    )


# ---------------------------------------------------------------------------
# Gate 9 (B5 & B6): 3xx redirect rejection, path allowlist, PromQL & 7d cap
# ---------------------------------------------------------------------------
def test_gate9_upstream_redirect_rejected_and_path_traversal_blocked() -> None:
    redirect = lambda _p, _q: (
        302,
        {"Location": "http://127.0.0.1:9090/api/v1/query"},
        b"",
    )
    with _MockBackendServer(redirect) as srv:
        client = QueryClient(prometheus_url=srv.base_url)
        with pytest.raises(ReadOnlyBackendError, match="302|redirect"):
            client.prometheus.query("up")
        for bad_path in ("/api/v1/admin/tsdb/delete_series", "/api/v1/../admin"):
            with pytest.raises(ReadOnlyBackendError, match="blocked disallowed"):
                client.prometheus.get_json(bad_path)


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({}, "Exactly one"),
        ({"metric": "up", "promql": "up"}, "Exactly one"),
        ({"metric": "up", "discover_pattern": ".*"}, "Exactly one"),
        (
            {"promql": "rate(http_requests_total[5m])", "project": "p1"},
            "cannot be combined",
        ),
        ({"promql": "up", "experiment_name": "exp1"}, "cannot be combined"),
    ],
)
def test_b6_promql_mutual_exclusion(kwargs: dict[str, Any], pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        QueryClient().query_metrics(**kwargs)


def test_b6_7d_window_clamp() -> None:
    prom_handler = lambda p, _q: (
        _json_resp(
            {"status": "success", "data": {"resultType": "matrix", "result": []}}
        )
        if p == "/api/v1/query_range"
        else (404, {}, b"{}")
    )
    with _MockBackendServer(prom_handler) as srv:
        end_ts = 1_700_000_000.0
        res = QueryClient(prometheus_url=srv.base_url).query_metrics(
            metric="up", start=end_ts - 30 * 86400.0, end=end_ts
        )
        assert (
            res["window_clamped"] is True
            and "time_window_clamped" in res["truncation_reasons"]
        )
        assert res["time_range"]["end"] - res["time_range"]["start"] == pytest.approx(
            7 * 86400.0
        )


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.0.0.42", True),
        ("::1", True),
        ("[::1]", True),
        ("localhost", True),
        ("0.0.0.0", False),
        ("::", False),
        ("192.168.1.10", False),
    ],
)
def test_loopback_detection_ipv4_and_ipv6(host: str, expected: bool) -> None:
    assert is_loopback_host(host) is expected


# ---------------------------------------------------------------------------
# Blocker #1 (B1): Full identity preserved before dedup (no suffix collision)
# ---------------------------------------------------------------------------
def test_blocker1_long_identity_not_truncated_before_dedup() -> None:
    prefix = "exp_" + ("x" * 260)
    exp_a, exp_b = prefix + "_A", prefix + "_B"
    prom_empty = lambda _p, _q: _json_resp({"status": "success", "data": []})

    def tempo_handler(path: str, _params: dict[str, list[str]]):
        if path == "/api/search":
            traces = [
                _search_trace(
                    "aaaa000000000001",
                    [
                        _search_span(
                            "s1",
                            name="rollout",
                            attrs={"project": "proj-long", "experiment_name": exp_a},
                        )
                    ],
                ),
                _search_trace(
                    "bbbb000000000002",
                    [
                        _search_span(
                            "s2",
                            name="rollout",
                            dur_ns="20000000",
                            attrs={"project": "proj-long", "experiment_name": exp_b},
                        )
                    ],
                ),
            ]
            return _json_resp({"traces": traces})
        return 404, {}, b"{}"

    with (
        _MockBackendServer(prom_empty) as prom,
        _MockBackendServer(tempo_handler) as tempo,
    ):
        client = QueryClient(prometheus_url=prom.base_url, tempo_url=tempo.base_url)
        assert {
            e["experiment_name"] for e in client.list_experiments()["experiments"]
        } == {exp_a, exp_b}
        res_traces = client.query_traces()
        assert (
            "...[truncated:"
            in res_traces["traces"][0]["spans"][0]["attributes"]["experiment_name"]
        )


# ---------------------------------------------------------------------------
# Tempo 2.6.1 TraceQL | select(...) projection & verbatim custom passthrough
# ---------------------------------------------------------------------------
def test_tempo_traceql_select_projection_and_custom_preservation() -> None:
    seen_queries: list[str] = []

    def tempo_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/search":
            seen_queries.append(params.get("q", [""])[0])
            spans = [
                _search_span(
                    "s_metric_zero",
                    name="custom_event",
                    start_ns="2000000000",
                    dur_ns="0",
                    attrs={
                        "project": "proj-x",
                        "experiment_name": "exp-x",
                        "metric.name": "reward/mean",
                    },
                ),
                _search_span(
                    "s_compute",
                    name="step_exec",
                    start_ns="2000000000",
                    dur_ns="25000000",
                    attrs={"project": "proj-x", "experiment_name": "exp-x"},
                ),
            ]
            return _json_resp(
                {"traces": [_search_trace("fedcba9876543210", spans, matched=2)]}
            )
        return 404, {}, b"{}"

    with _MockBackendServer(tempo_handler) as tempo:
        client = QueryClient(tempo_url=tempo.base_url)
        res_default = client.query_traces()
        q_default = seen_queries[-1]
        assert (
            q_default.startswith("{} | select(") and res_default["traceql"] == q_default
        )
        for field in (
            "span.project",
            "span.experiment_name",
            "span.state_lane_id",
            "span.state_name",
            "span.process_id",
            "span.rank",
            "span.replica",
            'span."monitor.trace_segment"',
            'span."metric.name"',
            "span.metric_name",
        ):
            assert field in q_default
        assert "span.lane_id" not in q_default
        assert 'span."monitor.lane_id"' not in q_default

        res_proj = client.query_traces(project="proj-x", start=0, end=10)
        assert (
            'span.project = "proj-x"' in seen_queries[-1]
            and "| select(" in seen_queries[-1]
        )
        by_id = {sp["span_id"]: sp for sp in res_proj["traces"][0]["spans"]}
        assert (
            by_id["s_metric_zero"]["is_metric_log"] is True
            and by_id["s_compute"]["is_metric_log"] is False
        )

        for custom_query in (
            "{} with(foo=0.5)",
            '{ name = "a | select(b)" }',
            "select(span.project)",
            '{ span.service = "actor" }',
            '  { span.service = "actor" }  ',
            '{ span.project = "proj-x" } | select(span.lane_id, span."metric.name")',
        ):
            res_custom = client.query_traces(traceql=custom_query)
            assert (
                seen_queries[-1] == custom_query
                and res_custom["traceql"] == custom_query
            )


# ---------------------------------------------------------------------------
# Review Round-1 Regressions (B1-B5 + PromQL scalar/string)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_cap", [10 * 1024 * 1024 + 1, 0])
def test_review_b1_upstream_cap_rejected(bad_cap: int) -> None:
    with pytest.raises(ValueError, match="max_upstream_bytes"):
        QueryClient(max_upstream_bytes=bad_cap)


def test_review_b2_direct_budget_ceiling() -> None:
    items = [
        {"project": "p", "experiment_name": f"e-{i}-" + ("x" * 1000)} for i in range(60)
    ]
    payload = {
        "experiments": items,
        "total_experiments": len(items),
        "returned_experiments": len(items),
        "truncated": False,
        "truncation_reasons": [],
    }
    trimmed = enforce_json_budget(payload, list_key="experiments", max_bytes=50_000)
    assert DEFAULT_MAX_RESPONSE_BYTES < len(encode_json_bytes(trimmed)) <= 50_000
    assert (
        trimmed["truncated"] is True
        and "response_bytes_budget" in trimmed["truncation_reasons"]
    )


def test_review_b3_span_dedup_same_trace_and_cross_trace_preservation() -> None:
    def tempo_handler(path: str, _params: dict[str, list[str]]):
        if path == "/api/search":
            dup = _search_span("shared_span_id", dur_ns="5000000")
            return _json_resp(
                {
                    "traces": [
                        {
                            "traceID": "1111111111111111",
                            "spanSets": [{"spans": [dup, dup]}],
                            "spanSet": {"spans": [dup]},
                        },
                        _search_trace("2222222222222222", [dup]),
                    ]
                }
            )
        if path == "/api/traces/1111111111111111":
            sp = {
                "traceId": "1111111111111111",
                "spanId": "shared_span_id",
                "name": "step",
                "startTimeUnixNano": "1000000000",
                "endTimeUnixNano": "1005000000",
                "attributes": [],
            }
            return _json_resp(
                {
                    "batches": [
                        {
                            "resource": {"attributes": []},
                            "scopeSpans": [{"spans": [sp, sp]}],
                        }
                    ]
                }
            )
        return 404, {}, b"{}"

    with _MockBackendServer(tempo_handler) as tempo:
        client = QueryClient(tempo_url=tempo.base_url)
        res_search = client.query_traces()
        assert len(res_search["traces"]) == 2
        assert (
            len(res_search["traces"][0]["spans"]) == 1
            and len(res_search["traces"][1]["spans"]) == 1
        )
        assert res_search["traces"][0]["spans"][0]["trace_id"] == "1111111111111111"
        assert res_search["traces"][1]["spans"][0]["trace_id"] == "2222222222222222"

        res_detail = client.query_traces(trace_id="1111111111111111")
        assert res_detail["total_spans"] == 1 and len(res_detail["spans"]) == 1


def test_review_b4_b5_and_promql_scalar_string() -> None:
    def prom_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/v1/series":
            return _json_resp(
                {
                    "status": "success",
                    "data": [
                        {
                            "__name__": "rl_loss",
                            "project": "p1",
                            "experiment_name": "run",
                        },
                        {
                            "__name__": "rl_reward",
                            "project": "p1",
                            "experiment_name": "run ",
                        },
                        {
                            "__name__": "rl_ignored",
                            "project": "   ",
                            "experiment_name": "run",
                        },
                    ],
                }
            )
        if path == "/api/v1/query":
            q = params.get("query", [""])[0]
            data = (
                {"resultType": "scalar", "result": [1700000000, "2"]}
                if q == "1+1"
                else {"resultType": "string", "result": [1700000000, "ok"]}
            )
            return _json_resp({"status": "success", "data": data})
        return 404, {}, b"{}"

    def tempo_handler(path: str, _params: dict[str, list[str]]):
        if path == "/api/search":
            spans = [
                _search_span("s1", attrs={"project": "p1", "experiment_name": "run"}),
                _search_span("s2", attrs={"project": "p1", "experiment_name": "run "}),
            ]
            return _json_resp({"traces": [_search_trace("3333333333333333", spans)]})
        return 404, {}, b"{}"

    with (
        _MockBackendServer(prom_handler) as prom,
        _MockBackendServer(tempo_handler) as tempo,
    ):
        client = QueryClient(prometheus_url=prom.base_url, tempo_url=tempo.base_url)
        with pytest.raises(ReadOnlyBackendError, match="blocked disallowed"):
            client.prometheus.get_json("/api/v1/label/__name__/values")
        assert client.query_metrics(discover_pattern="^rl_")["metrics"] == [
            "rl_ignored",
            "rl_loss",
            "rl_reward",
        ]
        assert {
            (e["project"], e["experiment_name"])
            for e in client.list_experiments()["experiments"]
        } == {("p1", "run"), ("p1", "run ")}

        res_scalar = client.query_metrics(promql="1+1")
        assert res_scalar["result_type"] == "scalar" and res_scalar["series"] == [
            {"metric": {}, "value": [1700000000, "2"]}
        ]
        res_str = client.query_metrics(promql='"ok"')
        assert res_str["result_type"] == "string" and res_str["series"] == [
            {"metric": {}, "value": [1700000000, "ok"]}
        ]


def test_b1_small_max_upstream_bytes_not_clamped_to_1024() -> None:
    def handler(path: str, _params: dict[str, list[str]]):
        if path == "/api/v1/query":
            body = b'{"status":"success"}'
            return (
                200,
                {"Content-Type": "application/json", "Content-Length": str(len(body))},
                body,
            )
        if path == "/api/v1/series":
            return (
                200,
                {"Content-Type": "application/json", "Content-Length": None},
                b"{}",
            )
        return 404, {}, b"{}"

    with _MockBackendServer(handler) as srv:
        client = QueryClient(prometheus_url=srv.base_url, max_upstream_bytes=1)
        assert (
            client.prometheus.max_upstream_bytes == 1
            and client.tempo.max_upstream_bytes == 1
        )
        with pytest.raises(
            ReadOnlyBackendError, match="Content-Length 20 exceeds hard cap of 1 bytes"
        ):
            client.prometheus.query("up")
        with pytest.raises(
            ReadOnlyBackendError, match="body exceeded hard cap of 1 bytes"
        ):
            client.prometheus.series(["up"])


def test_review_trace_search_dedup_detail_duration_and_malformed_spansets() -> None:
    def tempo_handler(path: str, _params: dict[str, list[str]]):
        if path == "/api/search":
            sp_a = {**_search_span("dup_sid", name="step"), "traceId": "inner_same"}
            sp_b = {**_search_span("dup_sid", name="step"), "traceId": "inner_same"}
            trace_a = _search_trace("outer_trace_a", [sp_a])
            trace_b = {
                "traceID": "outer_trace_b",
                "rootServiceName": "svc",
                "rootTraceName": "root",
                "startTimeUnixNano": "1000000000",
                "durationMs": 10,
                "spanSets": 1,
                "spanSet": {"spans": [sp_b], "matched": 1},
            }
            return _json_resp({"traces": [trace_a, trace_b]})
        if path == "/api/traces/deadbeef00000001":
            return _json_resp(
                {
                    "batches": [
                        {
                            "resource": {"attributes": []},
                            "scopeSpans": [
                                {
                                    "spans": [
                                        {
                                            "traceId": "deadbeef00000001",
                                            "spanId": "s0",
                                            "name": "ev",
                                            "startTimeUnixNano": "2000000000",
                                            "endTimeUnixNano": "2000000000",
                                            "durationNanos": "9000000",
                                            "attributes": [
                                                {
                                                    "key": "metric.name",
                                                    "value": {"stringValue": "loss"},
                                                }
                                            ],
                                        }
                                    ]
                                }
                            ],
                        }
                    ]
                }
            )
        return 404, {}, b"{}"

    with _MockBackendServer(tempo_handler) as tempo:
        client = QueryClient(tempo_url=tempo.base_url)
        search_res = client.query_traces()
        assert len(search_res["traces"]) == 2
        assert [len(t["spans"]) for t in search_res["traces"]] == [1, 1]
        assert [t["spans"][0]["trace_id"] for t in search_res["traces"]] == [
            "outer_trace_a",
            "outer_trace_b",
        ]

        detail_res = client.query_traces(trace_id="deadbeef00000001")
        assert len(detail_res["spans"]) == 1
        assert detail_res["spans"][0]["duration_ms"] == 0.0
        assert detail_res["spans"][0]["is_metric_log"] is True


@pytest.mark.parametrize("budget", [None, DEFAULT_MAX_RESPONSE_BYTES, 65536])
def test_trace_pages_cover_static_trace_exactly_once(monkeypatch, budget):
    client = QueryClient(max_response_bytes=budget)
    spans = [
        {
            "spanId": f"{i:04}",
            "startTimeUnixNano": str(i % 7),
            "attributes": _otlp_attrs({"message": "测试" * 80}),
        }
        for i in range(423)
    ]
    expected = [
        s["spanId"]
        for s in sorted(spans, key=lambda s: (int(s["startTimeUnixNano"]), s["spanId"]))
    ]

    def get_trace(*args, **kwargs):
        spans.reverse()
        return {"batches": [{"scopeSpans": [{"spans": spans + spans[:2]}]}]}

    monkeypatch.setattr(client.tempo, "get_trace", get_trace)
    seen = []
    offset = 0
    while offset is not None:
        page = client.query_traces(
            trace_id="abc",
            span_offset=offset,
            max_spans=500,
            max_response_bytes=1000000 if budget else None,
        )
        size = len(encode_json_bytes(page))
        if budget:
            assert size <= budget
        if not offset:
            if budget is None:
                assert page["returned_spans"] == 200 and size > 65536
            else:
                assert "response_bytes_budget" in page["truncation_reasons"]
                if budget == 65536:
                    assert size > DEFAULT_MAX_RESPONSE_BYTES
        assert page["span_offset"] == offset
        assert page["total_spans"] == len(expected)
        assert 0 < page["returned_spans"] == len(page["spans"]) <= 200
        seen.extend(s["span_id"] for s in page["spans"])
        offset = page["next_span_offset"]
        assert page["partial"] == (offset is not None)
        assert offset == (len(seen) if len(seen) < len(expected) else None)
    assert seen == expected


def test_trace_page_boundaries(monkeypatch):
    client = QueryClient()
    spans = [{"spanId": "a", "name": "x" * 40000}]
    monkeypatch.setattr(
        client.tempo,
        "get_trace",
        lambda *a, **kw: {"batches": [{"scopeSpans": [{"spans": spans}]}]},
    )
    with pytest.raises(ValueError, match="too small"):
        client.query_traces(trace_id="abc", max_response_bytes=32768)
    for offset in (1, 2):
        page = client.query_traces(trace_id="abc", span_offset=offset)
        assert page["spans"] == [] and page["next_span_offset"] is None


@pytest.mark.parametrize("selector", ["traceql", "trace_id"])
@pytest.mark.parametrize(
    "key",
    [
        "project",
        "experiment_name",
        "span_name",
        "trace_segment",
        "global_step",
        "metric_name",
        "service_name",
    ],
)
def test_trace_selectors_reject_structured_filters(selector, key):
    with pytest.raises(ValueError, match=key):
        QueryClient().query_traces(
            **{selector: "abc", key: 0 if key == "global_step" else "p"}
        )


@pytest.mark.parametrize(
    "args",
    [
        {"trace_id": "abc", "traceql": "{}"},
        {"trace_id": "abc", "start": 0},
        {"trace_id": "abc", "end": 1},
        {"trace_id": "abc", "lookback_seconds": 60},
        {"trace_id": "abc", "limit": 20},
        {"trace_id": "abc", "spss": 3},
        {"span_offset": 0},
        {"max_spans": 50},
        {"trace_id": " "},
        {"traceql": " "},
        {"trace_id": "abc", "span_offset": -1},
        {"trace_id": "abc", "span_offset": 1.5},
        {"trace_id": "abc", "span_offset": False},
        {"start": 0, "lookback_seconds": 1},
    ],
)
def test_invalid_trace_options(args):
    with pytest.raises(ValueError, match="cannot be combined|must"):
        QueryClient().query_traces(**args)


@pytest.mark.parametrize(
    "args",
    [
        {"metric": "up", "mode": "instant", "start": 0},
        {"promql": "up", "time": 0, "end": 5},
        {"metric": "up", "step": 5},
        {"metric": "up", "limit": 100},
        {"discover_pattern": ".*", "mode": "range"},
        {"discover_pattern": ".*", "max_series": 5},
    ],
)
def test_conflicting_metric_options(args):
    with pytest.raises(ValueError, match="cannot be combined"):
        QueryClient().query_metrics(**args)


def test_tempo_261_unnamed_match_and_protobuf_detail_ids():
    """Reduced Tempo 2.6.1 responses from a synthetic metric_log under train."""
    tid = "bee19745913745d88db03122f4dfee6b"
    attrs = _otlp_attrs(
        {
            "monitor.trace_segment": "metric_log",
            "metric.name": "loss",
            "global_step": 42,
            "metric.value": 0.375,
        }
    )
    match = {
        "spanID": "000000000000002a",
        "startTimeUnixNano": "1798707309720048000",
        "attributes": attrs,
    }
    span_set = {"spans": [match], "matched": 1}
    child = {
        "traceId": "vuGXRZE3RdiNsDEi9N/uaw==",
        "spanId": "AAAAAAAAACo=",
        "parentSpanId": "AAAAAAAAAAE=",
        "name": "metric_log",
        "startTimeUnixNano": match["startTimeUnixNano"],
        "endTimeUnixNano": match["startTimeUnixNano"],
        "attributes": attrs,
    }

    def handler(path, params):
        if path == "/api/search":
            return _json_resp(
                {
                    "traces": [
                        {
                            "traceID": tid,
                            "rootTraceName": "train",
                            "spanSet": span_set,
                            "spanSets": [span_set],
                        }
                    ]
                }
            )
        assert path == f"/api/traces/{tid}"
        return _json_resp({"batches": [{"scopeSpans": [{"spans": [child]}]}]})

    with _MockBackendServer(handler) as server:
        client = QueryClient(tempo_url=server.base_url)
        (trace,) = client.query_traces(
            project="sj",
            experiment_name="real",
            trace_segment="metric_log",
            global_step=42,
            metric_name="loss",
        )["traces"]
        (summary,) = trace["spans"]
        detail = client.query_traces(trace_id=trace["trace_id"])
        (span,) = detail["spans"]
    assert trace["root_trace_name"] == "train"
    assert summary["name"] == "" and span["name"] == "metric_log"
    assert summary["is_metric_log"] and span["is_metric_log"]
    assert summary["trace_id"] == detail["trace_id"] == span["trace_id"] == tid
    assert summary["span_id"] == span["span_id"] == match["spanID"]
    assert span["parent_span_id"] == "0000000000000001"


def test_detail_ids_normalized_before_dedup_and_sort(monkeypatch):
    client = QueryClient()
    spans = [
        {"spanId": value}
        for value in (
            "AAAAAAAAACo=",
            "000000000000002A",
            "000000000000000B",
            "bad!bad!bad=",
            "AAAAAAAAAAAAAAA=",
            "AAAAAAAAACp=",
            "opaque",
        )
    ]
    monkeypatch.setattr(
        client.tempo,
        "get_trace",
        lambda *a, **kw: {"batches": [{"scopeSpans": [{"spans": spans}]}]},
    )
    page = client.query_traces(trace_id="DEADBEEF00000001")
    assert page["trace_id"] == "deadbeef00000001"
    assert [span["span_id"] for span in page["spans"]] == [
        "000000000000000b",
        "000000000000002a",
        "AAAAAAAAAAAAAAA=",
        "AAAAAAAAACp=",
        "bad!bad!bad=",
        "opaque",
    ]
