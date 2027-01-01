#!/usr/bin/env python3
# Copyright (c) 2026 verl-project authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify the rl-insight side of real Ascend training/inference runs.

Dashboard verification is unified: for every case the verifier loads the
bundled Grafana dashboard JSON, selects the panels that the scenario is
expected to populate, substitutes the dashboard variables, and executes the
panel's real Prometheus/Tempo queries.  A case only declares which dashboard
and which panels matter, not the metric names or trace attributes.

Two commands are provided:

``online``
    While the rl-insight stack is running, verify the server, Prometheus/Tempo
    targets, Grafana provisioning, and every required dashboard panel.  This is
    also reused after restarting the stack from a copied data directory.

``persisted``
    While the stack is stopped, inspect the data directory with the same
    offline reader as ``rl-insight server status`` and require the run to be
    present in both Prometheus and Tempo data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

DEFAULT_SERVER_URL = os.environ.get("RL_INSIGHT_SERVER_URL", "http://127.0.0.1:18080")
DEFAULT_PROMETHEUS_URL = os.environ.get(
    "RL_INSIGHT_PROMETHEUS_URL", "http://127.0.0.1:9090"
)
DEFAULT_TEMPO_URL = os.environ.get("RL_INSIGHT_TEMPO_URL", "http://127.0.0.1:3200")
DEFAULT_GRAFANA_URL = os.environ.get("RL_INSIGHT_GRAFANA_URL", "http://127.0.0.1:3000")

DASHBOARD_DIR = (
    Path(__file__).resolve().parents[3]
    / "rl_insight"
    / "config"
    / "services"
    / "grafana"
    / "dashboards"
)

# Dashboard verification defaults to every panel in the dashboard.  A case may
# only exclude panels explicitly in ``skip_panels`` with a non-empty reason for
# features that are not enabled in that scenario.  Normal PR CI validates that
# every skip entry names a real panel and carries a reason.
_SELECTOR_PANELS = {
    "$trainer_metric": "panel is driven by a user-selected metric variable, not a fixed workload output",
    "$selected_metrics": "panel is driven by a user-selected metric variable, not a fixed workload output",
}
_TRANSFER_QUEUE_PANELS = {
    "Controller Uptime": "TransferQueue is not enabled in this scenario",
    "Controller RSS Memory": "TransferQueue is not enabled in this scenario",
    "Active Partitions": "TransferQueue is not enabled in this scenario",
    "Global Indexes Allocated": "TransferQueue is not enabled in this scenario",
    "Reusable Indexes": "TransferQueue is not enabled in this scenario",
    "Controller Request Rate (per second)": "TransferQueue is not enabled in this scenario",
    "Controller Request Latency P50 / P99": "TransferQueue is not enabled in this scenario",
    "Samples per Partition": "TransferQueue is not enabled in this scenario",
    "Production Progress": "TransferQueue is not enabled in this scenario",
    "Consumption Progress": "TransferQueue is not enabled in this scenario",
    "Storage Utilization": "TransferQueue is not enabled in this scenario",
    "Active Keys per Storage Unit": "TransferQueue is not enabled in this scenario",
    "Storage Capacity vs Active Keys": "TransferQueue is not enabled in this scenario",
    "Storage Process RSS Memory": "TransferQueue is not enabled in this scenario",
    "Storage Request Rate (per second)": "TransferQueue is not enabled in this scenario",
    "Storage Request Latency P50 / P99": "TransferQueue is not enabled in this scenario",
    "Produced vs Cleared Samples (per second)": "TransferQueue is not enabled in this scenario",
    "Active Keys Delta (PUT - CLEAR accumulation)": "TransferQueue is not enabled in this scenario",
}
_SPEC_DECODE_PANELS = {
    "SpecDecoding: Accepted vs Drafted Throughput": "speculative decoding is not enabled in this scenario",
    "SpecDecoding: Draft Acceptance Rate": "speculative decoding is not enabled in this scenario",
    "SpecDecoding: Accepted vs Drafted Tokens": "speculative decoding is not enabled in this scenario",
    "SpecDecoding: Mean Acceptance Length": "speculative decoding is not enabled in this scenario",
}
_HARDWARE_PANELS = {
    "Node CPU Utilization": "hardware monitoring exporters are not enabled in this scenario",
    "Node Memory": "hardware monitoring exporters are not enabled in this scenario",
    "Node Network Throughput": "hardware monitoring exporters are not enabled in this scenario",
    "Node Disk": "hardware monitoring exporters are not enabled in this scenario",
    "NPU AI Core Utilization": "hardware monitoring exporters are not enabled in this scenario",
    "NPU HBM Utilization": "hardware monitoring exporters are not enabled in this scenario",
    "NPU HBM Used Memory": "hardware monitoring exporters are not enabled in this scenario",
    "NPU Power": "hardware monitoring exporters are not enabled in this scenario",
    "NPU Temperature": "hardware monitoring exporters are not enabled in this scenario",
    "NPU Health Status": "hardware monitoring exporters are not enabled in this scenario",
    "NPU HBM Bandwidth Utilization": "hardware monitoring exporters are not enabled in this scenario",
    "GPU Utilization": "hardware monitoring exporters are not enabled in this scenario",
    "GPU Memory Utilization": "hardware monitoring exporters are not enabled in this scenario",
    "GPU Memory Used": "hardware monitoring exporters are not enabled in this scenario",
    "GPU Power": "hardware monitoring exporters are not enabled in this scenario",
    "GPU Temperature": "hardware monitoring exporters are not enabled in this scenario",
    "Ray Actor Process CPU": "hardware monitoring exporters are not enabled in this scenario",
    "Ray Actor Process Memory": "hardware monitoring exporters are not enabled in this scenario",
    "Self Process CPU": "hardware monitoring exporters are not enabled in this scenario",
    "Self Process Memory": "hardware monitoring exporters are not enabled in this scenario",
}
_DIFFUSION_PANELS = {
    "Omni Diffusion: DiT Exec": "diffusion rollout is not used by the AR-only GSPO smoke",
    "Omni Diffusion: Exec Per Step": "diffusion rollout is not used by the AR-only GSPO smoke",
    "Omni Diffusion: Preprocess": "diffusion rollout is not used by the AR-only GSPO smoke",
    "Omni Diffusion: Postprocess": "diffusion rollout is not used by the AR-only GSPO smoke",
    "Omni Diffusion: Timing Breakdown (avg)": "diffusion rollout is not used by the AR-only GSPO smoke",
}
_EVALUATION_PANELS = {
    "Evaluation reward / score": "evaluation is disabled in this smoke scenario",
    "Evaluation response length mean": "evaluation is disabled in this smoke scenario",
    "Evaluation response length median": "evaluation is disabled in this smoke scenario",
    "Evaluation response length min": "evaluation is disabled in this smoke scenario",
    "Evaluation response length max": "evaluation is disabled in this smoke scenario",
    "Evaluation truncated ratio": "evaluation is disabled in this smoke scenario",
    "Evaluation constant-reward groups": "evaluation is disabled in this smoke scenario",
    "Evaluation prefix cache hit rate": "evaluation is disabled in this smoke scenario",
    "Evaluation cached tokens per sample": "evaluation is disabled in this smoke scenario",
    "Evaluation repetition fraction": "evaluation is disabled in this smoke scenario",
}

CASE_CONFIG: dict[str, dict[str, Any]] = {
    "verl_vllm": {
        "dashboard": "verl_trainer_v1_with_vllm_engine",
        "engine_job_regex": "vllm.*",
        "skip_panels": {
            **_TRANSFER_QUEUE_PANELS,
            **_SPEC_DECODE_PANELS,
            **_HARDWARE_PANELS,
            **_SELECTOR_PANELS,
            "Inference requests": "request-level inference tracing is not enabled in this scenario",
        },
    },
    "verl_sglang": {
        "dashboard": "verl_trainer_v1_with_sglang_engine",
        "engine_job_regex": "sglang.*",
        "skip_panels": {
            **_TRANSFER_QUEUE_PANELS,
            **_SELECTOR_PANELS,
        },
    },
    "uni_agent": {
        "dashboard": "agent_loop_trajectory",
        "engine_job_regex": None,
        "skip_panels": {},
    },
    "slime": {
        "dashboard": "slime_training_with_sglang",
        "engine_job_regex": "sglang",
        "skip_panels": {
            **_EVALUATION_PANELS,
        },
    },
    "verl_omni": {
        "dashboard": "verl_omni_trainer_v1_with_vllm_omni_engine",
        "engine_job_regex": "vllm_omni",
        "skip_panels": {
            **_HARDWARE_PANELS,
            **_DIFFUSION_PANELS,
            **_SELECTOR_PANELS,
        },
    },
    "quick_start_demo": {
        "dashboard": "quick_start_demo",
        "engine_job_regex": None,
        "skip_panels": {},
    },
}


class CheckReport:
    """Collect PASS/FAIL lines and optionally append them to a report file."""

    def __init__(self, report_path: Path | None = None) -> None:
        self.report_path = report_path
        self.lines: list[str] = []
        self.passed = 0
        self.failed: list[str] = []

    def check(self, name: str, fn: Callable[[], Any]) -> bool:
        try:
            detail = fn()
        except Exception as exc:  # noqa: BLE001 - report every verification failure
            self.failed.append(name)
            line = f"FAIL  {name} -- {type(exc).__name__}: {exc}"
            self._emit(line)
            return False
        self.passed += 1
        line = f"PASS  {name}"
        if detail:
            line += f" -- {detail}"
        self._emit(line)
        return True

    def info(self, line: str) -> None:
        self._emit(f"INFO  {line}")

    def _emit(self, line: str) -> None:
        print(line, flush=True)
        self.lines.append(line)

    def finish(self, command: str) -> int:
        total = self.passed + len(self.failed)
        self._emit(f"RESULT {command}: {self.passed}/{total} checks passed")
        if self.report_path is not None:
            self.report_path.parent.mkdir(parents=True, exist_ok=True)
            with self.report_path.open("a", encoding="utf-8") as stream:
                stream.write(f"\n===== verify_e2e.py {command} =====\n")
                stream.write("\n".join(self.lines))
                stream.write("\n")
        return 0 if not self.failed else 1


def _poll(
    fn: Callable[[], Any],
    *,
    timeout: float,
    description: str,
    interval: float = 5.0,
) -> Any:
    """Retry ``fn`` until it returns a truthy value or the deadline expires."""
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while True:
        try:
            value = fn()
            if value:
                return value
            last_error = AssertionError("no matching data yet")
        except Exception as exc:  # noqa: BLE001 - retry transient HTTP/query errors
            last_error = exc
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"{description} not ready after {timeout:.0f}s: {last_error}"
            ) from last_error
        time.sleep(interval)


def _get_json(
    url: str, *, params: dict[str, Any] | None = None, headers=None, timeout=20
):
    response = requests.get(url, params=params, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _client_headers() -> dict[str, str]:
    try:
        import rl_insight

        return {"X-RL-Insight-Client-Version": str(rl_insight.__version__)}
    except Exception:  # noqa: BLE001 - version header is best effort
        return {}


def _prom_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _parse_duration_seconds(value: str) -> int:
    match = re.fullmatch(r"(\d+)([smhd])", value.strip())
    if not match:
        raise ValueError(f"unsupported duration {value!r}; use e.g. 30m, 4h")
    amount = int(match.group(1))
    unit = match.group(2)
    return amount * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]


def _load_dashboard(title: str) -> dict[str, Any]:
    for path in sorted(DASHBOARD_DIR.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        spec = payload.get("spec", payload)
        if spec.get("title") == title:
            return spec
    raise FileNotFoundError(
        f"bundled dashboard {title!r} not found under {DASHBOARD_DIR}"
    )


def _panel_index(dashboard: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    panels: dict[str, list[dict[str, Any]]] = {}
    for element in dashboard.get("elements", {}).values():
        if element.get("kind") != "Panel":
            continue
        spec = element.get("spec", {})
        title = spec.get("title")
        if title:
            panels.setdefault(title, []).append(spec)
    return panels


class OnlineVerifier:
    def __init__(
        self,
        *,
        case: str,
        server_url: str,
        prometheus_url: str,
        tempo_url: str,
        grafana_url: str,
        project: str,
        experiment_prefix: str,
        range_seconds: int,
        range_label: str,
        wait_seconds: float,
    ) -> None:
        self.case = case
        self.config = CASE_CONFIG[case]
        self.server_url = server_url.rstrip("/")
        self.prometheus_url = prometheus_url.rstrip("/")
        self.tempo_url = tempo_url.rstrip("/")
        self.grafana_url = grafana_url.rstrip("/")
        self.project = project
        self.experiment_prefix = experiment_prefix
        self.range_seconds = range_seconds
        self.range_label = range_label
        self.wait_seconds = wait_seconds
        self.end_time = int(time.time())
        self.start_time = self.end_time - range_seconds
        self._datasources: dict[str, dict[str, Any]] | None = None
        self.dashboard = _load_dashboard(self.config["dashboard"])
        self.panels = _panel_index(self.dashboard)

    # ------------------------------------------------------------ Grafana API
    def _grafana_request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> Any:
        url = f"{self.grafana_url}{path}"
        response = requests.request(
            method, url, params=params, json=json_body, timeout=timeout
        )
        if response.status_code in (401, 403):
            user = os.environ.get("RL_INSIGHT_GRAFANA_USER", "admin")
            password = os.environ.get("RL_INSIGHT_GRAFANA_PASSWORD", "admin")
            response = requests.request(
                method,
                url,
                params=params,
                json=json_body,
                auth=(user, password),
                timeout=timeout,
            )
        response.raise_for_status()
        return response.json()

    def _ensure_datasources(self) -> dict[str, dict[str, Any]]:
        if self._datasources is None:
            items = self._grafana_request("GET", "/api/datasources")
            found: dict[str, dict[str, Any]] = {}
            for item in items:
                dtype = item.get("type")
                if dtype in ("prometheus", "tempo"):
                    found[dtype] = item
            for required in ("prometheus", "tempo"):
                assert required in found, (
                    f"Grafana {required} datasource missing: "
                    f"{[item.get('type') for item in items]}"
                )
            self._datasources = found
        return self._datasources

    def _ds_query(self, queries: list[dict[str, Any]]) -> dict[str, Any]:
        """Execute panel query models through Grafana's own /api/ds/query."""
        self._ensure_datasources()
        payload = self._grafana_request(
            "POST",
            "/api/ds/query",
            json_body={
                "queries": queries,
                "from": str(self.start_time * 1000),
                "to": str(self.end_time * 1000),
            },
            timeout=60.0,
        )
        results = payload.get("results")
        assert isinstance(results, dict), (
            f"Grafana /api/ds/query returned no results: {payload}"
        )
        for ref_id, result in results.items():
            if result.get("error"):
                raise AssertionError(
                    f"Grafana query {ref_id} failed: {result['error']}"
                )
            status = result.get("status")
            if status is not None and status != 200:
                raise AssertionError(
                    f"Grafana query {ref_id} returned status={status}: {result}"
                )
        return results

    @staticmethod
    def _frames_have_prometheus_data(result: dict[str, Any]) -> bool:
        for frame in result.get("frames") or []:
            fields = frame.get("schema", {}).get("fields") or []
            values = frame.get("data", {}).get("values") or []
            for index, field in enumerate(fields):
                if field.get("type") == "time" or index >= len(values):
                    continue
                for raw in values[index] or []:
                    try:
                        value = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        return True
        return False

    @staticmethod
    def _frames_have_tempo_data(result: dict[str, Any]) -> bool:
        for frame in result.get("frames") or []:
            values = frame.get("data", {}).get("values") or []
            for column in values:
                if isinstance(column, list) and any(
                    item is not None for item in column
                ):
                    return True
        return False

    def _prom_query(self, expr: str) -> dict[str, Any]:
        datasources = self._ensure_datasources()
        result = self._ds_query(
            [
                {
                    "refId": "A",
                    "datasource": {
                        "type": "prometheus",
                        "uid": datasources["prometheus"].get("uid"),
                    },
                    "expr": expr,
                    "range": False,
                    "instant": True,
                }
            ]
        )
        return result["A"]

    def _prom_values(self, expr: str) -> list[float]:
        result = self._prom_query(expr)
        values: list[float] = []
        for frame in result.get("frames") or []:
            fields = frame.get("schema", {}).get("fields") or []
            columns = frame.get("data", {}).get("values") or []
            for index, field in enumerate(fields):
                if field.get("type") == "time" or index >= len(columns):
                    continue
                for raw in columns[index] or []:
                    try:
                        value = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        values.append(value)
        return values

    def _labels(self) -> str:
        return (
            f'project="{_prom_escape(self.project)}", '
            f'experiment_name=~"{_prom_escape(self.experiment_prefix)}.*"'
        )

    # ------------------------------------------------------- dashboard vars
    def _discover_steps(self) -> list[str]:
        """Read the numeric global_steps values exposed by agent-loop metrics."""
        selector = f"rl_insight_monitor_agent_loop_run_info{{{self._labels()}}}"
        expr = (
            f"count by (global_steps) (last_over_time({selector}[{self.range_label}]))"
        )
        result = self._prom_query(expr)
        steps: list[str] = []
        for frame in result.get("frames") or []:
            for field in frame.get("schema", {}).get("fields") or []:
                labels = field.get("labels") or {}
                value = str(labels.get("global_steps", "")).strip()
                if value and value not in steps:
                    steps.append(value)
        return steps

    def _variables(self, step: str | None) -> dict[str, str]:
        escaped_project = _prom_escape(self.project)
        escaped_prefix = _prom_escape(self.experiment_prefix)
        variables = {
            "project": escaped_project,
            "experiment_name": escaped_prefix + ".*",
            "experiment": escaped_prefix + ".*",
            "interval": "1m",
            "__rate_interval": "1m",
            "__interval": "1m",
            "__range": self.range_label,
            "datasource": "prometheus",
            # Dimension filters that Grafana defaults to All for these panels.
            "vllm_model_name": ".*",
            "workerid": ".*",
            "replica": ".*",
            "trace_replica": ".*",
            "task_name": ".*",
            "op_type": ".*",
            "quantile": ".*",
            "node": ".*",
            "device_index": ".*",
            "sglang_model_name": ".*",
            "sglang_model": ".*",
            "sglang_replica": ".*",
            "omni_model_name": ".*",
            "stage": ".*",
            "session": ".*",
            "traj": ".*",
            "sample": ".*",
        }
        if step is not None:
            variables["step"] = step
        return variables

    _VAR_RE = re.compile(
        r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]+))?\}|\$([A-Za-z_][A-Za-z0-9_]*)"
    )

    def _substitute(self, text: str, variables: dict[str, str]) -> str:
        def replace(match: re.Match[str]) -> str:
            name = match.group(1) or match.group(3)
            if name not in variables:
                raise AssertionError(f"unresolved dashboard variable ${name}")
            return variables[name]

        return self._VAR_RE.sub(replace, text)

    def _panel_specs(self, panel_title: str) -> list[dict[str, Any]]:
        panels = self.panels.get(panel_title)
        if not panels:
            raise AssertionError(
                f"panel {panel_title!r} not found in dashboard "
                f"{self.config['dashboard']!r}"
            )
        return panels

    def _panel_uses_step(self, panel_title: str) -> bool:
        for panel in self._panel_specs(panel_title):
            for query in panel.get("data", {}).get("spec", {}).get("queries", []):
                inner = query.get("spec", {}).get("query", {}).get("spec", {})
                text = str(inner.get("expr") or inner.get("query") or "")
                if "$step" in text or "${step" in text:
                    return True
        return False

    def _build_ds_query(
        self,
        query: dict[str, Any],
        variables: dict[str, str],
        ref_id: str,
    ) -> tuple[str, dict[str, Any], str] | None:
        q = query.get("spec", {}).get("query", {})
        group = q.get("group")
        inner = dict(q.get("spec") or {})
        if group == "prometheus":
            expr = inner.get("expr") or inner.get("query")
            if not expr:
                return None
            expr = self._substitute(str(expr), variables)
            inner["expr"] = expr
            display = expr
        elif group == "tempo":
            traceql = inner.get("query") or inner.get("expr")
            if not traceql:
                return None
            traceql = self._substitute(str(traceql), variables)
            inner["query"] = traceql
            display = traceql
        else:
            return None
        datasource = self._ensure_datasources()[group]
        inner["datasource"] = {
            "type": group,
            "uid": datasource.get("uid"),
        }
        inner["refId"] = ref_id
        # Grafana's frontend always injects these; without maxDataPoints the
        # backend picks an unusably large step for long ranges and can drop
        # sparse series.
        inner["maxDataPoints"] = 1000
        inner["intervalMs"] = max(1000, int(self.range_seconds * 1000 / 1000))
        return group, inner, display

    def _evaluate_panel_spec(
        self,
        panel: dict[str, Any],
        variables: dict[str, str],
        panel_title: str,
    ) -> int:
        queries = panel.get("data", {}).get("spec", {}).get("queries", [])
        assert queries, f"panel {panel_title!r} has no queries"
        built: list[dict[str, Any]] = []
        groups: dict[str, str] = {}
        displays: dict[str, str] = {}
        for query in queries:
            if query.get("spec", {}).get("hidden"):
                continue
            ref_id = chr(ord("A") + len(built))
            built_query = self._build_ds_query(query, variables, ref_id)
            if built_query is None:
                continue
            group, payload, display = built_query
            groups[ref_id] = group
            displays[ref_id] = display
            built.append(payload)
        assert built, f"panel {panel_title!r} has no executable queries"
        results = self._ds_query(built)
        for ref_id, group in groups.items():
            result = results.get(ref_id)
            assert result is not None, (
                f"Grafana /api/ds/query returned no result for {ref_id} "
                f"in panel {panel_title!r}"
            )
            if group == "prometheus":
                assert self._frames_have_prometheus_data(result), (
                    f"Prometheus query {ref_id} returned no data: "
                    f"{displays[ref_id][:220]}"
                )
            else:
                assert self._frames_have_tempo_data(result), (
                    f"Tempo query {ref_id} returned no traces: {displays[ref_id][:220]}"
                )
        return len(built)

    def _check_panel(self, panel_title: str, steps: list[str]) -> str:
        panels = self._panel_specs(panel_title)
        uses_step = self._panel_uses_step(panel_title)
        if uses_step:
            if not steps:
                raise AssertionError(
                    "dashboard step variable has no value: Prometheus has no "
                    "non-empty global_steps label for this run"
                )
            candidates: list[str | None] = list(steps)
        else:
            candidates = [None]
        checked = 0
        for panel in panels:
            errors: list[str] = []
            succeeded = False
            for step in candidates:
                variables = self._variables(step)
                try:
                    checked += self._evaluate_panel_spec(panel, variables, panel_title)
                    succeeded = True
                    break
                except Exception as exc:  # noqa: BLE001 - try other step values
                    errors.append(f"step={step}: {type(exc).__name__}: {exc}")
            if not succeeded:
                raise AssertionError("; ".join(errors))
        return f"{checked} query(s) returned data via Grafana"

    # --------------------------------------------------------------- checks
    def check_server(self, report: CheckReport) -> None:
        def healthz() -> str:
            payload = _get_json(f"{self.server_url}/healthz", timeout=10)
            assert payload == {"status": "ok"}, payload
            return "status=ok"

        report.check("rl-insight server /healthz", healthz)

        def services() -> str:
            payload = _get_json(
                f"{self.server_url}/api/v1/services",
                headers=_client_headers(),
                timeout=10,
            )
            assert payload.get("status") == "ok", payload
            for key in ("prometheus_port", "otlp_port", "grafana_port"):
                assert payload.get(key), f"service {key} missing from {payload}"
            return (
                f"version={payload.get('server_version')} "
                f"prometheus={payload.get('prometheus_port')} "
                f"otlp={payload.get('otlp_port')} "
                f"grafana={payload.get('grafana_port')}"
            )

        report.check("rl-insight server /api/v1/services", services)

        def ready(url: str) -> str:
            def check_ready() -> bool:
                response = requests.get(url, timeout=10)
                assert response.ok, response.status_code
                return True

            _poll(
                check_ready,
                timeout=self.wait_seconds,
                description=f"{url} ready endpoint",
                interval=2.0,
            )
            return "ready"

        report.check(
            "Prometheus /-/ready",
            lambda: ready(f"{self.prometheus_url}/-/ready"),
        )
        report.check("Tempo /ready", lambda: ready(f"{self.tempo_url}/ready"))

        def grafana_health() -> str:
            payload = _get_json(f"{self.grafana_url}/api/health", timeout=10)
            assert payload.get("database") == "ok", payload
            return f"version={payload.get('version')} database=ok"

        report.check("Grafana /api/health", grafana_health)

    def check_targets(self, report: CheckReport) -> None:
        timeout = self.wait_seconds
        rng = self.range_label

        def trainer_target() -> str:
            expr = f'max_over_time(up{{job="trainer_metrics"}}[{rng}])'

            def all_up() -> list[float]:
                values = self._prom_values(expr)
                assert values, "no trainer_metrics scrape target found"
                assert all(value == 1.0 for value in values), values
                return values

            _poll(
                all_up,
                timeout=timeout,
                description="trainer_metrics scrape target",
            )
            return f"max_over_time(up)=1 over {rng}"

        report.check("Prometheus scraped trainer hub target", trainer_target)

        engine_job_regex = self.config.get("engine_job_regex")
        if not engine_job_regex:
            return

        def engine_target() -> str:
            expr = (
                f'max_over_time(up{{job=~"{engine_job_regex}", '
                f"{self._labels()}}}[{rng}])"
            )

            def all_targets_up() -> list[float]:
                values = self._prom_values(expr)
                assert values, "no engine scrape targets found"
                assert all(value == 1.0 for value in values), values
                return values

            values = _poll(
                all_targets_up,
                timeout=timeout,
                description=f"{self.case} engine scrape target",
            )
            return f"{len(values)} target(s), max_over_time(up)=1 over {rng}"

        report.check(
            f"Prometheus scraped {engine_job_regex} engine target(s)",
            engine_target,
        )

    def check_grafana(self, report: CheckReport) -> None:
        dashboard_title = self.config["dashboard"]
        skip_panels = self.config.get("skip_panels") or {}

        def dashboard_loaded() -> str:
            def find() -> list[dict[str, Any]]:
                items = self._grafana_request(
                    "GET", "/api/search", params={"type": "dash-db"}
                )
                return [item for item in items if item.get("title") == dashboard_title]

            matches = _poll(
                find,
                timeout=self.wait_seconds,
                description=f"Grafana dashboard {dashboard_title}",
            )
            item = matches[0]
            return (
                f"uid={item.get('uid')} folder={item.get('folderTitle')} "
                f"url={item.get('url')}"
            )

        report.check(f"Grafana provisioned {dashboard_title}", dashboard_loaded)

        def datasources() -> str:
            found = self._ensure_datasources()
            return (
                f"prometheus={found['prometheus'].get('name')} "
                f"tempo={found['tempo'].get('name')}"
            )

        report.check("Grafana has Prometheus and Tempo datasources", datasources)

        def skip_list_valid() -> str:
            unknown = sorted(title for title in skip_panels if title not in self.panels)
            empty = sorted(
                title
                for title, reason in skip_panels.items()
                if not isinstance(reason, str) or not reason.strip()
            )
            assert not unknown, f"skip_panels titles not found in dashboard: {unknown}"
            assert not empty, f"skip_panels entries missing a reason: {empty}"
            return f"{len(skip_panels)} panel(s) explicitly skipped"

        report.check(
            "Dashboard skip_panels list is explicit and valid", skip_list_valid
        )

        for title, reason in skip_panels.items():
            if title in self.panels:
                report.info(f"SKIP Dashboard panel: {title} -- {reason}")

        steps: list[str] = []
        if self.case == "uni_agent":
            try:
                steps = _poll(
                    self._discover_steps,
                    timeout=self.wait_seconds,
                    description="agent-loop global_steps label",
                )
                report.info(f"agent-loop dashboard step values: {steps}")
            except AssertionError as exc:
                report.info(str(exc))

        panel_titles = [title for title in self.panels if title not in skip_panels]
        report.info(
            f"checking {len(panel_titles)} dashboard panel(s) via Grafana; "
            f"explicitly skipped {len(skip_panels)}"
        )
        for panel_title in panel_titles:
            report.check(
                f"Dashboard panel: {panel_title}",
                lambda title=panel_title: self._check_panel(title, steps),
            )

    def run(self, report: CheckReport) -> None:
        skip_panels = self.config.get("skip_panels") or {}
        report.info(
            f"case={self.case} dashboard={self.config['dashboard']} "
            f"panels={len(self.panels)} skipped={len(skip_panels)}"
        )
        self.check_server(report)
        self.check_grafana(report)
        self.check_targets(report)


def _run_online(args: argparse.Namespace, report: CheckReport) -> None:
    verifier = OnlineVerifier(
        case=args.case,
        server_url=args.server_url,
        prometheus_url=args.prometheus_url,
        tempo_url=args.tempo_url,
        grafana_url=args.grafana_url,
        project=args.project,
        experiment_prefix=args.experiment_prefix,
        range_seconds=_parse_duration_seconds(args.range),
        range_label=args.range,
        wait_seconds=args.wait_seconds,
    )
    verifier.run(report)


def _run_persisted(args: argparse.Namespace, report: CheckReport) -> None:
    from rl_insight.utils.data_inspection import inspect_data_directory, print_summaries

    data_dir = Path(args.data_dir).expanduser().resolve()
    report.info(f"inspecting persisted data directory {data_dir}")

    def directory_layout() -> str:
        assert data_dir.is_dir(), f"missing data directory {data_dir}"
        missing = [
            name
            for name in ("prometheus", "tempo", "grafana", "targets")
            if not (data_dir / name).is_dir()
        ]
        assert not missing, f"missing subdirectories: {missing}"
        sizes = []
        for name in ("prometheus", "tempo", "grafana", "targets"):
            total = sum(
                path.stat().st_size
                for path in (data_dir / name).rglob("*")
                if path.is_file()
            )
            sizes.append(f"{name}={total / 1024 / 1024:.1f}MiB")
        return " ".join(sizes)

    report.check("data directory layout on disk", directory_layout)

    summaries = []

    def read_summaries() -> str:
        nonlocal summaries
        summaries = inspect_data_directory(data_dir)
        print_summaries(summaries)
        return f"{len(summaries)} experiment(s) found offline"

    if report.check("rl-insight offline data inspection", read_summaries):
        matching = [
            summary
            for summary in summaries
            if summary.project == args.project
            and summary.experiment_name.startswith(args.experiment_prefix)
        ]

        def matched() -> str:
            assert matching, (
                f"no persisted experiment matches project={args.project!r} "
                f"prefix={args.experiment_prefix!r}; found="
                f"{[(s.project, s.experiment_name) for s in summaries]}"
            )
            return ", ".join(
                f"{summary.project}/{summary.experiment_name}" for summary in matching
            )

        report.check("persisted experiment matches this CI run", matched)

        def prometheus_persisted() -> str:
            assert matching, "no matching experiment"
            missing = [
                summary.experiment_name
                for summary in matching
                if summary.prometheus is None
            ]
            assert not missing, f"Prometheus data missing for {missing}"
            return "; ".join(
                f"{summary.experiment_name}: "
                f"{summary.prometheus.start.isoformat()}..{summary.prometheus.end.isoformat()}"
                for summary in matching
            )

        report.check("Prometheus metrics persisted to disk", prometheus_persisted)

        def tempo_persisted() -> str:
            assert matching, "no matching experiment"
            missing = [
                summary.experiment_name for summary in matching if summary.tempo is None
            ]
            assert not missing, f"Tempo data missing for {missing}"
            return "; ".join(
                f"{summary.experiment_name}: "
                f"{summary.tempo.start.isoformat()}..{summary.tempo.end.isoformat()}"
                for summary in matching
            )

        report.check("Tempo traces persisted to disk", tempo_persisted)


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--case",
        choices=sorted(CASE_CONFIG),
        default=os.environ.get("RL_INSIGHT_CASE", "verl_vllm"),
    )
    parser.add_argument(
        "--project",
        default=os.environ.get("RL_INSIGHT_PROJECT", "rl-insight-verl-ascend"),
    )
    parser.add_argument(
        "--experiment-prefix",
        default=os.environ.get("RL_INSIGHT_EXPERIMENT_PREFIX", ""),
        help="Original experiment name prefix; rl-insight appends a per-execution suffix.",
    )
    default_report = os.environ.get("RL_INSIGHT_VERIFY_REPORT")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(default_report) if default_report else None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    online = subparsers.add_parser("online", help="verify the running rl-insight stack")
    _add_common_arguments(online)
    online.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    online.add_argument("--prometheus-url", default=DEFAULT_PROMETHEUS_URL)
    online.add_argument("--tempo-url", default=DEFAULT_TEMPO_URL)
    online.add_argument("--grafana-url", default=DEFAULT_GRAFANA_URL)
    online.add_argument(
        "--range", default="4h", help="time window covering the training run"
    )
    online.add_argument("--wait-seconds", type=float, default=180.0)

    persisted = subparsers.add_parser(
        "persisted", help="verify the stopped stack data directory"
    )
    _add_common_arguments(persisted)
    persisted.add_argument("--data-dir", required=True)

    args = parser.parse_args(argv)
    if not args.experiment_prefix:
        parser.error(
            "--experiment-prefix (or RL_INSIGHT_EXPERIMENT_PREFIX) is required"
        )

    report = CheckReport(args.report)
    if args.command == "online":
        _run_online(args, report)
    else:
        _run_persisted(args, report)
    return report.finish(args.command)


if __name__ == "__main__":
    sys.exit(main())
