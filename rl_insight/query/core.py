# Copyright (c) 2026 verl-project authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Read-only query core for RL-Insight (Prometheus + Tempo, stdlib only)."""

from __future__ import annotations

import base64
import binascii
import math
import re
import time as _time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from .budget import enforce_json_budget
from .client import (
    MAX_UPSTREAM_RESPONSE_BYTES,
    PrometheusReadOnlyClient,
    ReadOnlyBackendError,
    TempoReadOnlyClient,
)

DEFAULT_MAX_WINDOW_SECONDS = 7 * 24 * 3600  # 7d hard cap
DEFAULT_MAX_POINTS, HARD_MAX_POINTS = 120, 500
DEFAULT_MAX_SERIES, HARD_MAX_SERIES = 20, 100
DEFAULT_TRACE_LIMIT, HARD_TRACE_LIMIT = 20, 100
DEFAULT_MAX_SPANS, HARD_MAX_SPANS = 50, 200
DEFAULT_MAX_ATTR_CHARS, HARD_MAX_ATTR_CHARS = 256, 4096

_BARE_METRIC_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$", re.IGNORECASE)
_DURATION_MULTIPLIERS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_TRACE_SEARCH_SELECT_CLAUSE = (
    "| select("
    "span.project, span.experiment_name, span.state_lane_id, span.state_name, "
    'span.process_id, span.rank, span.replica, span."monitor.trace_segment", '
    'span."metric.name", span.metric_name, span.global_step, span."metric.value"'
    ")"
)


def _quote_ql(value: str) -> str:
    """Escape a string literal for PromQL / TraceQL double-quoted values."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _reject_conflicts(selector: str, **options: Any) -> None:
    conflicts = [key for key, value in options.items() if value is not None]
    if conflicts:
        raise ValueError(f"{selector} cannot be combined with {', '.join(conflicts)}")


def _clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(int(value), hi))


def _parse_timestamp(value: Any, *, field_name: str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError:
            pass
        iso = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso)
        except ValueError as exc:
            raise ValueError(f"invalid {field_name} timestamp: {value!r}") from exc
        return (
            dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        ).timestamp()
    raise ValueError(f"invalid {field_name} timestamp: {value!r}")


def _resolve_time_range(
    start: float | str | None,
    end: float | str | None,
    *,
    lookback_seconds: float | None = None,
    default_lookback_seconds: float = 3600.0,
    max_window_seconds: float | None = None,
) -> tuple[float, float, bool]:
    """Parse ``(start, end, window_clamped)`` from timestamps or lookback."""
    if start is not None and lookback_seconds is not None:
        raise ValueError("start cannot be combined with lookback_seconds")
    end_ts = (
        _parse_timestamp(end, field_name="end") if end is not None else _time.time()
    )
    if start is not None:
        start_ts = _parse_timestamp(start, field_name="start")
    elif lookback_seconds is not None:
        start_ts = end_ts - max(1.0, float(lookback_seconds))
    else:
        start_ts = end_ts - default_lookback_seconds
    if start_ts > end_ts:
        raise ValueError("start must be <= end")
    clamped = False
    if max_window_seconds is not None:
        max_win = max(
            60.0, min(float(max_window_seconds), float(DEFAULT_MAX_WINDOW_SECONDS))
        )
        if (end_ts - start_ts) > max_win:
            start_ts, clamped = end_ts - max_win, True
    return start_ts, end_ts, clamped


def _optional_time_range(
    start: float | str | None,
    end: float | str | None,
    lookback_seconds: float | None,
    *,
    max_window_seconds: float | None = None,
) -> tuple[float | None, float | None, bool]:
    if start is None and end is None and lookback_seconds is None:
        return None, None, False
    return _resolve_time_range(
        start,
        end,
        lookback_seconds=lookback_seconds,
        max_window_seconds=max_window_seconds,
    )


def _parse_duration_seconds(step: Any) -> float:
    if isinstance(step, (int, float)) and not isinstance(step, bool):
        val = float(step)
    elif isinstance(step, str) and (match := _DURATION_RE.match(step)):
        val = float(match.group(1)) * _DURATION_MULTIPLIERS[match.group(2).lower()]
    else:
        raise ValueError(f"invalid step duration: {step!r}")
    if val <= 0:
        raise ValueError(f"step must be positive, got {step!r}")
    return val


def _decode_otlp_value(raw: Any) -> Any:
    """Flatten an OTLP JSON AnyValue object into a compact Python scalar/list."""
    if not isinstance(raw, Mapping):
        return raw
    for key, conv in (
        ("stringValue", str),
        ("bytesValue", str),
        ("doubleValue", float),
        ("boolValue", bool),
    ):
        if key in raw:
            return conv(raw[key])
    if "intValue" in raw:
        try:
            return int(raw["intValue"])
        except (TypeError, ValueError):
            return str(raw["intValue"])
    if "arrayValue" in raw and isinstance(raw["arrayValue"], Mapping):
        return [_decode_otlp_value(v) for v in raw["arrayValue"].get("values") or []]
    if "kvlistValue" in raw and isinstance(raw["kvlistValue"], Mapping):
        return {
            str(i.get("key", "")): _decode_otlp_value(i.get("value"))
            for i in raw["kvlistValue"].get("values") or []
            if isinstance(i, Mapping)
        }
    return dict(raw)


def _decode_attrs(
    attrs: Any, *, max_attr_chars: int | None = DEFAULT_MAX_ATTR_CHARS
) -> tuple[dict[str, Any], int]:
    """Single-pass OTLP attribute decode with optional string truncation."""
    out: dict[str, Any] = {}
    truncated_count = 0
    if not isinstance(attrs, list):
        return out, truncated_count

    def _trim(val: Any) -> Any:
        nonlocal truncated_count
        if (
            max_attr_chars is not None
            and isinstance(val, str)
            and len(val) > max_attr_chars
        ):
            truncated_count += 1
            return val[:max_attr_chars] + f"...[truncated:{len(val)}chars]"
        return val

    for item in attrs:
        if not isinstance(item, Mapping) or not (key := str(item.get("key", ""))):
            continue
        val = _decode_otlp_value(item.get("value"))
        out[key] = (
            [_trim(elem) for elem in val] if isinstance(val, list) else _trim(val)
        )
    return out, truncated_count


def _downsample(values: list[Any], max_points: int) -> list[Any]:
    if len(values) <= max_points:
        return values
    if max_points <= 1:
        return [values[-1]]
    step = (len(values) - 1) / (max_points - 1)
    return [values[round(i * step)] for i in range(max_points)]


def _extract_span_sets(trace_summary: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Support both Tempo 2.6.1 ``spanSets`` (plural) and legacy ``spanSet`` (singular)."""
    raw_sets = trace_summary.get("spanSets")
    sets = (
        [s for s in raw_sets if isinstance(s, Mapping)]
        if isinstance(raw_sets, list)
        else []
    )
    if isinstance(trace_summary.get("spanSet"), Mapping):
        sets.append(trace_summary["spanSet"])
    return sets


def _prom_selectors(
    project: str | None, experiment_name: str | None, *, require_non_empty: bool = False
) -> list[str]:
    out: list[str] = []
    for label, val in (("project", project), ("experiment_name", experiment_name)):
        if val:
            out.append(f'{label}="{_quote_ql(val)}"')
        elif require_non_empty:
            out.append(f'{label}!=""')
    return out


def _is_metric_log_span(
    span_name: str, attrs: Mapping[str, Any], duration_ns: int
) -> bool:
    """Identify zero-duration metric_log events."""
    if (
        str(attrs.get("monitor.trace_segment", "")).strip() == "metric_log"
        or span_name == "metric_log"
    ):
        return True
    return duration_ns == 0 and ("metric.name" in attrs or "metric_name" in attrs)


def _tempo_id(value: str, *, trace: bool = False) -> str:
    """Normalize Tempo hex and OTLP protobuf JSON byte IDs without guessing opaque IDs."""
    widths = (8, 16) if trace else (8,)
    if (len(value) == 16 or (trace and len(value) == 32)) and re.fullmatch(
        r"[0-9a-fA-F]+", value
    ):
        return value.lower()
    if len(value) not in (12, 24) or not value.endswith("="):
        return value
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        return value
    if len(raw) in widths and base64.b64encode(raw).decode("ascii") == value:
        return raw.hex()
    return value


def _build_span_record(
    sp: Mapping[str, Any],
    *,
    trace_id: str,
    seen_spans: set[tuple[str, str]],
    max_attr_chars: int,
    resource_attrs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Deduplicate a Tempo span, decode attributes, compute timing, and build its output dict."""
    is_detail = resource_attrs is not None
    sp_tid = (
        _tempo_id(str(sp["traceId"]), trace=True)
        if is_detail and sp.get("traceId")
        else trace_id
    )
    sp_sid = _tempo_id(str(sp.get("spanID") or sp.get("spanId") or ""))
    if sp_sid:
        span_key = (sp_tid, sp_sid)
        if span_key in seen_spans:
            return None, 0
        seen_spans.add(span_key)
    attrs, sp_trunc = _decode_attrs(sp.get("attributes"), max_attr_chars=max_attr_chars)
    start_ns = int(sp.get("startTimeUnixNano") or 0)
    if is_detail:
        end_ns = int(sp.get("endTimeUnixNano") or start_ns)
        dur_ns = max(0, end_ns - start_ns)
    else:
        dur_ns = int(sp.get("durationNanos") or 0)
        end_ns = int(sp.get("endTimeUnixNano") or (start_ns + dur_ns))
        if dur_ns == 0 and end_ns > start_ns:
            dur_ns = end_ns - start_ns
        dur_ns = max(0, dur_ns)
    sp_name = str(sp.get("name") or "")
    record: dict[str, Any] = {
        "trace_id": sp_tid,
        "span_id": sp_sid,
        "name": sp_name,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "duration_ms": round(dur_ns / 1_000_000.0, 6),
        "is_metric_log": _is_metric_log_span(sp_name, attrs, dur_ns),
        "attributes": attrs,
    }
    if is_detail:
        record["parent_span_id"] = _tempo_id(str(sp.get("parentSpanId") or ""))
        record["resource_attributes"] = resource_attrs
    return record, sp_trunc


class QueryClient:
    """Unified read-only query client over Prometheus and Tempo."""

    def __init__(
        self,
        *,
        prometheus_url: str = "http://127.0.0.1:9090",
        tempo_url: str = "http://127.0.0.1:3200",
        timeout: float = 15.0,
        max_response_bytes: int | None = None,
        max_upstream_bytes: int = MAX_UPSTREAM_RESPONSE_BYTES,
    ) -> None:
        self.prometheus = PrometheusReadOnlyClient(
            prometheus_url, timeout=timeout, max_upstream_bytes=max_upstream_bytes
        )
        self.tempo = TempoReadOnlyClient(
            tempo_url, timeout=timeout, max_upstream_bytes=max_upstream_bytes
        )
        self.max_response_bytes = self._validate_budget(max_response_bytes)

    @staticmethod
    def _validate_budget(value: int | None) -> int | None:
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"max_response_bytes must be positive, got {value!r}")
        return value

    def _resolve_max_bytes(self, override: int | None) -> int | None:
        budget = self._validate_budget(override)
        if budget is None:
            return self.max_response_bytes
        if self.max_response_bytes is None:
            return budget
        return min(budget, self.max_response_bytes)

    def list_experiments(
        self,
        *,
        project: str | None = None,
        experiment_name: str | None = None,
        lookback_hours: float = 168.0,
        start: float | str | None = None,
        end: float | str | None = None,
        limit: int = 100,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> dict[str, Any]:
        eff_max_bytes = self._resolve_max_bytes(max_response_bytes)
        eff_limit = _clamp_int(limit, 1, 500)
        hours = max(0.05, min(float(lookback_hours), 720.0))
        start_ts, end_ts, _ = _resolve_time_range(
            start, end, default_lookback_seconds=hours * 3600.0
        )

        records: dict[tuple[str, str], dict[str, Any]] = {}
        warnings: list[str] = []
        source_status: dict[str, str] = {}

        def _record(proj: str, exp: str, source: str, count_key: str) -> None:
            if not proj.strip() or not exp.strip():
                return
            if (project and proj != project) or (
                experiment_name and exp != experiment_name
            ):
                return
            ent = records.setdefault(
                (proj, exp),
                {
                    "project": proj,
                    "experiment_name": exp,
                    "sources": set(),
                    "prometheus_series_count": 0,
                    "tempo_trace_count": 0,
                },
            )
            ent["sources"].add(source)
            ent[count_key] += 1

        # 1) Prometheus /api/v1/series
        prom_sel = _prom_selectors(project, experiment_name, require_non_empty=True)
        try:
            series_list = self.prometheus.series(
                ["{" + ",".join(prom_sel) + "}"],
                start=start_ts,
                end=end_ts,
                limit=min(eff_limit * 10, 5000),
                timeout=timeout,
            )
            source_status["prometheus"] = "ok"
            for labels in series_list:
                _record(
                    str(labels.get("project", "")),
                    str(labels.get("experiment_name", "")),
                    "prometheus",
                    "prometheus_series_count",
                )
        except ReadOnlyBackendError as exc:
            source_status["prometheus"] = "error"
            warnings.append(str(exc))

        # 2) Tempo /api/search using span.project and span.experiment_name
        tempo_preds = [
            f'span.project = "{_quote_ql(project)}"'
            if project
            else 'span.project != ""',
            f'span.experiment_name = "{_quote_ql(experiment_name)}"'
            if experiment_name
            else 'span.experiment_name != ""',
        ]
        traceql = (
            "{ "
            + " && ".join(tempo_preds)
            + " } | select(span.project, span.experiment_name)"
        )
        try:
            tempo_resp = self.tempo.search(
                traceql,
                start=int(start_ts),
                end=int(end_ts),
                limit=min(eff_limit * 5, 500),
                spss=1,
                timeout=timeout,
            )
            source_status["tempo"] = "ok"
            for trace in tempo_resp.get("traces") or []:
                if not isinstance(trace, Mapping):
                    continue
                pairs_in_trace: set[tuple[str, str]] = set()
                for span_set in _extract_span_sets(trace):
                    for span in span_set.get("spans") or []:
                        if not isinstance(span, Mapping):
                            continue
                        # Preserve full identity fields before deduplication.
                        attrs, _ = _decode_attrs(
                            span.get("attributes"), max_attr_chars=None
                        )
                        proj, exp = (
                            str(attrs.get("project", "")),
                            str(attrs.get("experiment_name", "")),
                        )
                        if proj.strip() and exp.strip():
                            pairs_in_trace.add((proj, exp))
                for proj, exp in pairs_in_trace:
                    _record(proj, exp, "tempo", "tempo_trace_count")
        except ReadOnlyBackendError as exc:
            source_status["tempo"] = "error"
            warnings.append(str(exc))

        if all(status == "error" for status in source_status.values()):
            raise ReadOnlyBackendError(
                "Both Prometheus and Tempo failed: " + "; ".join(warnings)
            )

        sorted_items = [
            {**item, "sources": sorted(item["sources"])}
            for _, item in sorted(records.items())
        ]
        total_experiments = len(sorted_items)
        truncation_reasons = (
            ["experiment_limit"] if total_experiments > eff_limit else []
        )
        sorted_items = sorted_items[:eff_limit]
        result: dict[str, Any] = {
            "experiments": sorted_items,
            "total_experiments": total_experiments,
            "returned_experiments": len(sorted_items),
            "time_range": {"start": int(start_ts), "end": int(end_ts)},
            "source_status": source_status,
            "truncated": bool(truncation_reasons),
            "truncation_reasons": truncation_reasons,
        }
        if warnings:
            result["warnings"] = warnings
        return enforce_json_budget(
            result, list_key="experiments", max_bytes=eff_max_bytes
        )

    def query_metrics(
        self,
        *,
        metric: str | None = None,
        promql: str | None = None,
        discover_pattern: str | None = None,
        project: str | None = None,
        experiment_name: str | None = None,
        mode: str | None = None,
        time: float | str | None = None,
        start: float | str | None = None,
        end: float | str | None = None,
        lookback_seconds: float | None = None,
        step: float | str | None = None,
        max_points: int | None = None,
        max_series: int | None = None,
        max_window_seconds: float | None = None,
        limit: int | None = None,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> dict[str, Any]:
        eff_max_bytes = self._resolve_max_bytes(max_response_bytes)
        provided = [
            name
            for name, val in (
                ("metric", metric),
                ("promql", promql),
                ("discover_pattern", discover_pattern),
            )
            if val is not None and str(val).strip() != ""
        ]
        if len(provided) != 1:
            raise ValueError(
                "Exactly one of 'metric', 'promql', or 'discover_pattern' must be provided "
                f"(got {provided or 'none'})."
            )
        if provided[0] == "promql" and (
            project is not None or experiment_name is not None
        ):
            raise ValueError(
                "'project' and 'experiment_name' cannot be combined with raw 'promql'."
            )
        if provided[0] == "discover_pattern":
            _reject_conflicts(
                "discover_pattern",
                mode=mode,
                time=time,
                step=step,
                max_points=max_points,
                max_series=max_series,
            )
            return self._discover_metrics(
                project=project,
                experiment_name=experiment_name,
                discover_pattern=str(discover_pattern).strip(),
                start=start,
                end=end,
                lookback_seconds=lookback_seconds,
                max_window_seconds=DEFAULT_MAX_WINDOW_SECONDS
                if max_window_seconds is None
                else max_window_seconds,
                limit=100 if limit is None else limit,
                timeout=timeout,
                max_bytes=eff_max_bytes,
            )

        _reject_conflicts("metric or promql", limit=limit)
        if provided[0] == "metric":
            raw_metric = str(metric).strip()
            if not _BARE_METRIC_RE.match(raw_metric):
                raise ValueError(
                    f"invalid bare metric name {raw_metric!r}; use 'promql' for expressions."
                )
            selectors = _prom_selectors(project, experiment_name)
            effective_promql = (
                f"{raw_metric}{{{','.join(selectors)}}}" if selectors else raw_metric
            )
        else:
            effective_promql = str(promql).strip()

        inferred_mode = mode or (
            "range"
            if (start is not None or end is not None or lookback_seconds is not None)
            else "instant"
        )
        eff_max_series = _clamp_int(
            DEFAULT_MAX_SERIES if max_series is None else max_series, 1, HARD_MAX_SERIES
        )
        eff_max_points = _clamp_int(
            DEFAULT_MAX_POINTS if max_points is None else max_points, 1, HARD_MAX_POINTS
        )

        if inferred_mode == "instant":
            _reject_conflicts(
                "instant",
                start=start,
                end=end,
                lookback_seconds=lookback_seconds,
                step=step,
                max_window_seconds=max_window_seconds,
            )
            eval_ts = (
                _parse_timestamp(time, field_name="time") if time is not None else None
            )
            data = self.prometheus.query(
                effective_promql, query_time=eval_ts, timeout=timeout
            )
            return self._format_metric_result(
                mode="instant",
                promql=effective_promql,
                data=data,
                max_series=eff_max_series,
                max_points=eff_max_points,
                extra_meta={"time": eval_ts} if eval_ts is not None else {},
                truncation_reasons=[],
                max_bytes=eff_max_bytes,
            )

        if inferred_mode == "range":
            _reject_conflicts("range", time=time)
            start_ts, end_ts, window_clamped = _resolve_time_range(
                start,
                end,
                lookback_seconds=lookback_seconds,
                max_window_seconds=DEFAULT_MAX_WINDOW_SECONDS
                if max_window_seconds is None
                else max_window_seconds,
            )
            truncation_reasons = ["time_window_clamped"] if window_clamped else []
            duration = max(1.0, end_ts - start_ts)
            min_step = max(1, math.ceil(duration / eff_max_points))
            step_adjusted = False
            if step is None:
                eff_step_seconds = float(min_step)
            else:
                requested_step = _parse_duration_seconds(step)
                if duration / requested_step > eff_max_points:
                    eff_step_seconds, step_adjusted = float(min_step), True
                    truncation_reasons.append("step_auto_increased")
                else:
                    eff_step_seconds = requested_step
            step_str = (
                f"{int(eff_step_seconds)}s"
                if eff_step_seconds.is_integer()
                else f"{eff_step_seconds:.3f}s"
            )
            data = self.prometheus.query_range(
                effective_promql,
                start=start_ts,
                end=end_ts,
                step=step_str,
                timeout=timeout,
            )
            return self._format_metric_result(
                mode="range",
                promql=effective_promql,
                data=data,
                max_series=eff_max_series,
                max_points=eff_max_points,
                extra_meta={
                    "time_range": {"start": start_ts, "end": end_ts},
                    "step": step_str,
                    "step_adjusted": step_adjusted,
                    "window_clamped": window_clamped,
                },
                truncation_reasons=truncation_reasons,
                max_bytes=eff_max_bytes,
            )

        raise ValueError(f"Unsupported query_metrics mode: {inferred_mode!r}")

    def _discover_metrics(
        self,
        *,
        project: str | None,
        experiment_name: str | None,
        discover_pattern: str,
        start: float | str | None,
        end: float | str | None,
        lookback_seconds: float | None,
        max_window_seconds: float,
        limit: int,
        timeout: float | None,
        max_bytes: int | None,
    ) -> dict[str, Any]:
        eff_limit = _clamp_int(limit, 1, 500)
        label_parts = _prom_selectors(project, experiment_name)
        matchers = (
            ["{" + ",".join(label_parts) + "}"] if label_parts else ['{__name__=~".+"}']
        )
        start_ts, end_ts, clamped = _optional_time_range(
            start, end, lookback_seconds, max_window_seconds=max_window_seconds
        )
        truncation_reasons = ["time_window_clamped"] if clamped else []
        series_list = self.prometheus.series(
            matchers, start=start_ts, end=end_ts, timeout=timeout
        )
        names = {
            str(s["__name__"])
            for s in series_list
            if isinstance(s, Mapping) and s.get("__name__")
        }
        try:
            pattern_re = re.compile(discover_pattern)
        except re.error as exc:
            raise ValueError(
                f"invalid discover_pattern regex {discover_pattern!r}: {exc}"
            ) from exc
        matched = sorted(n for n in names if pattern_re.search(n))
        total_metrics = len(matched)
        if total_metrics > eff_limit:
            matched = matched[:eff_limit]
            truncation_reasons.append("metric_limit")
        return enforce_json_budget(
            {
                "mode": "discover",
                "discover_pattern": discover_pattern,
                "metrics": matched,
                "total_metrics": total_metrics,
                "returned_metrics": len(matched),
                "truncated": bool(truncation_reasons),
                "truncation_reasons": truncation_reasons,
            },
            list_key="metrics",
            max_bytes=max_bytes,
        )

    def _format_metric_result(
        self,
        *,
        mode: str,
        promql: str,
        data: Mapping[str, Any],
        max_series: int,
        max_points: int,
        extra_meta: dict[str, Any],
        truncation_reasons: list[str],
        max_bytes: int | None,
    ) -> dict[str, Any]:
        raw_results = data.get("result")
        result_type = str(data.get("resultType") or "")
        reasons = list(truncation_reasons)
        series_out: list[dict[str, Any]] = []
        total_series = 0
        if (
            result_type in {"scalar", "string"}
            and isinstance(raw_results, list)
            and len(raw_results) == 2
        ):
            total_series = 1
            series_out.append({"metric": {}, "value": raw_results})
        elif isinstance(raw_results, list):
            total_series = len(raw_results)
            if total_series > max_series:
                raw_results = raw_results[:max_series]
                if "max_series" not in reasons:
                    reasons.append("max_series")
            for item in raw_results:
                if not isinstance(item, Mapping):
                    continue
                labels = dict(item.get("metric") or {})
                if isinstance(item.get("values"), list):
                    vals = item["values"]
                    if len(vals) > max_points:
                        vals = _downsample(vals, max_points)
                        if "max_points" not in reasons:
                            reasons.append("max_points")
                    series_out.append({"metric": labels, "values": vals})
                elif "value" in item:
                    series_out.append({"metric": labels, "value": item["value"]})

        return enforce_json_budget(
            {
                "mode": mode,
                "promql": promql,
                "result_type": result_type,
                "series": series_out,
                "total_series": total_series,
                "returned_series": len(series_out),
                "truncated": bool(reasons),
                "truncation_reasons": reasons,
                **extra_meta,
            },
            list_key="series",
            max_bytes=max_bytes,
        )

    def query_traces(
        self,
        *,
        trace_id: str | None = None,
        traceql: str | None = None,
        project: str | None = None,
        experiment_name: str | None = None,
        span_name: str | None = None,
        trace_segment: str | None = None,
        global_step: int | None = None,
        metric_name: str | None = None,
        service_name: str | None = None,
        start: float | str | None = None,
        end: float | str | None = None,
        lookback_seconds: float | None = None,
        limit: int | None = None,
        spss: int | None = None,
        max_spans: int | None = None,
        span_offset: int | None = None,
        max_attr_chars: int = DEFAULT_MAX_ATTR_CHARS,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> dict[str, Any]:
        eff_max_bytes = self._resolve_max_bytes(max_response_bytes)
        eff_max_attr_chars = _clamp_int(max_attr_chars, 16, HARD_MAX_ATTR_CHARS)

        filters = {
            "project": project,
            "experiment_name": experiment_name,
            "span_name": span_name,
            "trace_segment": trace_segment,
            "global_step": global_step,
            "metric_name": metric_name,
            "service_name": service_name,
        }
        if trace_id is not None:
            if not str(trace_id).strip():
                raise ValueError("trace_id must not be blank")
            _reject_conflicts(
                "trace_id",
                traceql=traceql,
                start=start,
                end=end,
                lookback_seconds=lookback_seconds,
                limit=limit,
                spss=spss,
                **filters,
            )
            if span_offset is not None and (
                type(span_offset) is not int or span_offset < 0
            ):
                raise ValueError("span_offset must be a non-negative integer")
            return self._get_trace_detail(
                str(trace_id).strip().lower(),
                span_offset=span_offset or 0,
                max_spans=_clamp_int(
                    DEFAULT_MAX_SPANS if max_spans is None else max_spans,
                    1,
                    HARD_MAX_SPANS,
                ),
                max_attr_chars=eff_max_attr_chars,
                timeout=timeout,
                max_bytes=eff_max_bytes,
            )

        _reject_conflicts("trace search", max_spans=max_spans, span_offset=span_offset)
        eff_limit = _clamp_int(
            DEFAULT_TRACE_LIMIT if limit is None else limit, 1, HARD_TRACE_LIMIT
        )
        eff_spss = _clamp_int(3 if spss is None else spss, 1, 20)
        if traceql is not None:
            if not str(traceql).strip():
                raise ValueError("traceql must not be blank")
            _reject_conflicts("traceql", **filters)
            eff_traceql = str(traceql)
        else:
            preds = [
                p
                for p in (
                    f'span.project = "{_quote_ql(project)}"' if project else None,
                    f'span.experiment_name = "{_quote_ql(experiment_name)}"'
                    if experiment_name
                    else None,
                    f'name = "{_quote_ql(span_name)}"' if span_name else None,
                    f'span."monitor.trace_segment" = "{_quote_ql(trace_segment)}"'
                    if trace_segment
                    else None,
                    f"span.global_step = {int(global_step)}"
                    if global_step is not None
                    else None,
                    f'span."metric.name" = "{_quote_ql(metric_name)}"'
                    if metric_name
                    else None,
                    f'resource.service.name = "{_quote_ql(service_name)}"'
                    if service_name
                    else None,
                )
                if p
            ]
            base_traceql = "{ " + " && ".join(preds) + " }" if preds else "{}"
            eff_traceql = f"{base_traceql} {_TRACE_SEARCH_SELECT_CLAUSE}"

        start_ts, end_ts, _ = _optional_time_range(start, end, lookback_seconds)
        raw = self.tempo.search(
            eff_traceql,
            start=int(start_ts) if start_ts is not None else None,
            end=int(end_ts) if end_ts is not None else None,
            limit=eff_limit,
            spss=eff_spss,
            timeout=timeout,
        )
        raw_traces = raw.get("traces") or []
        partial = isinstance(raw_traces, list) and len(raw_traces) >= eff_limit
        traces_out: list[dict[str, Any]] = []
        seen_spans: set[tuple[str, str]] = set()
        attr_truncations = 0

        for trace in raw_traces:
            if not isinstance(trace, Mapping):
                continue
            tid = _tempo_id(
                str(trace.get("traceID") or trace.get("traceId") or ""), trace=True
            )
            root_name = str(trace.get("rootTraceName") or "")
            matched_spans: list[dict[str, Any]] = []
            for span_set in _extract_span_sets(trace):
                ss_spans = span_set.get("spans") or []
                if isinstance(span_set.get("matched"), int) and span_set[
                    "matched"
                ] > len(ss_spans):
                    partial = True
                for sp in ss_spans:
                    if not isinstance(sp, Mapping):
                        continue
                    rec, sp_trunc = _build_span_record(
                        sp,
                        trace_id=tid,
                        seen_spans=seen_spans,
                        max_attr_chars=eff_max_attr_chars,
                    )
                    if rec is not None:
                        attr_truncations += sp_trunc
                        matched_spans.append(rec)
            traces_out.append(
                {
                    "trace_id": tid,
                    "root_service_name": str(trace.get("rootServiceName") or ""),
                    "root_trace_name": root_name,
                    "start_time_ns": int(trace.get("startTimeUnixNano") or 0),
                    "duration_ms": trace.get("durationMs"),
                    "spans": matched_spans,
                }
            )

        truncation_reasons = (
            ["attribute_value_truncated"] if attr_truncations > 0 else []
        )
        result: dict[str, Any] = {
            "mode": "search",
            "traceql": eff_traceql,
            "traces": traces_out,
            "returned_traces": len(traces_out),
            "partial": partial,
            "truncated": bool(truncation_reasons),
            "truncation_reasons": truncation_reasons,
        }
        if start_ts is not None and end_ts is not None:
            result["time_range"] = {"start": start_ts, "end": end_ts}
        return enforce_json_budget(result, list_key="traces", max_bytes=eff_max_bytes)

    def _get_trace_detail(
        self,
        trace_id: str,
        *,
        max_spans: int,
        span_offset: int,
        max_attr_chars: int,
        timeout: float | None,
        max_bytes: int | None,
    ) -> dict[str, Any]:
        raw = self.tempo.get_trace(trace_id, timeout=timeout)
        spans_out: list[dict[str, Any]] = []
        seen_spans: set[tuple[str, str]] = set()
        attr_truncations = total_spans = 0

        for batch in raw.get("batches") or []:
            if not isinstance(batch, Mapping):
                continue
            res_obj = batch.get("resource")
            resource_attrs, res_trunc = _decode_attrs(
                res_obj.get("attributes") if isinstance(res_obj, Mapping) else None,
                max_attr_chars=max_attr_chars,
            )
            attr_truncations += res_trunc
            for scope_span in batch.get("scopeSpans") or []:
                if not isinstance(scope_span, Mapping):
                    continue
                for sp in scope_span.get("spans") or []:
                    if not isinstance(sp, Mapping):
                        continue
                    rec, sp_trunc = _build_span_record(
                        sp,
                        trace_id=trace_id,
                        seen_spans=seen_spans,
                        max_attr_chars=max_attr_chars,
                        resource_attrs=resource_attrs,
                    )
                    if rec is not None:
                        total_spans += 1
                        attr_truncations += sp_trunc
                        spans_out.append(rec)

        truncation_reasons: list[str] = []
        spans_out.sort(key=lambda span: (span["start_time_ns"], span["span_id"]))
        end = span_offset + max_spans
        spans_out = spans_out[span_offset:end]
        if end < total_spans:
            truncation_reasons.append("max_spans")
        if attr_truncations > 0:
            truncation_reasons.append("attribute_value_truncated")

        page = enforce_json_budget(
            {
                "mode": "detail",
                "trace_id": trace_id,
                "spans": spans_out,
                "total_spans": total_spans,
                "returned_spans": len(spans_out),
                "span_offset": span_offset,
                "next_span_offset": end if end < total_spans else None,
                "partial": end < total_spans,
                "truncated": bool(truncation_reasons),
                "truncation_reasons": truncation_reasons,
            },
            list_key="spans",
            max_bytes=max_bytes,
        )
        if "span_offset" not in page or (
            span_offset < total_spans and not page["spans"]
        ):
            raise ValueError(
                "max_response_bytes too small for trace metadata or one span"
            )
        return page
