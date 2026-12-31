# Copyright (c) 2026 verl-project authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Strictly read-only HTTP clients for Prometheus and Tempo (stdlib only)."""

from __future__ import annotations

import ipaddress
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

MAX_UPSTREAM_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MiB hard cap
_READ_CHUNK_BYTES = 64 * 1024
_HEX_TRACE_ID_RE = re.compile(r"^[0-9a-fA-F]{16,32}$")

# Strictly 5 read-only endpoint families across Prometheus & Tempo:
#   Prometheus: /api/v1/series, /api/v1/query, /api/v1/query_range
#   Tempo:      /api/search, /api/traces/<trace_id>
_ALLOWED_PROM_PATHS = frozenset(
    {"/api/v1/series", "/api/v1/query", "/api/v1/query_range"}
)
_ALLOWED_TEMPO_PATHS = frozenset({"/api/search"})
_ALLOWED_TEMPO_TRACE_RE = re.compile(r"^/api/traces/[0-9a-fA-F]{16,32}$")


class ReadOnlyBackendError(RuntimeError):
    """Raised when a read-only backend request fails or violates guardrails."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable all HTTP 3xx auto-redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) blocked by read-only policy",
            headers,
            fp,
        )


def is_loopback_host(host: str | None) -> bool:
    """Return True if *host* is localhost or a loopback IPv4/IPv6 address."""
    if not host:
        return False
    cleaned = host.strip().lower().strip("[]")
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_base_url(url: str, name: str) -> str:
    """Validate and normalize an http(s) backend base URL."""
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{name} must be a valid http:// or https:// URL, got {url!r}")
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError(
            f"{name} must not contain query/fragment components, got {url!r}"
        )
    return cleaned


def _encode_params(params: list[tuple[str, Any]] | dict[str, Any] | None) -> str:
    if not params:
        return ""
    items = params.items() if isinstance(params, dict) else params
    pairs: list[tuple[str, str]] = []
    for key, value in items:
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            pairs.extend((str(key), str(v)) for v in value if v is not None)
        else:
            pairs.append((str(key), str(value)))
    return urllib.parse.urlencode(pairs, doseq=True) if pairs else ""


def _read_bounded_body(resp: Any, max_bytes: int, *, name: str, path: str) -> bytes:
    """Read HTTP response body with Content-Length pre-check and streaming cap."""
    cl_hdr = resp.headers.get("Content-Length") if resp.headers else None
    if cl_hdr is not None:
        try:
            declared = int(str(cl_hdr).strip())
        except ValueError:
            declared = -1
        if declared > max_bytes:
            raise ReadOnlyBackendError(
                f"[{name}] upstream response Content-Length {declared} exceeds hard cap of {max_bytes} bytes for GET {path}"
            )
    chunks: list[bytes] = []
    total = 0
    while chunk := resp.read(min(_READ_CHUNK_BYTES, max_bytes - total + 1)):
        total += len(chunk)
        if total > max_bytes:
            raise ReadOnlyBackendError(
                f"[{name}] upstream response body exceeded hard cap of {max_bytes} bytes for GET {path}"
            )
        chunks.append(chunk)
    return b"".join(chunks)


class _ReadOnlyHTTPClient:
    """Base GET-only JSON HTTP client with strict allowlist, no-redirect, and size caps."""

    _backend_name: str = "backend"

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 15.0,
        max_upstream_bytes: int = MAX_UPSTREAM_RESPONSE_BYTES,
    ) -> None:
        self.name = self._backend_name
        self.base_url = validate_base_url(base_url, self.name)
        self.timeout = max(0.5, min(float(timeout), 120.0))
        upstream_cap = int(max_upstream_bytes)
        if not 1 <= upstream_cap <= MAX_UPSTREAM_RESPONSE_BYTES:
            raise ValueError(
                f"max_upstream_bytes must be between 1 and {MAX_UPSTREAM_RESPONSE_BYTES}, got {max_upstream_bytes!r}"
            )
        self.max_upstream_bytes = upstream_cap
        handlers: list[Any] = [_NoRedirectHandler()]
        if is_loopback_host(urllib.parse.urlparse(self.base_url).hostname):
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    def _is_path_allowed(self, path: str) -> bool:
        raise NotImplementedError

    def _error(self, msg: str) -> ReadOnlyBackendError:
        return ReadOnlyBackendError(f"[{self.name}] {msg}")

    def get_json(
        self,
        path: str,
        params: list[tuple[str, Any]] | dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Execute a strictly read-only HTTP GET request and decode JSON."""
        decoded_path = urllib.parse.unquote(path)
        if (
            not path.startswith("/")
            or ".." in path
            or ".." in decoded_path
            or "\\" in path
            or not self._is_path_allowed(path)
        ):
            raise self._error(f"blocked disallowed read-only path: {path!r}")

        qs = _encode_params(params)
        url = f"{self.base_url}{path}?{qs}" if qs else f"{self.base_url}{path}"
        req = urllib.request.Request(
            url,
            method="GET",
            headers={
                "Accept": "application/json",
                "User-Agent": "rl-insight-query/0.1",
            },
        )
        eff_timeout = (
            self.timeout
            if timeout is None
            else max(0.5, min(float(timeout), self.timeout))
        )
        try:
            with self._opener.open(req, timeout=eff_timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                if status is not None and 300 <= int(status) < 400:
                    raise self._error(
                        f"HTTP redirect ({status}) blocked for GET {path}"
                    )
                raw = _read_bounded_body(
                    resp, self.max_upstream_bytes, name=self.name, path=path
                )
        except ReadOnlyBackendError:
            raise
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read(512).decode("utf-8", errors="replace").strip()
            except Exception:  # noqa: BLE001
                body = ""
            raise self._error(
                f"HTTP {exc.code} for GET {path}: {body or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise self._error(f"request failed for GET {path}: {exc}") from exc

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise self._error(f"invalid JSON response from GET {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise self._error(
                f"expected JSON object from GET {path}, got {type(payload).__name__}"
            )
        return payload


class PrometheusReadOnlyClient(_ReadOnlyHTTPClient):
    """Read-only Prometheus HTTP API v1 client."""

    _backend_name = "prometheus"

    def _is_path_allowed(self, path: str) -> bool:
        return path in _ALLOWED_PROM_PATHS

    def _get_data(
        self, path: str, params: Any, *, timeout: float | None, expected_type: type
    ) -> Any:
        payload = self.get_json(path, params, timeout=timeout)
        if payload.get("status") != "success":
            raise self._error(
                f"{payload.get('errorType', 'unknown')} on {path}: {payload.get('error', 'Prometheus query failed')}"
            )
        data = payload.get("data")
        return data if isinstance(data, expected_type) else expected_type()

    def series(
        self,
        matchers: list[str],
        *,
        start: float | None = None,
        end: float | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> list[dict[str, str]]:
        params: list[tuple[str, Any]] = [("match[]", m) for m in matchers] + [
            ("start", start),
            ("end", end),
            ("limit", limit),
        ]
        return self._get_data(
            "/api/v1/series", params, timeout=timeout, expected_type=list
        )

    def query(
        self,
        promql: str,
        *,
        query_time: float | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self._get_data(
            "/api/v1/query",
            {"query": promql, "time": query_time},
            timeout=timeout,
            expected_type=dict,
        )

    def query_range(
        self,
        promql: str,
        *,
        start: float,
        end: float,
        step: str | float,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self._get_data(
            "/api/v1/query_range",
            {"query": promql, "start": start, "end": end, "step": step},
            timeout=timeout,
            expected_type=dict,
        )


class TempoReadOnlyClient(_ReadOnlyHTTPClient):
    """Read-only Tempo HTTP API client."""

    _backend_name = "tempo"

    def _is_path_allowed(self, path: str) -> bool:
        return path in _ALLOWED_TEMPO_PATHS or bool(_ALLOWED_TEMPO_TRACE_RE.match(path))

    def search(
        self,
        traceql: str,
        *,
        start: int | None = None,
        end: int | None = None,
        limit: int = 20,
        spss: int = 3,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        params = {
            "q": traceql,
            "limit": int(limit),
            "spss": int(spss),
            "start": int(start) if start is not None else None,
            "end": int(end) if end is not None else None,
        }
        return self.get_json("/api/search", params, timeout=timeout)

    def get_trace(
        self, trace_id: str, *, timeout: float | None = None
    ) -> dict[str, Any]:
        cleaned = trace_id.strip()
        if not _HEX_TRACE_ID_RE.match(cleaned):
            raise ValueError(
                f"trace_id must be a 16-32 character hexadecimal string, got {trace_id!r}"
            )
        return self.get_json(f"/api/traces/{cleaned}", timeout=timeout)
