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

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    """Attach ``--config`` shared by subcommands that read stack YAML."""
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Server YAML; default is bundled rl_insight/config/config.yaml.",
    )


def resolve_backend_urls(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve Prometheus and Tempo base URLs from CLI flags, YAML config, or defaults."""
    prom_port, tempo_port = 9090, 3200
    config_path: Path | None = getattr(args, "config", None)
    if config_path is not None:
        import yaml

        with config_path.expanduser().open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        if isinstance(cfg, dict):
            prom_cfg, tempo_cfg = cfg.get("prometheus") or {}, cfg.get("tempo") or {}
            if isinstance(prom_cfg, dict) and prom_cfg.get("prometheus_port"):
                prom_port = int(prom_cfg["prometheus_port"])
            if isinstance(tempo_cfg, dict) and tempo_cfg.get("query_port"):
                tempo_port = int(tempo_cfg["query_port"])
    return (
        str(getattr(args, "prom_url", None) or f"http://127.0.0.1:{prom_port}"),
        str(getattr(args, "tempo_url", None) or f"http://127.0.0.1:{tempo_port}"),
    )


def _add_args(
    parser: argparse.ArgumentParser, specs: tuple[tuple[str, dict], ...]
) -> None:
    for flag, kwargs in specs:
        parser.add_argument(flag, **kwargs)


def add_backend_args(parser: argparse.ArgumentParser, *, mcp: bool = False) -> None:
    add_config_arg(parser)
    _add_args(
        parser,
        (
            (
                "--prom-url",
                {
                    "default": None,
                    "help": "Prometheus base URL (default: http://127.0.0.1:9090).",
                },
            ),
            (
                "--tempo-url",
                {
                    "default": None,
                    "help": "Tempo base URL (default: http://127.0.0.1:3200).",
                },
            ),
            (
                "--timeout",
                {
                    "type": float,
                    "default": 15.0,
                    "help": "HTTP request timeout in seconds.",
                },
            ),
            (
                "--max-response-bytes",
                {
                    "type": int,
                    "default": 32768 if mcp else None,
                    "help": "UTF-8 JSON byte budget "
                    + (
                        "(MCP cap 32768)."
                        if mcp
                        else "(default unlimited, includes newline)."
                    ),
                },
            ),
        ),
    )


def add_query_parser(subparsers: argparse._SubParsersAction) -> None:
    query = subparsers.add_parser(
        "query", help="Read-only JSON query CLI for Prometheus and Tempo."
    )
    q_sub = query.add_subparsers(dest="query_command", required=True)
    subcommands = (
        (
            "experiments",
            "List distinct (project, experiment_name) pairs.",
            "list_experiments",
            (
                ("--project", {"default": None}),
                ("--experiment-name", {"default": None}),
                ("--lookback-hours", {"type": float, "default": 168.0}),
                ("--start", {"default": None}),
                ("--end", {"default": None}),
                ("--limit", {"type": int, "default": 100}),
            ),
        ),
        (
            "metrics",
            "Query Prometheus metrics (metric / promql / discover_pattern).",
            "query_metrics",
            (
                ("--metric", {"default": None}),
                ("--promql", {"default": None}),
                ("--discover-pattern", {"default": None}),
                ("--project", {"default": None}),
                ("--experiment-name", {"default": None}),
                ("--mode", {"default": None, "choices": ["instant", "range"]}),
                ("--time", {"default": None}),
                ("--start", {"default": None}),
                ("--end", {"default": None}),
                ("--lookback-seconds", {"type": float, "default": None}),
                ("--step", {"default": None}),
                ("--max-points", {"type": int, "default": None}),
                ("--max-series", {"type": int, "default": None}),
                ("--max-window-seconds", {"type": float, "default": None}),
                ("--limit", {"type": int, "default": None}),
            ),
        ),
        (
            "traces",
            "Search Tempo traces or fetch a trace by trace_id.",
            "query_traces",
            (
                (
                    "--span-offset",
                    {
                        "type": int,
                        "help": "Zero-based trace detail offset. Requires --trace-id.",
                    },
                ),
                ("--trace-id", {"default": None}),
                ("--traceql", {"default": None}),
                ("--project", {"default": None}),
                ("--experiment-name", {"default": None}),
                ("--span-name", {"default": None}),
                ("--trace-segment", {"default": None}),
                ("--global-step", {"type": int, "default": None}),
                ("--metric-name", {"default": None}),
                ("--service-name", {"default": None}),
                ("--start", {"default": None}),
                ("--end", {"default": None}),
                ("--lookback-seconds", {"type": float, "default": None}),
                ("--limit", {"type": int, "default": None}),
                ("--spss", {"type": int, "default": None}),
                ("--max-spans", {"type": int, "default": None}),
                ("--max-attr-chars", {"type": int, "default": 256}),
            ),
        ),
    )
    for name, help_text, method_name, specs in subcommands:
        sub = q_sub.add_parser(name, help=help_text)
        add_backend_args(sub)
        _add_args(sub, specs)
        # Forward only subcommand options and timeout. The CLI handles connection settings.
        fields = tuple(flag.lstrip("-").replace("-", "_") for flag, _ in specs) + (
            "timeout",
        )
        # Bind each method and its fields now so callbacks do not share the final loop values.
        sub.set_defaults(func=lambda a, m=method_name, f=fields: _run_query(a, m, f))


def _run_query(
    args: argparse.Namespace, method_name: str, fields: tuple[str, ...]
) -> int:
    import json

    from . import QueryClient, ReadOnlyBackendError

    try:
        eff_budget = args.max_response_bytes
        if eff_budget is not None and eff_budget <= 1:
            raise ValueError(
                f"max_response_bytes={eff_budget} is too small for CLI JSON output."
            )
        prom_url, tempo_url = resolve_backend_urls(args)
        client = QueryClient(
            prometheus_url=prom_url,
            tempo_url=tempo_url,
            timeout=args.timeout,
            max_response_bytes=eff_budget - 1 if eff_budget is not None else None,
        )
        # method_name: "list_experiments" | "query_metrics" | "query_traces" (mapped in add_query_parser)
        payload = getattr(client, method_name)(
            **{k: getattr(args, k) for k in fields if getattr(args, k) is not None}
        )
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        encoded_len = len(text.encode("utf-8"))
        if eff_budget is not None and encoded_len > eff_budget:
            raise ValueError(
                f"Final encoded output ({encoded_len} bytes including trailing newline) "
                f"exceeds max_response_bytes={eff_budget}."
            )
        sys.stdout.write(text)
        return 0
    except (ValueError, ReadOnlyBackendError, OSError) as exc:
        print(f"Query failed: {exc}", file=sys.stderr)
        return 1
