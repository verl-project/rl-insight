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

from ..query.cli import add_backend_args, resolve_backend_urls


def add_mcp_parser(subparsers: argparse._SubParsersAction) -> None:
    mcp_parser = subparsers.add_parser(
        "mcp", help="Start the optional streamable-http MCP server."
    )
    add_backend_args(mcp_parser, mcp=True)
    mcp_parser.add_argument(
        "--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)."
    )
    mcp_parser.add_argument(
        "--port", type=int, default=18081, help="Bind port (default: 18081)."
    )
    mcp_parser.add_argument(
        "--path", default="/mcp", help="Streamable-HTTP endpoint path (default: /mcp)."
    )
    mcp_parser.add_argument(
        "--auth-token",
        default=None,
        help="Bearer token for HTTP requests (mandatory for non-loopback binds).",
    )
    mcp_parser.add_argument(
        "--allowed-hosts",
        action="append",
        default=None,
        help="Additional allowed Host header hostnames (comma-separated or repeatable).",
    )
    mcp_parser.set_defaults(func=_handle_mcp_serve)


def _handle_mcp_serve(args: argparse.Namespace) -> int:
    try:
        import mcp  # noqa: F401

        from .server import serve_http
    except ImportError:
        print(
            'Optional MCP dependencies are not installed. Install with: pip install "rl-insight[mcp]"',
            file=sys.stderr,
        )
        return 2

    try:
        prom_url, tempo_url = resolve_backend_urls(args)
        allowed_hosts = (
            [
                h.strip()
                for item in args.allowed_hosts
                for h in str(item).split(",")
                if h.strip()
            ]
            if args.allowed_hosts
            else None
        )
        return serve_http(
            prometheus_url=prom_url,
            tempo_url=tempo_url,
            host=args.host,
            port=args.port,
            path=args.path,
            auth_token=args.auth_token,
            allowed_hosts=allowed_hosts,
            timeout=args.timeout,
            max_response_bytes=args.max_response_bytes,
        )
    except ValueError as exc:
        print(f"MCP server configuration error: {exc}", file=sys.stderr)
        return 2
