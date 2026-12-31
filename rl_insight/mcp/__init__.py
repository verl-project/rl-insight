# Copyright (c) 2026 verl-project authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Optional read-only streamable-http MCP server adapter for RL-Insight."""

from .server import (
    DEFAULT_MCP_HOST,
    DEFAULT_MCP_PATH,
    DEFAULT_MCP_PORT,
    create_http_app,
    serve_http,
    validate_bind_security,
)

__all__ = [
    "DEFAULT_MCP_HOST",
    "DEFAULT_MCP_PATH",
    "DEFAULT_MCP_PORT",
    "create_http_app",
    "serve_http",
    "validate_bind_security",
]
