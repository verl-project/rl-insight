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

"""Agent Loop Protocol v2 SDK plus frozen v1 compatibility exports.

Public v2 entry points (``episode``, ``span``, ``record_span``,
``record_scoring``, ``export_context``, ``parse_context``) are framework-agnostic
and emit low-cardinality Prometheus metrics alongside distributed OTLP spans.
Legacy v1 helpers (``agent_loop_session``, ``agent_loop_lane_id``) remain
available as deprecated compatibility shims.
"""

from __future__ import annotations

from ..api import metric_gauge as metric_gauge
from ..api import trace_span as trace_span
from ._legacy import (
    _agent_loop_leaf as _agent_loop_leaf,
    _agent_loop_reward as _agent_loop_reward,
    _agent_loop_sess_key as _agent_loop_sess_key,
    _AgentLoopSession as _AgentLoopSession,
    _metric_gauge as _metric_gauge,
    _publish_agent_loop_session as _publish_agent_loop_session,
    agent_loop_lane_id,
    agent_loop_session,
)
from .context import (
    AgentTraceContext,
    current_context,
    export_context,
    map_external_span_id,
    parse_context,
    parse_traceparent,
)
from .schema import DEFAULT_DURATION_BUCKETS
from .sdk import (
    EpisodeHandle,
    SpanHandle,
    episode,
    record_scoring,
    record_span,
    span,
)

__all__ = [
    "AgentTraceContext",
    "DEFAULT_DURATION_BUCKETS",
    "EpisodeHandle",
    "SpanHandle",
    "agent_loop_lane_id",
    "agent_loop_session",
    "current_context",
    "episode",
    "export_context",
    "map_external_span_id",
    "parse_context",
    "parse_traceparent",
    "record_scoring",
    "record_span",
    "span",
]
