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

"""Framework-agnostic Agent Loop Protocol v2 SDK (streaming and post-hoc)."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections.abc import Mapping
from contextvars import Token
from dataclasses import dataclass
from typing import Any

from ..api import metric_count, metric_histogram, trace_span
from .context import (
    _ACTIVE_CONTEXT,
    AgentTraceContext,
    current_context,
    is_native_span_id,
    map_external_span_id,
    new_span_id,
    new_trace_id,
    normalize_trace_id,
    parse_context,
)
from .schema import (
    DEFAULT_DURATION_BUCKETS,
    EPISODE_STATUSES,
    EXECUTION_MODES,
    METRIC_EPISODE_DURATION_SECONDS,
    METRIC_EPISODES_TOTAL,
    METRIC_GENERATION_REQUESTS_TOTAL,
    METRIC_OPERATION_DURATION_SECONDS,
    METRIC_OPERATIONS_TOTAL,
    METRIC_OUTPUTS_TOTAL,
    METRIC_SPAN_KINDS,
    METRIC_TOKENS_TOTAL,
    OPERATION_SPAN_KINDS,
    OPERATION_STATUSES,
    PHASES,
    PHYSICAL_EXECUTION_MODES,
    filter_span_attributes,
    normalize_label,
    normalize_operation_label,
    sanitize_error_message,
    validate_enum,
)

logger = logging.getLogger(__name__)

_NS_PER_SECOND = 1_000_000_000.0


def _exception_status(exc: BaseException) -> str:
    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)):
        return "cancelled"
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    return "error"


def _apply_error_fields(
    attrs: dict[str, Any],
    *,
    error: BaseException | str | None,
    error_type: str | None,
) -> None:
    resolved_type = error_type
    resolved_msg: str | None = None
    if isinstance(error, BaseException):
        if resolved_type is None:
            resolved_type = type(error).__name__
        resolved_msg = sanitize_error_message(error)
    elif error is not None:
        resolved_msg = sanitize_error_message(error)

    if resolved_type:
        attrs["error.type"] = str(resolved_type)
    if resolved_msg:
        attrs["error.message"] = resolved_msg


def _safe_metric_count(name: str, amount: float, **labels: Any) -> None:
    try:
        metric_count(name, amount=float(amount), **labels)
    except Exception:  # noqa: BLE001 - telemetry must never interrupt training
        logger.exception("[rl-insight] failed to publish agent_loop counter %s", name)


def _safe_metric_histogram(
    name: str, value: float, *, buckets: tuple[float, ...], **labels: Any
) -> None:
    try:
        metric_histogram(name, value=float(value), buckets=buckets, **labels)
    except Exception:  # noqa: BLE001 - telemetry must never interrupt training
        logger.exception("[rl-insight] failed to publish agent_loop histogram %s", name)


def _safe_trace_span(
    *,
    name: str,
    start_time_ns: int,
    end_time_ns: int,
    attributes: Mapping[str, Any],
    span_context: Mapping[str, Any] | None = None,
) -> None:
    # Drop unsampled spans upfront so non-OTLP push sinks and Ray RPCs never see them.
    if span_context is not None and not (
        int(span_context.get("trace_flags", 1)) & 0x01
    ):
        return
    try:
        trace_span(
            name=name,
            start_time_ns=int(start_time_ns),
            end_time_ns=int(end_time_ns),
            attributes=attributes,
            span_context=span_context,
        )
    except Exception:  # noqa: BLE001 - telemetry must never interrupt training
        logger.exception("[rl-insight] failed to publish agent_loop span %s", name)


def _require_non_empty_episode_id(episode_id: Any) -> str:
    if episode_id is None:
        raise ValueError("episode_id must be a non-empty string")
    normalized = str(episode_id).strip()
    if not normalized:
        raise ValueError("episode_id must be a non-empty string")
    return normalized


def _resolve_id_namespace(episode_id: str, parent_ctx: AgentTraceContext | None) -> str:
    return episode_id or (parent_ctx.trace_id if parent_ctx is not None else "")


def _resolve_capture_content(
    capture_content: bool | None,
    *,
    context: Mapping[str, Any] | AgentTraceContext | None,
    parent_ctx: AgentTraceContext | None,
) -> bool:
    if capture_content is not None:
        return bool(capture_content)
    # Remote carrier dicts must never escalate receiver-local content capture.
    if context is not None and not isinstance(context, AgentTraceContext):
        return False
    return bool(parent_ctx.capture_content) if parent_ctx is not None else False


@dataclass(frozen=True)
class _ResolvedCallContext:
    parent_ctx: AgentTraceContext | None
    episode_id: str
    trainer: str
    runtime: str
    phase: str
    sample_id: str | None
    attempt: int | None
    step: int | None
    capture_content: bool


def _resolve_call_context(
    *,
    context: Mapping[str, Any] | AgentTraceContext | None,
    use_active_context: bool,
    require_episode_match: bool,
    episode_id: str | None,
    trainer: str | None,
    runtime: str | None,
    phase: str | None,
    sample_id: str | None,
    attempt: int | None,
    step: int | None,
    capture_content: bool | None,
) -> _ResolvedCallContext:
    """Resolve parent context and metadata consistently across streaming and post-hoc APIs.

    Prevents cross-episode context and ``capture_content`` leakage when an explicit
    ``episode_id`` does not match the ambient active context.
    """
    parent_ctx: AgentTraceContext | None
    if context is not None:
        parent_ctx = parse_context(context)
        if (
            parent_ctx is not None
            and episode_id is not None
            and parent_ctx.episode_id
            and str(episode_id) != parent_ctx.episode_id
        ):
            raise ValueError(
                f"episode_id {episode_id!r} conflicts with context.episode_id "
                f"{parent_ctx.episode_id!r}"
            )
    elif use_active_context:
        active = current_context()
        if active is not None and episode_id is not None:
            requested_ep = str(episode_id)
            if require_episode_match:
                parent_ctx = active if active.episode_id == requested_ep else None
            elif active.episode_id and active.episode_id != requested_ep:
                parent_ctx = None
            else:
                parent_ctx = active
        else:
            parent_ctx = active
    else:
        parent_ctx = None

    resolved_episode_id = (
        str(episode_id)
        if episode_id is not None
        else (parent_ctx.episode_id if parent_ctx is not None else "")
    )
    resolved_trainer = normalize_label(
        trainer
        if trainer is not None
        else (parent_ctx.trainer if parent_ctx is not None else None),
        default="standalone",
    )
    resolved_runtime = normalize_label(
        runtime
        if runtime is not None
        else (parent_ctx.runtime if parent_ctx is not None else None),
        default="unknown",
    )
    resolved_phase = (
        validate_enum(phase, allowed=PHASES, field_name="phase")
        if phase is not None
        else (parent_ctx.phase if parent_ctx is not None else "train")
    )
    resolved_sample_id = (
        str(sample_id)
        if sample_id is not None
        else (parent_ctx.sample_id if parent_ctx is not None else None)
    )
    resolved_attempt = (
        int(attempt)
        if attempt is not None
        else (parent_ctx.attempt if parent_ctx is not None else None)
    )
    resolved_step = (
        int(step)
        if step is not None
        else (parent_ctx.step if parent_ctx is not None else None)
    )
    effective_capture = _resolve_capture_content(
        capture_content, context=context, parent_ctx=parent_ctx
    )
    return _ResolvedCallContext(
        parent_ctx=parent_ctx,
        episode_id=resolved_episode_id,
        trainer=resolved_trainer,
        runtime=resolved_runtime,
        phase=resolved_phase,
        sample_id=resolved_sample_id,
        attempt=resolved_attempt,
        step=resolved_step,
        capture_content=effective_capture,
    )


def _resolve_span_id(
    raw_span_id: str | None, *, namespace: str
) -> tuple[str, str | None]:
    if raw_span_id is None:
        return new_span_id(), None
    raw_str = str(raw_span_id).strip()
    mapped = map_external_span_id(raw_str, namespace=namespace)
    external_id = None if is_native_span_id(raw_str) else raw_str
    return mapped, external_id


def record_span(
    *,
    name: str,
    kind: str,
    operation: str,
    start_time_ns: int,
    end_time_ns: int,
    context: Mapping[str, Any] | AgentTraceContext | None = None,
    span_id: str | None = None,
    parent_span_id: str | None = None,
    status: str = "ok",
    execution_mode: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    sandbox_role: str | None = None,
    trainer: str | None = None,
    runtime: str | None = None,
    phase: str | None = None,
    episode_id: str | None = None,
    sample_id: str | None = None,
    attempt: int | None = None,
    step: int | None = None,
    error: BaseException | str | None = None,
    error_type: str | None = None,
    capture_content: bool | None = None,
    attributes: Mapping[str, Any] | None = None,
    _trace_id_override: str | None = None,
    _external_span_id_override: str | None = None,
    _use_active_context: bool = True,
    _require_episode_match: bool = False,
    _reserved_overrides: Mapping[str, Any] | None = None,
) -> str:
    """Record one completed operation span and its controlled low-cardinality metrics.

    Supports both cross-Actor remote reporting (supplying ``context=carrier`` from
    ``export_context()``) and post-hoc completed-span import (supplying explicit
    timestamps and optional external ``span_id`` / ``parent_span_id``).

    Returns:
        The resolved 16-character hex OTel ``span_id`` for this span.
    """
    resolved_kind = validate_enum(kind, allowed=OPERATION_SPAN_KINDS, field_name="kind")
    resolved_status = validate_enum(
        status, allowed=OPERATION_STATUSES, field_name="status"
    )
    resolved_mode = (
        validate_enum(
            execution_mode, allowed=EXECUTION_MODES, field_name="execution_mode"
        )
        if execution_mode is not None
        else None
    )
    if prompt_tokens is not None and int(prompt_tokens) < 0:
        raise ValueError("prompt_tokens must be non-negative")
    if completion_tokens is not None and int(completion_tokens) < 0:
        raise ValueError("completion_tokens must be non-negative")

    resolved = _resolve_call_context(
        context=context,
        use_active_context=_use_active_context,
        require_episode_match=_require_episode_match,
        episode_id=episode_id,
        trainer=trainer,
        runtime=runtime,
        phase=phase,
        sample_id=sample_id,
        attempt=attempt,
        step=step,
        capture_content=capture_content,
    )
    parent_ctx = resolved.parent_ctx
    op_label, raw_operation = normalize_operation_label(operation)

    # Validate and resolve span IDs before emitting any metrics so invalid calls never pollute counters.
    id_namespace = _resolve_id_namespace(resolved.episode_id, parent_ctx)
    resolved_span_id, external_span_id = _resolve_span_id(
        span_id, namespace=id_namespace
    )
    if _external_span_id_override is not None:
        external_span_id = _external_span_id_override
    resolved_parent_id: str | None
    external_parent_id: str | None = None
    if parent_span_id is not None:
        resolved_parent_id, external_parent_id = _resolve_span_id(
            parent_span_id, namespace=id_namespace
        )
    elif parent_ctx is not None:
        resolved_parent_id = parent_ctx.span_id
    else:
        resolved_parent_id = None

    if resolved_parent_id is not None and resolved_parent_id == resolved_span_id:
        if span_id is not None or parent_span_id is not None:
            raise ValueError("span_id must differ from parent_span_id")
        while resolved_span_id == resolved_parent_id:
            resolved_span_id = new_span_id()

    start_ns = int(start_time_ns)
    end_ns = max(start_ns, int(end_time_ns))
    duration_s = (end_ns - start_ns) / _NS_PER_SECOND

    span_attrs = filter_span_attributes(
        attributes,
        capture_content=resolved.capture_content,
        strip_reserved=True,
    )
    if _reserved_overrides:
        span_attrs.update(_reserved_overrides)
    span_attrs.update(
        {
            "agent.kind": resolved_kind,
            "agent.operation": op_label,
            "agent.status": resolved_status,
            "agent.trainer": resolved.trainer,
            "agent.runtime": resolved.runtime,
            "agent.phase": resolved.phase,
        }
    )
    if raw_operation is not None:
        span_attrs["agent.operation.raw"] = raw_operation
    if resolved.episode_id:
        span_attrs["agent.episode_id"] = resolved.episode_id
    if resolved.sample_id is not None:
        span_attrs["agent.sample_id"] = resolved.sample_id
    if resolved.attempt is not None:
        span_attrs["agent.attempt"] = resolved.attempt
    if resolved.step is not None:
        span_attrs["agent.step"] = resolved.step
    if resolved_mode is not None:
        span_attrs["agent.generation.execution_mode"] = resolved_mode
    if prompt_tokens is not None:
        span_attrs["agent.generation.prompt_tokens"] = int(prompt_tokens)
    if completion_tokens is not None:
        span_attrs["agent.generation.completion_tokens"] = int(completion_tokens)
    if sandbox_role is not None:
        span_attrs["sandbox.role"] = normalize_label(sandbox_role, default="default")
    if external_span_id is not None:
        span_attrs["agent.external_span_id"] = external_span_id
    if external_parent_id is not None:
        span_attrs["agent.external_parent_span_id"] = external_parent_id
    _apply_error_fields(span_attrs, error=error, error_type=error_type)

    # Metrics-controlled: auxiliary spans stay Trace-only.
    if resolved_kind in METRIC_SPAN_KINDS:
        _safe_metric_count(
            METRIC_OPERATIONS_TOTAL,
            1.0,
            trainer=resolved.trainer,
            runtime=resolved.runtime,
            kind=resolved_kind,
            operation=op_label,
            status=resolved_status,
        )
        _safe_metric_histogram(
            METRIC_OPERATION_DURATION_SECONDS,
            duration_s,
            buckets=DEFAULT_DURATION_BUCKETS,
            trainer=resolved.trainer,
            runtime=resolved.runtime,
            kind=resolved_kind,
            operation=op_label,
        )

    if resolved_kind == "generation":
        if resolved_mode is not None:
            _safe_metric_count(
                METRIC_GENERATION_REQUESTS_TOTAL,
                1.0,
                trainer=resolved.trainer,
                runtime=resolved.runtime,
                execution_mode=resolved_mode,
            )
        # Tokens are counted strictly for physical calls (initial / continuation).
        if resolved_mode in PHYSICAL_EXECUTION_MODES:
            if prompt_tokens is not None and int(prompt_tokens) > 0:
                _safe_metric_count(
                    METRIC_TOKENS_TOTAL,
                    float(int(prompt_tokens)),
                    trainer=resolved.trainer,
                    runtime=resolved.runtime,
                    token_type="prompt",
                )
            if completion_tokens is not None and int(completion_tokens) > 0:
                _safe_metric_count(
                    METRIC_TOKENS_TOTAL,
                    float(int(completion_tokens)),
                    trainer=resolved.trainer,
                    runtime=resolved.runtime,
                    token_type="completion",
                )

    if parent_ctx is not None:
        trace_id = parent_ctx.trace_id
        trace_flags = parent_ctx.trace_flags
    else:
        trace_id = _trace_id_override or new_trace_id()
        trace_flags = 1

    span_context: dict[str, Any] = {
        "trace_id": trace_id,
        "span_id": resolved_span_id,
        "trace_flags": trace_flags,
    }
    if resolved_parent_id is not None:
        span_context["parent_span_id"] = resolved_parent_id

    _safe_trace_span(
        name=str(name),
        start_time_ns=start_ns,
        end_time_ns=end_ns,
        attributes=span_attrs,
        span_context=span_context,
    )
    return resolved_span_id


def record_scoring(
    *,
    episode_id: str,
    reward_source: str,
    final_reward: float | None = None,
    trainer: str | None = None,
    runtime: str | None = None,
    phase: str | None = None,
    sample_id: str | None = None,
    attempt: int | None = None,
    step: int | None = None,
    status: str = "ok",
    start_time_ns: int | None = None,
    end_time_ns: int | None = None,
    context: Mapping[str, Any] | AgentTraceContext | None = None,
    capture_content: bool | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> str:
    """Record trainer-side external scoring correlated by ``episode_id``."""
    resolved_episode_id = _require_non_empty_episode_id(episode_id)
    now_ns = time.time_ns()
    start_ns = int(start_time_ns) if start_time_ns is not None else now_ns
    end_ns = int(end_time_ns) if end_time_ns is not None else max(start_ns, now_ns)
    reserved_overrides: dict[str, Any] = {"agent.reward_source": str(reward_source)}
    if final_reward is not None and math.isfinite(float(final_reward)):
        reserved_overrides["agent.final_reward"] = float(final_reward)
    return record_span(
        name="agent_scoring",
        kind="scoring",
        operation="external_reward",
        start_time_ns=start_ns,
        end_time_ns=end_ns,
        context=context,
        status=status,
        trainer=trainer,
        runtime=runtime,
        phase=phase,
        episode_id=resolved_episode_id,
        sample_id=sample_id,
        attempt=attempt,
        step=step,
        capture_content=capture_content,
        attributes=attributes,
        _require_episode_match=True,
        _reserved_overrides=reserved_overrides,
    )


class SpanHandle:
    """Active operation span supporting sync ``with`` and async ``async with``."""

    def __init__(
        self,
        *,
        name: str,
        kind: str,
        operation: str,
        parent_context: AgentTraceContext | None,
        span_id: str | None = None,
        execution_mode: str | None = None,
        sandbox_role: str | None = None,
        trainer: str | None = None,
        runtime: str | None = None,
        phase: str | None = None,
        episode_id: str | None = None,
        sample_id: str | None = None,
        attempt: int | None = None,
        step: int | None = None,
        start_time_ns: int | None = None,
        capture_content: bool = False,
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        self._name = str(name)
        self._kind = validate_enum(
            kind, allowed=OPERATION_SPAN_KINDS, field_name="kind"
        )
        self._operation = str(operation)
        self._parent_context = parent_context
        self._execution_mode = (
            validate_enum(
                execution_mode, allowed=EXECUTION_MODES, field_name="execution_mode"
            )
            if execution_mode is not None
            else None
        )
        self._sandbox_role = sandbox_role
        resolved = _resolve_call_context(
            context=parent_context,
            use_active_context=False,
            require_episode_match=False,
            episode_id=episode_id,
            trainer=trainer,
            runtime=runtime,
            phase=phase,
            sample_id=sample_id,
            attempt=attempt,
            step=step,
            capture_content=capture_content,
        )
        self._resolved_trainer = resolved.trainer
        self._resolved_runtime = resolved.runtime
        self._resolved_phase = resolved.phase
        self._resolved_episode_id = resolved.episode_id
        self._resolved_sample_id = resolved.sample_id
        self._resolved_attempt = resolved.attempt
        self._resolved_step = resolved.step
        self._start_time_ns = (
            int(start_time_ns) if start_time_ns is not None else time.time_ns()
        )
        self._capture_content = resolved.capture_content
        self._attributes: dict[str, Any] = dict(attributes or {})
        self._status = "ok"
        self._prompt_tokens: int | None = None
        self._completion_tokens: int | None = None
        self._error: BaseException | str | None = None
        self._error_type: str | None = None
        self._finished = False
        self._lock = threading.Lock()
        self._token: Token[AgentTraceContext | None] | None = None

        namespace = _resolve_id_namespace(self._resolved_episode_id, parent_context)
        self._span_id, self._external_span_id = _resolve_span_id(
            span_id, namespace=namespace
        )
        if parent_context is not None and self._span_id == parent_context.span_id:
            if span_id is not None:
                raise ValueError("span_id must differ from parent_span_id")
            while self._span_id == parent_context.span_id:
                self._span_id = new_span_id()
        if parent_context is not None:
            self._standalone_trace_id: str | None = None
            self._child_context: AgentTraceContext = parent_context.child(
                self._span_id,
                episode_id=self._resolved_episode_id,
                trainer=self._resolved_trainer,
                runtime=self._resolved_runtime,
                phase=self._resolved_phase,
                sample_id=self._resolved_sample_id,
                attempt=self._resolved_attempt,
                step=self._resolved_step,
                capture_content=self._capture_content,
            )
        else:
            self._standalone_trace_id = new_trace_id()
            self._child_context = AgentTraceContext(
                trace_id=self._standalone_trace_id,
                span_id=self._span_id,
                episode_id=self._resolved_episode_id,
                trace_flags=1,
                trainer=self._resolved_trainer,
                runtime=self._resolved_runtime,
                phase=self._resolved_phase,
                sample_id=self._resolved_sample_id,
                attempt=self._resolved_attempt,
                step=self._resolved_step,
                capture_content=self._capture_content,
            )

    @property
    def span_id(self) -> str:
        return self._span_id

    @property
    def context(self) -> AgentTraceContext:
        return self._child_context

    def export_context(self) -> dict[str, Any]:
        return self._child_context.to_carrier()

    def set_attribute(self, key: str, value: Any) -> None:
        self._attributes[str(key)] = value

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        for key, value in attributes.items():
            self._attributes[str(key)] = value

    def set_status(
        self,
        status: str,
        *,
        error: BaseException | str | None = None,
        error_type: str | None = None,
    ) -> None:
        self._status = validate_enum(
            status, allowed=OPERATION_STATUSES, field_name="status"
        )
        if error is not None:
            self._error = error
        if error_type is not None:
            self._error_type = error_type

    def set_execution_mode(self, execution_mode: str) -> None:
        self._execution_mode = validate_enum(
            execution_mode, allowed=EXECUTION_MODES, field_name="execution_mode"
        )

    def set_tokens(
        self,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        if prompt_tokens is not None:
            parsed_prompt = int(prompt_tokens)
            if parsed_prompt < 0:
                raise ValueError("prompt_tokens must be non-negative")
            self._prompt_tokens = parsed_prompt
        if completion_tokens is not None:
            parsed_completion = int(completion_tokens)
            if parsed_completion < 0:
                raise ValueError("completion_tokens must be non-negative")
            self._completion_tokens = parsed_completion

    def finish(
        self,
        *,
        status: str | None = None,
        end_time_ns: int | None = None,
        execution_mode: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        error: BaseException | str | None = None,
        error_type: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        final_status = validate_enum(
            status if status is not None else self._status,
            allowed=OPERATION_STATUSES,
            field_name="status",
        )
        final_mode = (
            validate_enum(
                execution_mode, allowed=EXECUTION_MODES, field_name="execution_mode"
            )
            if execution_mode is not None
            else self._execution_mode
        )
        final_prompt = (
            prompt_tokens if prompt_tokens is not None else self._prompt_tokens
        )
        final_completion = (
            completion_tokens
            if completion_tokens is not None
            else self._completion_tokens
        )
        if final_prompt is not None and int(final_prompt) < 0:
            raise ValueError("prompt_tokens must be non-negative")
        if final_completion is not None and int(final_completion) < 0:
            raise ValueError("completion_tokens must be non-negative")
        with self._lock:
            if self._finished:
                return
            self._finished = True

        if status == "ok" and error is None and error_type is None:
            final_error: BaseException | str | None = None
            final_error_type: str | None = None
        else:
            final_error = error if error is not None else self._error
            final_error_type = (
                error_type if error_type is not None else self._error_type
            )
        merged_attrs = dict(self._attributes)
        if attributes:
            merged_attrs.update(attributes)

        record_span(
            name=self._name,
            kind=self._kind,
            operation=self._operation,
            start_time_ns=self._start_time_ns,
            end_time_ns=(
                int(end_time_ns) if end_time_ns is not None else time.time_ns()
            ),
            context=self._parent_context,
            span_id=self._span_id,
            status=final_status,
            execution_mode=final_mode,
            prompt_tokens=final_prompt,
            completion_tokens=final_completion,
            sandbox_role=self._sandbox_role,
            trainer=self._resolved_trainer,
            runtime=self._resolved_runtime,
            phase=self._resolved_phase,
            episode_id=self._resolved_episode_id,
            sample_id=self._resolved_sample_id,
            attempt=self._resolved_attempt,
            step=self._resolved_step,
            error=final_error,
            error_type=final_error_type,
            capture_content=self._capture_content,
            attributes=merged_attrs,
            _trace_id_override=self._standalone_trace_id,
            _external_span_id_override=self._external_span_id,
            _use_active_context=False,
        )

    def __enter__(self) -> SpanHandle:
        if self._token is not None:
            raise RuntimeError(
                "SpanHandle is already active; re-entering is not supported"
            )
        self._token = _ACTIVE_CONTEXT.set(self._child_context)
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, _tb: Any) -> None:
        try:
            if not self._finished:
                if exc is not None:
                    try:
                        self.finish(status=_exception_status(exc), error=exc)
                    except Exception:  # noqa: BLE001 - never mask active exception
                        logger.exception(
                            "[rl-insight] failed to finalize span %r after exception",
                            self._name,
                        )
                else:
                    self.finish()
        finally:
            if self._token is not None:
                _ACTIVE_CONTEXT.reset(self._token)
                self._token = None

    async def __aenter__(self) -> SpanHandle:
        return self.__enter__()

    async def __aexit__(
        self, exc_type: Any, exc: BaseException | None, tb: Any
    ) -> None:
        self.__exit__(exc_type, exc, tb)


def span(
    name: str,
    *,
    kind: str,
    operation: str,
    context: Mapping[str, Any] | AgentTraceContext | None = None,
    span_id: str | None = None,
    execution_mode: str | None = None,
    sandbox_role: str | None = None,
    trainer: str | None = None,
    runtime: str | None = None,
    phase: str | None = None,
    episode_id: str | None = None,
    sample_id: str | None = None,
    attempt: int | None = None,
    step: int | None = None,
    start_time_ns: int | None = None,
    capture_content: bool | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> SpanHandle:
    """Create a sync/async operation span under the active or supplied context."""
    resolved = _resolve_call_context(
        context=context,
        use_active_context=True,
        require_episode_match=False,
        episode_id=episode_id,
        trainer=trainer,
        runtime=runtime,
        phase=phase,
        sample_id=sample_id,
        attempt=attempt,
        step=step,
        capture_content=capture_content,
    )
    return SpanHandle(
        name=name,
        kind=kind,
        operation=operation,
        parent_context=resolved.parent_ctx,
        span_id=span_id,
        execution_mode=execution_mode,
        sandbox_role=sandbox_role,
        trainer=resolved.trainer,
        runtime=resolved.runtime,
        phase=resolved.phase,
        episode_id=resolved.episode_id,
        sample_id=resolved.sample_id,
        attempt=resolved.attempt,
        step=resolved.step,
        start_time_ns=start_time_ns,
        capture_content=resolved.capture_content,
        attributes=attributes,
    )


class EpisodeHandle:
    """Sole owner of Episode-level metrics and the Episode root span."""

    def __init__(
        self,
        *,
        episode_id: str,
        trainer: str = "standalone",
        runtime: str = "unknown",
        phase: str = "train",
        sample_id: str | None = None,
        attempt: int | None = None,
        step: int | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_context: Mapping[str, Any] | AgentTraceContext | None = None,
        sampled: bool | None = None,
        start_time_ns: int | None = None,
        capture_content: bool = False,
        name: str = "agent_episode",
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        self._episode_id = _require_non_empty_episode_id(episode_id)
        self._trainer = normalize_label(trainer, default="standalone")
        self._runtime = normalize_label(runtime, default="unknown")
        self._phase = validate_enum(phase, allowed=PHASES, field_name="phase")
        self._sample_id = str(sample_id) if sample_id is not None else None
        self._attempt = int(attempt) if attempt is not None else None
        self._step = int(step) if step is not None else None
        self._capture_content = bool(capture_content)
        self._name = str(name)
        self._attributes: dict[str, Any] = dict(attributes or {})
        self._start_time_ns = (
            int(start_time_ns) if start_time_ns is not None else time.time_ns()
        )
        self._finished = False
        self._lock = threading.Lock()
        self._token: Token[AgentTraceContext | None] | None = None

        outer_ctx = (
            parse_context(parent_context) if parent_context is not None else None
        )
        if outer_ctx is not None:
            if trace_id is not None:
                normalized_trace_id = normalize_trace_id(trace_id)
                if normalized_trace_id != outer_ctx.trace_id:
                    raise ValueError("trace_id conflicts with parent_context.trace_id")
                resolved_trace_id = normalized_trace_id
            else:
                resolved_trace_id = outer_ctx.trace_id
            self._parent_span_id: str | None = outer_ctx.span_id
            if sampled is not None:
                trace_flags = (
                    (outer_ctx.trace_flags | 0x01)
                    if sampled
                    else (outer_ctx.trace_flags & ~0x01)
                )
            else:
                trace_flags = outer_ctx.trace_flags
        else:
            resolved_trace_id = normalize_trace_id(trace_id)
            self._parent_span_id = None
            trace_flags = 1 if (sampled is None or sampled) else 0

        resolved_span_id, external_span_id = _resolve_span_id(
            span_id, namespace=self._episode_id
        )
        if self._parent_span_id is not None:
            if span_id is not None and resolved_span_id == self._parent_span_id:
                raise ValueError("span_id must differ from parent_context.span_id")
            while resolved_span_id == self._parent_span_id:
                resolved_span_id = new_span_id()
        self._external_span_id = external_span_id
        self._root_context = AgentTraceContext(
            trace_id=resolved_trace_id,
            span_id=resolved_span_id,
            episode_id=self._episode_id,
            trace_flags=trace_flags,
            trainer=self._trainer,
            runtime=self._runtime,
            phase=self._phase,
            sample_id=self._sample_id,
            attempt=self._attempt,
            step=self._step,
            capture_content=self._capture_content,
        )

    @property
    def episode_id(self) -> str:
        return self._episode_id

    @property
    def trace_id(self) -> str:
        return self._root_context.trace_id

    @property
    def span_id(self) -> str:
        return self._root_context.span_id

    @property
    def root_context(self) -> AgentTraceContext:
        return self._root_context

    @property
    def context(self) -> AgentTraceContext:
        active = current_context()
        if (
            active is not None
            and active.trace_id == self._root_context.trace_id
            and active.episode_id == self._root_context.episode_id
        ):
            return active
        return self._root_context

    def export_context(self) -> dict[str, Any]:
        """Export the active context within this episode (or episode root) for RPCs."""
        return self.context.to_carrier()

    def set_attribute(self, key: str, value: Any) -> None:
        self._attributes[str(key)] = value

    def span(
        self,
        name: str,
        *,
        kind: str,
        operation: str,
        span_id: str | None = None,
        execution_mode: str | None = None,
        sandbox_role: str | None = None,
        start_time_ns: int | None = None,
        capture_content: bool | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> SpanHandle:
        """Create a child operation span nested under the current active span or episode root."""
        active_ctx = self.context
        effective_capture = (
            active_ctx.capture_content
            if capture_content is None
            else bool(capture_content)
        )
        return SpanHandle(
            name=name,
            kind=kind,
            operation=operation,
            parent_context=active_ctx,
            span_id=span_id,
            execution_mode=execution_mode,
            sandbox_role=sandbox_role,
            start_time_ns=start_time_ns,
            capture_content=effective_capture,
            attributes=attributes,
        )

    def record_span(
        self,
        *,
        name: str,
        kind: str,
        operation: str,
        start_time_ns: int,
        end_time_ns: int,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        status: str = "ok",
        execution_mode: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        sandbox_role: str | None = None,
        error: BaseException | str | None = None,
        error_type: str | None = None,
        capture_content: bool | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> str:
        """Record a completed child span inside this episode (streaming or post-hoc)."""
        active_ctx = self.context
        effective_capture = (
            active_ctx.capture_content
            if capture_content is None
            else bool(capture_content)
        )
        return record_span(
            name=name,
            kind=kind,
            operation=operation,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            context=active_ctx,
            span_id=span_id,
            parent_span_id=parent_span_id,
            status=status,
            execution_mode=execution_mode,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            sandbox_role=sandbox_role,
            error=error,
            error_type=error_type,
            capture_content=effective_capture,
            attributes=attributes,
        )

    def finish(
        self,
        *,
        status: str = "ok",
        end_time_ns: int | None = None,
        task_reward: float | None = None,
        task_finished: bool | None = None,
        retained_count: int | None = None,
        dropped_count: int | None = None,
        truncated_count: int | None = None,
        error: BaseException | str | None = None,
        error_type: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        """Finalize the episode and emit episode metrics + root span exactly once."""
        if retained_count is not None and int(retained_count) < 0:
            raise ValueError("retained_count must be non-negative")
        if dropped_count is not None and int(dropped_count) < 0:
            raise ValueError("dropped_count must be non-negative")
        if truncated_count is not None and int(truncated_count) < 0:
            raise ValueError("truncated_count must be non-negative")
        resolved_status = validate_enum(
            status, allowed=EPISODE_STATUSES, field_name="status"
        )
        with self._lock:
            if self._finished:
                logger.debug(
                    "[rl-insight] Episode %r finish() already called; ignoring duplicate.",
                    self._episode_id,
                )
                return
            self._finished = True

        end_ns = max(
            self._start_time_ns,
            int(end_time_ns) if end_time_ns is not None else time.time_ns(),
        )
        duration_s = (end_ns - self._start_time_ns) / _NS_PER_SECOND

        # Metrics are always emitted independently of trace sampling decisions.
        _safe_metric_count(
            METRIC_EPISODES_TOTAL,
            1.0,
            trainer=self._trainer,
            runtime=self._runtime,
            phase=self._phase,
            status=resolved_status,
        )
        _safe_metric_histogram(
            METRIC_EPISODE_DURATION_SECONDS,
            duration_s,
            buckets=DEFAULT_DURATION_BUCKETS,
            trainer=self._trainer,
            runtime=self._runtime,
            phase=self._phase,
            status=resolved_status,
        )
        if retained_count is not None and int(retained_count) > 0:
            _safe_metric_count(
                METRIC_OUTPUTS_TOTAL,
                float(int(retained_count)),
                trainer=self._trainer,
                runtime=self._runtime,
                disposition="retained",
            )
        if dropped_count is not None and int(dropped_count) > 0:
            _safe_metric_count(
                METRIC_OUTPUTS_TOTAL,
                float(int(dropped_count)),
                trainer=self._trainer,
                runtime=self._runtime,
                disposition="dropped",
            )

        merged_caller = dict(self._attributes)
        if attributes:
            merged_caller.update(attributes)
        span_attrs = filter_span_attributes(
            merged_caller,
            capture_content=self._capture_content,
            strip_reserved=True,
        )
        span_attrs.update(
            {
                "agent.kind": "episode",
                "agent.episode_id": self._episode_id,
                "agent.trainer": self._trainer,
                "agent.runtime": self._runtime,
                "agent.phase": self._phase,
                "agent.status": resolved_status,
            }
        )
        if self._sample_id is not None:
            span_attrs["agent.sample_id"] = self._sample_id
        if self._attempt is not None:
            span_attrs["agent.attempt"] = self._attempt
        if self._step is not None:
            span_attrs["agent.step"] = self._step
        # Strictly omit absent or non-finite task_reward rather than filling with 0.0.
        if task_reward is not None and math.isfinite(float(task_reward)):
            span_attrs["agent.task_reward"] = float(task_reward)
        if task_finished is not None:
            span_attrs["agent.task_finished"] = bool(task_finished)
        if retained_count is not None:
            span_attrs["agent.outputs.retained"] = int(retained_count)
        if dropped_count is not None:
            span_attrs["agent.outputs.dropped"] = int(dropped_count)
        if truncated_count is not None:
            span_attrs["agent.outputs.truncated"] = int(truncated_count)
        if self._external_span_id is not None:
            span_attrs["agent.external_span_id"] = self._external_span_id
        _apply_error_fields(span_attrs, error=error, error_type=error_type)

        span_context: dict[str, Any] = {
            "trace_id": self._root_context.trace_id,
            "span_id": self._root_context.span_id,
            "trace_flags": self._root_context.trace_flags,
        }
        if self._parent_span_id is not None:
            span_context["parent_span_id"] = self._parent_span_id

        _safe_trace_span(
            name=self._name,
            start_time_ns=self._start_time_ns,
            end_time_ns=end_ns,
            attributes=span_attrs,
            span_context=span_context,
        )

    def __enter__(self) -> EpisodeHandle:
        if self._token is not None:
            raise RuntimeError(
                "EpisodeHandle is already active; re-entering is not supported"
            )
        self._token = _ACTIVE_CONTEXT.set(self._root_context)
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, _tb: Any) -> None:
        try:
            if not self._finished:
                if exc is not None:
                    try:
                        self.finish(status=_exception_status(exc), error=exc)
                    except Exception:  # noqa: BLE001 - never mask active exception
                        logger.exception(
                            "[rl-insight] failed to finalize episode %r after exception",
                            self._episode_id,
                        )
                else:
                    self.finish(status="ok")
        finally:
            if self._token is not None:
                _ACTIVE_CONTEXT.reset(self._token)
                self._token = None

    async def __aenter__(self) -> EpisodeHandle:
        return self.__enter__()

    async def __aexit__(
        self, exc_type: Any, exc: BaseException | None, tb: Any
    ) -> None:
        self.__exit__(exc_type, exc, tb)


def episode(
    *,
    episode_id: str,
    trainer: str = "standalone",
    runtime: str = "unknown",
    phase: str = "train",
    sample_id: str | None = None,
    attempt: int | None = None,
    step: int | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_context: Mapping[str, Any] | AgentTraceContext | None = None,
    sampled: bool | None = None,
    start_time_ns: int | None = None,
    capture_content: bool = False,
    name: str = "agent_episode",
    attributes: Mapping[str, Any] | None = None,
) -> EpisodeHandle:
    """Create one framework-agnostic Agent Loop Episode handle."""
    return EpisodeHandle(
        episode_id=episode_id,
        trainer=trainer,
        runtime=runtime,
        phase=phase,
        sample_id=sample_id,
        attempt=attempt,
        step=step,
        trace_id=trace_id,
        span_id=span_id,
        parent_context=parent_context,
        sampled=sampled,
        start_time_ns=start_time_ns,
        capture_content=capture_content,
        name=name,
        attributes=attributes,
    )
