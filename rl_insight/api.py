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

"""High-level monitor API backed by a pluggable monitor client."""

from __future__ import annotations

import functools
import inspect
import logging
import os
import threading
import time
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from omegaconf import DictConfig, OmegaConf

from .client import create_monitor_client
from .client.base import MonitorClient
from .hardware import start_hardware_monitor
from .utils.monitor_config_loader import load_monitor_config
from .utils import MonitorBackend, MonitorEventKind
from .utils.constants import MonitorDefaults
from .utils.protocol import RunContext, normalize_histogram_buckets

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)

__all__ = [
    "finish",
    "get_context",
    "init",
    "metric_count",
    "metric_gauge",
    "metric_histogram",
    "metric_log",
    "trace_op",
    "trace_span",
    "trace_state",
]


@dataclass
class _MonitorState:
    """Per-process singleton state used by ``init`` and emit helpers.

    Attributes:
        enabled: True after ``init`` produced a non-null client.
        client: Backend object with ``apply_event`` (e.g. ``MonitorRayClient``).
        conf: Merged trainer monitor config.
        namespace: Config ``namespace`` used for metric/OTEL resource naming (not Ray actor namespace).
        process_id: String PID added to trace attributes on emit.
        labels: Process-wide labels attached to every metric and trace event.
        hardware_monitor: Hardware monitor started by ``init``, or ``None``.
    """

    enabled: bool = False
    client: Any | None = None
    conf: DictConfig | None = None
    namespace: str = ""
    process_id: str = field(default_factory=lambda: str(os.getpid()))
    labels: dict[str, Any] = field(default_factory=dict)
    hardware_monitor: Any | None = None


_STATE = _MonitorState()
_push_bootstrap_lock = threading.Lock()
_push_bootstrap_attempted = False


def init(
    project: str | None = None,
    experiment_name: str | None = None,
    config: Mapping[str, Any] | DictConfig | None = None,
) -> None:
    """Load merged monitor config, create backend client, enable metric/trace helpers (once per process).

    Args:
        project: Optional project name attached to all metrics and traces as the ``project`` label/attribute.
        experiment_name: Optional experiment name attached to all metrics and traces as the
            ``experiment_name`` label/attribute. The Ray Hub appends one execution suffix;
            ``get_context().experiment_name`` returns the resulting telemetry name.
        config: Optional dict-like or ``DictConfig`` overrides merged into training defaults; see ``load_monitor_config``.

    Note:
        Repeated calls are ignored with ``RuntimeWarning``. Ray backend requires ``ray.init()`` first.
        The first initialization fixes the Hub's experiment names, using defaults if omitted.
    """
    global _STATE
    if _STATE.enabled:
        warnings.warn(
            "[rl-insight] monitor.init() called more than once; "
            "ignoring re-initialization.",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    monitor_conf = load_monitor_config(config)
    backend = str(OmegaConf.select(monitor_conf, "server.backend") or "").strip()
    metadata = {
        "project": project if project is not None else MonitorDefaults.PROJECT_NAME,
        "experiment_name": experiment_name
        if experiment_name is not None
        else MonitorDefaults.EXPERIMENT_NAME,
    }
    # Only the Ray backend talks to the external RL-Insight server; direct-emit
    # backends (e.g. push) intentionally run without a server URL.
    if backend == MonitorBackend.RAY and not str(monitor_conf.server.url).strip():
        logger.error(
            "[rl-insight] RL-Insight server URL is required; set RL_INSIGHT_SERVER_URL "
            "or server.url in init config. Skipping monitoring initialization."
        )
        return
    try:
        OmegaConf.update(monitor_conf, "run_metadata", metadata, force_add=True)
        client = create_monitor_client(monitor_conf)
        if client is None:
            return
        hardware_monitor = start_hardware_monitor(monitor_conf, client, metadata)
        _STATE = _MonitorState(
            enabled=client is not None,
            client=client,
            conf=monitor_conf,
            namespace=str(monitor_conf.server.namespace),
            labels=metadata,
            hardware_monitor=hardware_monitor,
        )
    except Exception as e:
        logger.error(
            "[rl-insight] Monitoring initialization failed (%s): %s",
            type(e).__name__,
            e,
            exc_info=True,
        )


def _prepare_monitor_client(conf: DictConfig | None = None) -> MonitorClient | None:
    """Get the local client or prepare it without formal initialization."""
    if _STATE.client is None:
        try:
            _STATE.client = create_monitor_client(conf)
        except Exception:
            logger.exception("[rl-insight] Cannot prepare monitor client")
    return _STATE.client


def _get_worker_client() -> MonitorClient | None:
    """Reuse the local client, or connect to Ray / start Push for a worker."""
    if _STATE.client is not None:
        return _STATE.client

    try:
        conf = load_monitor_config()
        backend = str(OmegaConf.select(conf, "server.backend") or "").strip()
        if backend == MonitorBackend.RAY:
            conf.pop("run_metadata", None)
            return _prepare_monitor_client(conf)
        if backend == MonitorBackend.PUSH:
            _start_push_worker(conf)
    except Exception:
        logger.exception("[rl-insight] Cannot start worker monitor client")
    return _STATE.client


def _start_push_worker(conf: DictConfig) -> None:
    global _push_bootstrap_attempted
    with _push_bootstrap_lock:
        if _STATE.client is not None or _push_bootstrap_attempted:
            return
        _push_bootstrap_attempted = True
        from .client.push.client import get_push_task_names

        project, experiment_name = get_push_task_names(conf)
        init(project=project, experiment_name=experiment_name)


def get_context() -> RunContext | None:
    """Return the current job's Run identity and live status.

    Uses the process's monitor client when ``init`` has run; otherwise reads the
    job's Monitor Hub, so rollout workers and other processes that never call
    ``init`` resolve the same Run identity. Returns ``None`` when neither is
    available.
    """
    if _STATE.client is not None:
        try:
            context = _STATE.client.get_context()
        except Exception as e:
            logger.error(
                "[rl-insight] Cannot read monitoring Context (%s): %s",
                type(e).__name__,
                e,
                exc_info=True,
            )
        else:
            if context is not None:
                return context
    try:
        import ray
        from ray.exceptions import RayError

        from .client.ray.client import _current_job_actor_name
        from .utils.constants import MonitorRayActor

        if not ray.is_initialized():
            return None
        try:
            handle = ray.get_actor(
                _current_job_actor_name(), namespace=MonitorRayActor.NAMESPACE
            )
            return ray.get(handle.get_context.remote(), timeout=10.0)
        except (ValueError, AttributeError, RayError):
            return None
    except Exception as e:
        logger.debug(
            "[rl-insight] Cannot resolve the job Run context (%s): %s",
            type(e).__name__,
            e,
        )
        return None


def finish() -> None:
    """Stop the local hardware monitor and close the monitor client.

    Closing releases pollers and sinks when the client supports it. This does
    not stop the server stack or the per-node hardware actors; Ray reclaims
    each actor when the process that created it exits.
    """
    global _STATE
    hardware_monitor = _STATE.hardware_monitor
    if hardware_monitor is not None:
        hardware_monitor.stop()
    client = _STATE.client
    if client is not None and hasattr(client, "close"):
        try:
            client.close()
        except Exception:  # noqa: BLE001 - close errors are ignored during shutdown
            logger.warning(
                "[rl-insight] Failed to flush monitoring data during finish()",
                exc_info=True,
            )
    _STATE = _MonitorState()
    _LANES.clear()


def metric_count(
    name: str, amount: float = 1.0, documentation: str = "", **labels: Any
) -> None:
    """Record a counter increment.

    Args:
        name: Metric name.
        amount: Increment amount (typically 1.0).
        documentation: Help string; default derived from ``name``.
        **labels: Extra label key-values attached to the event.
    """
    doc = documentation or f"Counter {name}"
    _emit(MonitorEventKind.COUNTER, name, float(amount), doc, labels)


def metric_gauge(
    name: str, value: float, documentation: str = "", **labels: Any
) -> None:
    """Record the latest value for a Prometheus gauge.

    Args:
        name: Metric name.
        value: Current value.
        documentation: Help string.
        **labels: Extra labels attached to the event.
    """
    doc = documentation or f"Gauge {name}"
    _emit(MonitorEventKind.GAUGE, name, float(value), doc, labels)


def metric_histogram(
    name: str,
    value: float,
    documentation: str = "",
    *,
    buckets: Sequence[float] | None = None,
    **labels: Any,
) -> None:
    """Record one sample into a Prometheus histogram.

    Args:
        name: Metric name.
        value: Observed sample.
        documentation: Help string.
        buckets: Optional finite upper-bound bucket sequence for the histogram.
        **labels: Extra labels attached to the event.
    """
    doc = documentation or f"Histogram {name}"
    _emit(MonitorEventKind.HISTOGRAM, name, float(value), doc, labels, buckets=buckets)


def metric_log(
    name: str,
    value: float,
    *,
    step: int,
    **labels: Any,
) -> None:
    """Record a metric value for one training step in Tempo.

    Args:
        name: Metric name.
        value: Observed value.
        step: Training step.
        **labels: Extra attributes attached to the record.
    """
    if not _STATE.enabled or _STATE.client is None:
        return
    # Tempo requires span timestamps; this is a point record, not a duration.
    now = time.time_ns()
    _emit_trace_span(
        name="metric_log",
        start_time_ns=now,
        end_time_ns=now,
        attributes={
            **labels,
            "monitor.trace_segment": "metric_log",
            "metric.name": name,
            "metric.value": float(value),
            "global_step": int(step),
        },
    )


@dataclass
class _LaneState:
    """Per-lane state so a lane reports one state at a time."""

    occupant: str | None = None
    count: int = 0
    start_ns: int = 0
    attributes: dict[str, Any] = field(default_factory=dict)


# lane_id -> _LaneState, guarded by the lock for thread + coroutine safety.
_LANES: dict[str, _LaneState] = {}
_LANES_LOCK = threading.Lock()


@contextmanager
def trace_state(
    state_name: str,
    *,
    state_lane_id: str | None = None,
    **labels: Any,
) -> Generator[None, None, None]:
    """Record a named runtime state as a timeline interval on a logical lane.

    Overlapping states on the same ``state_lane_id`` are collapsed so that only
    one state is reported at any instant: same-name overlaps merge into one span,
    and a different-named state entered while the lane is occupied is dropped.

    ``state_lane_id`` groups spans into timeline columns/lanes, so Grafana can
    show one row per worker, replica, or process:

    ``time ->        t0              t1              t2              t3              t4``
    ``replica_0     | [generate responses---------------------------] [sync weights-----]``
    ``replica_1     | [generate responses---------------------------] [sync weights-----]``
    ``actor_worker_0   |       [compute logprob----] [update policy-----------------------]``
    ``actor_worker_1   |       [compute logprob----] [update policy-----------------------]``
    ``actor_worker_2   |       [compute logprob----] [update policy-----------------------]``
    ``actor_worker_3   |       [compute logprob----] [update policy-----------------------]``
    ``actor_worker_4   |       [compute logprob----] [update policy-----------------------]``
    ``actor_worker_5   |       [compute logprob----] [update policy-----------------------]``
    ``actor_worker_6   |       [compute logprob----] [update policy-----------------------]``
    ``actor_worker_7   |       [compute logprob----] [update policy-----------------------]``

    Args:
        state_name: Span name and human-readable state label (e.g. ``"rollout"``).
        state_lane_id: Optional id for grouping state intervals in trace UIs (swim lane).
            Defaults to the current OS process id: one lane per process unless you pass
            a custom id (e.g. Ray worker).
        **labels: Extra span attributes. Keys ``state_name``, ``state_lane_id``, and
            ``monitor.trace_segment`` cannot be overridden; they are set after merging.

    Yields:
        Control during the covered code block; the span is emitted on exit.
    """

    if _prepare_monitor_client() is None:
        yield
        return

    lane_id = state_lane_id if state_lane_id is not None else _STATE.process_id
    attributes = {
        **labels,
        "monitor.trace_segment": "state_interval",
        "state_name": state_name,
        "state_lane_id": lane_id,
    }

    with _LANES_LOCK:
        lane = _LANES.setdefault(lane_id, _LaneState())
        if lane.occupant is None:  # idle lane: take it and open the interval
            lane.occupant = state_name
            lane.count = 1
            lane.start_ns = time.time_ns()
            lane.attributes = attributes
            counted = True
        elif state_name == lane.occupant:  # same-name overlap: keep the union open
            lane.count += 1
            counted = True
        else:  # different name while occupied: shadowed, not reported
            counted = False

    try:
        yield
    finally:
        emit_args: tuple[str, int, int, dict[str, Any]] | None = None
        with _LANES_LOCK:
            # Identity check guards against finish() replacing the lane mid-block.
            if counted and _LANES.get(lane_id) is lane:
                lane.count -= 1
                if lane.count == 0:  # occupant closed: emit merged span, free lane
                    emit_args = (
                        state_name,
                        lane.start_ns,
                        time.time_ns(),
                        lane.attributes,
                    )
                    _LANES.pop(lane_id, None)
        # Emit outside the lock so the backend submit never blocks other callers.
        if emit_args is not None:
            _emit_trace_span(
                name=emit_args[0],
                start_time_ns=emit_args[1],
                end_time_ns=emit_args[2],
                attributes=emit_args[3],
                client=_STATE.client,
            )


def trace_span(
    *,
    name: str,
    start_time_ns: int,
    end_time_ns: int,
    attributes: Mapping[str, Any],
    span_context: Mapping[str, Any] | None = None,
) -> None:
    """Report one completed span directly through the existing TRACE event path.

    This is the general-purpose direct reporting interface: the caller supplies a
    final span name, explicit start/end times, and attributes. RL-Insight does not
    re-time, validate, or normalize any of them; it copies ``attributes`` and hands
    the event to the backend fire-and-forget. Unlike ``trace_op``/``trace_state``,
    no ``monitor.trace_segment`` marker is added.

    Args:
        name: Final span name; the backend does not override it.
        start_time_ns: Span start as Unix epoch nanoseconds (caller-provided).
        end_time_ns: Span end as Unix epoch nanoseconds (caller-provided).
        attributes: Span attributes. Values must be OpenTelemetry scalars (``str``,
            ``bool``, ``int``, ``float``) or homogeneous sequences of them; the
            mapping is copied so later caller mutation does not affect the event.
        span_context: Optional distributed span identity mapping containing
            ``trace_id``, ``span_id``, optional ``parent_span_id``, and optional
            ``trace_flags``.

    Note:
        No-op when monitoring is disabled. Init-level labels (``process_id`` and the
        ``init`` labels) are merged in by the shared emit helper.
    """
    _emit_trace_span(
        name=name,
        start_time_ns=start_time_ns,
        end_time_ns=end_time_ns,
        attributes=attributes,
        span_context=span_context,
    )


class _TraceOpInvocation:
    """Shared lifecycle for one ``trace_op`` call, used by both wrappers.

    Owns the disabled fast path, attribute assembly, timing, and best-effort span
    emission, so the sync and async wrappers only differ by ``func(...)`` vs
    ``await func(...)``. An ``extra_labels`` callback that raises is downgraded to
    a ``RuntimeWarning`` and never replaces the wrapped function's result,
    exception, or cancellation.
    """

    def __init__(
        self,
        *,
        name: str | None,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        static_labels: dict[str, Any],
        extra_labels: Callable[[Any], Mapping[str, Any]] | None,
    ) -> None:
        # Snapshot the enabled state once so timing and emit stay consistent.
        self._enabled = _STATE.enabled and _STATE.client is not None
        self.name = name or func.__qualname__
        self._start_time_ns = 0
        if not self._enabled:
            return
        self.attributes = dict(static_labels)
        if extra_labels is not None and args:
            try:
                self.attributes.update(extra_labels(args[0]))
            except Exception:  # observation failure, not a business error
                warnings.warn(
                    "[rl-insight] trace_op extra_labels callback failed; "
                    "keeping static labels only.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def __enter__(self) -> _TraceOpInvocation:
        if self._enabled:
            self._start_time_ns = time.time_ns()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Emit even when the wrapped call raised or was cancelled; never suppress it.
        # Returning None (not False) keeps the exception propagating and satisfies mypy.
        if self._enabled:
            trace_span(
                name=self.name,
                start_time_ns=self._start_time_ns,
                end_time_ns=time.time_ns(),
                attributes={**self.attributes, "monitor.trace_segment": "duration"},
            )


def trace_op(
    name: str | None = None,
    *,
    extra_labels: Callable[[Any], Mapping[str, Any]] | None = None,
    **static_labels: Any,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that records one root duration span per call (sync or async).

    Coroutine functions are wrapped so timing brackets the ``await`` lifecycle and
    the wrapped callable stays a coroutine function. Both wrappers share one
    invocation implementation and ultimately report through :func:`trace_span`;
    a ``monitor.trace_segment=duration`` marker is always written last.

    Attribute override order is ``static_labels`` -> ``extra_labels`` ->
    ``monitor.trace_segment``.

    Args:
        name: Span name; defaults to ``func.__qualname__``.
        extra_labels: If set, ``extra_labels(first_positional_arg)`` is merged after
            ``static_labels`` before the wrapped call. The first positional is often
            ``self`` for bound methods; not called if there are no positional args.
        **static_labels: Extra attributes attached to every span for this operation.

    Returns:
        Decorator that wraps sync or async functions with span timing.

    Note:
        A raising or cancelled call still emits a span. An ``extra_labels`` failure
        warns and falls back without changing the wrapped function's result,
        exception, or cancellation. To set attributes derived from the return value,
        report the span directly with :func:`trace_span`.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        """Attach a sync or async span-timing wrapper based on ``func``."""
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with _TraceOpInvocation(
                    name=name,
                    func=func,
                    args=args,
                    static_labels=static_labels,
                    extra_labels=extra_labels,
                ):
                    return await func(*args, **kwargs)

            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with _TraceOpInvocation(
                name=name,
                func=func,
                args=args,
                static_labels=static_labels,
                extra_labels=extra_labels,
            ):
                return func(*args, **kwargs)

        return sync_wrapper

    return decorator


def _emit(
    kind: str,
    name: str,
    value: float,
    documentation: str,
    labels: dict[str, Any],
    *,
    buckets: Sequence[float] | None = None,
) -> None:
    """If monitoring is on, forward a Prometheus metric event to the hub.

    Args:
        kind: One of ``MonitorEventKind`` counter/gauge/histogram strings.
        name: Metric name.
        value: Sample or increment amount.
        documentation: Help text stored with the series.
        labels: Label dimensions for the observation.
        buckets: Optional custom histogram bucket boundaries.
    """
    if not _STATE.enabled or _STATE.client is None:
        return
    try:
        event: dict[str, Any] = {
            "kind": kind,
            "name": name,
            "documentation": documentation,
            "value": value,
            "labels": {**_STATE.labels, **labels},
        }
        if buckets is not None:
            event["buckets"] = normalize_histogram_buckets(buckets)
        _STATE.client.apply_event(event)
    except Exception as e:
        logger.error(
            "[rl-insight] Cannot submit metric %r (%s): %s",
            name,
            type(e).__name__,
            e,
            exc_info=True,
        )


def _emit_trace_span(
    *,
    name: str,
    start_time_ns: int,
    end_time_ns: int,
    attributes: Mapping[str, Any],
    span_context: Mapping[str, Any] | None = None,
    client: Any | None = None,
) -> None:
    """If monitoring is on, send one OTLP span event (hub may no-op if OTLP is disabled).

    Args:
        name: Span name.
        start_time_ns: Span start (nanoseconds).
        end_time_ns: Span end (nanoseconds).
        attributes: Span attributes; ``process_id`` and init-level labels are merged in before send.
        span_context: Optional distributed span identity for parent-child linking.
    """
    if client is None and _STATE.enabled:
        client = _STATE.client
    if client is None:
        return

    try:
        merged_attributes: dict[str, Any] = {
            "process_id": _STATE.process_id,
            **_STATE.labels,
        }
        merged_attributes.update(attributes)
        event: dict[str, Any] = {
            "kind": MonitorEventKind.TRACE,
            "name": name,
            "start_time_ns": int(start_time_ns),
            "end_time_ns": int(end_time_ns),
            "attributes": merged_attributes,
        }
        if span_context is not None:
            event["span_context"] = dict(span_context)
        client.apply_event(event)
    except Exception as e:
        logger.error(
            "[rl-insight] Cannot submit trace %r (%s): %s",
            name,
            type(e).__name__,
            e,
            exc_info=True,
        )
