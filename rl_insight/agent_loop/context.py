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

"""Distributed trace-context propagation and ID mapping for Agent Loop Protocol v2."""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .schema import PHASES, normalize_label, validate_enum

_ZERO_TRACE_ID = "0" * 32
_ZERO_SPAN_ID = "0" * 16
_HEX_2_RE = re.compile(r"^[0-9a-fA-F]{2}$")
_HEX_16_RE = re.compile(r"^[0-9a-fA-F]{16}$")
_HEX_32_RE = re.compile(r"^[0-9a-fA-F]{32}$")


def _is_valid_hex(value: str, expected_len: int) -> bool:
    pattern = (
        _HEX_32_RE
        if expected_len == 32
        else (_HEX_16_RE if expected_len == 16 else _HEX_2_RE)
    )
    if not pattern.fullmatch(value):
        return False
    return int(value, 16) > 0


def new_trace_id() -> str:
    """Return a random non-zero 128-bit W3C trace ID (32 lowercase hex chars)."""
    while True:
        candidate = secrets.token_hex(16)
        if candidate != _ZERO_TRACE_ID:
            return candidate


def new_span_id() -> str:
    """Return a random non-zero 64-bit W3C span ID (16 lowercase hex chars)."""
    while True:
        candidate = secrets.token_hex(8)
        if candidate != _ZERO_SPAN_ID:
            return candidate


def normalize_trace_id(raw_id: str | None) -> str:
    """Preserve a valid non-zero 32-char hex trace ID or generate/derive one."""
    if raw_id is None:
        return new_trace_id()
    text = str(raw_id).strip()
    if not text or text == _ZERO_TRACE_ID:
        raise ValueError("trace_id must be non-empty and non-zero")
    if _is_valid_hex(text, 32):
        return text.lower()
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()
    return digest if digest != _ZERO_TRACE_ID else ("0" * 31 + "1")


def map_external_span_id(raw_id: str, *, namespace: str = "") -> str:
    """Map an external span identifier deterministically to a non-zero 16-char hex ID.

    Valid non-zero 16-char hex IDs are preserved verbatim in lowercase; other
    non-empty identifiers (such as framework-local span names/IDs) are hashed
    deterministically using BLAKE2b-64.
    """
    text = str(raw_id).strip()
    if not text or text == _ZERO_SPAN_ID:
        raise ValueError("span_id must be non-empty and non-zero")
    if _is_valid_hex(text, 16):
        return text.lower()
    payload = f"{namespace}:{text}" if namespace else text
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()
    return digest if digest != _ZERO_SPAN_ID else ("0" * 15 + "1")


def is_native_span_id(raw_id: str) -> bool:
    """Return True when ``raw_id`` is already a valid non-zero 16-char hex span ID."""
    return _is_valid_hex(str(raw_id).strip(), 16)


def parse_traceparent(header: str) -> tuple[str, str, int]:
    """Parse a W3C ``traceparent`` header into ``(trace_id, span_id, trace_flags)``."""
    parts = str(header).strip().split("-")
    if len(parts) != 4:
        raise ValueError(f"Invalid traceparent format: {header!r}")
    version, trace_id, span_id, flags_hex = parts
    if not _HEX_2_RE.fullmatch(version) or version.lower() == "ff":
        raise ValueError(f"Unsupported traceparent version: {version!r}")
    if not _is_valid_hex(trace_id, 32):
        raise ValueError(f"Invalid trace_id in traceparent: {trace_id!r}")
    if not _is_valid_hex(span_id, 16):
        raise ValueError(f"Invalid span_id in traceparent: {span_id!r}")
    if not _HEX_2_RE.fullmatch(flags_hex):
        raise ValueError(f"Invalid trace_flags in traceparent: {flags_hex!r}")
    flags = int(flags_hex, 16)
    return trace_id.lower(), span_id.lower(), flags


def _reconstruct_trace_context(
    trace_id: str,
    span_id: str,
    episode_id: str,
    trace_flags: int,
    trainer: str,
    runtime: str,
    phase: str,
    sample_id: str | None,
    attempt: int | None,
    step: int | None,
) -> AgentTraceContext:
    """Deserialize ``AgentTraceContext`` with ``capture_content`` forced off."""
    return AgentTraceContext(
        trace_id=trace_id,
        span_id=span_id,
        episode_id=episode_id,
        trace_flags=trace_flags,
        trainer=trainer,
        runtime=runtime,
        phase=phase,
        sample_id=sample_id,
        attempt=attempt,
        step=step,
        capture_content=False,
    )


@dataclass(frozen=True)
class AgentTraceContext:
    """Immutable span/episode context propagated within and across processes."""

    trace_id: str
    span_id: str
    episode_id: str
    trace_flags: int = 1
    trainer: str = "standalone"
    runtime: str = "unknown"
    phase: str = "train"
    sample_id: str | None = None
    attempt: int | None = None
    step: int | None = None
    capture_content: bool = False

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # Never propagate local content-capture privileges across pickle/Ray RPCs.
        return (
            _reconstruct_trace_context,
            (
                self.trace_id,
                self.span_id,
                self.episode_id,
                self.trace_flags,
                self.trainer,
                self.runtime,
                self.phase,
                self.sample_id,
                self.attempt,
                self.step,
            ),
        )

    def to_traceparent(self) -> str:
        """Encode W3C Trace Context ``traceparent`` header."""
        return f"00-{self.trace_id}-{self.span_id}-{self.trace_flags & 0xFF:02x}"

    def to_carrier(self) -> dict[str, Any]:
        """Serialize context into a plain dict safe for RPC/HTTP propagation.

        Never includes credentials, endpoint URLs, or ``capture_content=True`` so
        propagated carriers cannot escalate receiver-local content capture policy.
        """
        carrier: dict[str, Any] = {
            "traceparent": self.to_traceparent(),
            "episode_id": self.episode_id,
            "trainer": self.trainer,
            "runtime": self.runtime,
            "phase": self.phase,
        }
        if self.sample_id is not None:
            carrier["sample_id"] = self.sample_id
        if self.attempt is not None:
            carrier["attempt"] = int(self.attempt)
        if self.step is not None:
            carrier["step"] = int(self.step)
        return carrier

    def child(
        self,
        span_id: str,
        *,
        episode_id: str | None = None,
        trainer: str | None = None,
        runtime: str | None = None,
        phase: str | None = None,
        sample_id: str | None = None,
        attempt: int | None = None,
        step: int | None = None,
        capture_content: bool | None = None,
    ) -> AgentTraceContext:
        """Return a derived context pointing at a child ``span_id`` with optional overrides."""
        return AgentTraceContext(
            trace_id=self.trace_id,
            span_id=span_id,
            episode_id=self.episode_id if episode_id is None else episode_id,
            trace_flags=self.trace_flags,
            trainer=self.trainer if trainer is None else trainer,
            runtime=self.runtime if runtime is None else runtime,
            phase=self.phase if phase is None else phase,
            sample_id=self.sample_id if sample_id is None else sample_id,
            attempt=self.attempt if attempt is None else attempt,
            step=self.step if step is None else step,
            capture_content=(
                self.capture_content
                if capture_content is None
                else bool(capture_content)
            ),
        )


def parse_context(
    carrier: Mapping[str, Any] | AgentTraceContext | None,
) -> AgentTraceContext | None:
    """Parse an exported carrier dict or ``AgentTraceContext``.

    Remote carriers always deserialize with ``capture_content=False`` so a
    propagated flag can never override a receiver's stricter local policy.
    """
    if carrier is None:
        return None
    if isinstance(carrier, AgentTraceContext):
        return carrier
    if not isinstance(carrier, Mapping):
        raise ValueError("context carrier must be a mapping or AgentTraceContext")

    if "traceparent" in carrier and carrier["traceparent"]:
        trace_id, span_id, trace_flags = parse_traceparent(str(carrier["traceparent"]))
    elif carrier.get("trace_id") and carrier.get("span_id"):
        raw_trace = str(carrier["trace_id"]).strip()
        raw_span = str(carrier["span_id"]).strip()
        if not _is_valid_hex(raw_trace, 32):
            raise ValueError(f"Invalid trace_id in carrier: {raw_trace!r}")
        if not _is_valid_hex(raw_span, 16):
            raise ValueError(f"Invalid span_id in carrier: {raw_span!r}")
        trace_id = raw_trace.lower()
        span_id = raw_span.lower()
        raw_flags = carrier.get("trace_flags", 1)
        if isinstance(raw_flags, bool) or not isinstance(raw_flags, int):
            raise ValueError("trace_flags in carrier must be an int")
        if raw_flags < 0 or raw_flags > 0xFF:
            raise ValueError("trace_flags in carrier must be 0..255")
        trace_flags = raw_flags
    else:
        raise ValueError(
            "carrier must contain 'traceparent' or ('trace_id', 'span_id')"
        )

    raw_episode_id = carrier.get("episode_id")
    episode_id = str(raw_episode_id) if raw_episode_id is not None else ""

    raw_phase = carrier.get("phase")
    phase = (
        validate_enum(str(raw_phase), allowed=PHASES, field_name="phase")
        if raw_phase is not None
        else "train"
    )

    raw_sample_id = carrier.get("sample_id")
    sample_id = str(raw_sample_id) if raw_sample_id is not None else None

    raw_attempt = carrier.get("attempt")
    attempt = int(raw_attempt) if raw_attempt is not None else None

    raw_step = carrier.get("step")
    step = int(raw_step) if raw_step is not None else None

    return AgentTraceContext(
        trace_id=trace_id,
        span_id=span_id,
        episode_id=episode_id,
        trace_flags=trace_flags,
        trainer=normalize_label(carrier.get("trainer"), default="standalone"),
        runtime=normalize_label(carrier.get("runtime"), default="unknown"),
        phase=phase,
        sample_id=sample_id,
        attempt=attempt,
        step=step,
        capture_content=False,
    )


_ACTIVE_CONTEXT: ContextVar[AgentTraceContext | None] = ContextVar(
    "rl_insight_agent_loop_active_context", default=None
)


def current_context() -> AgentTraceContext | None:
    """Return the currently active :class:`AgentTraceContext` in this task/thread."""
    return _ACTIVE_CONTEXT.get()


def export_context() -> dict[str, Any] | None:
    """Export the active span/episode context as a serializable carrier dict."""
    ctx = _ACTIVE_CONTEXT.get()
    return ctx.to_carrier() if ctx is not None else None
