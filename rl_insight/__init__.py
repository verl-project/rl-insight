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

"""Online monitoring APIs.

Public symbols are loaded lazily so ``rl-insight server ...`` can start without
importing trainer-side optional dependencies such as Ray or OpenTelemetry.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Any


def _get_version() -> str:
    """Resolve the package version.

    Reads ``pyproject.toml`` first so a source checkout reports the branch's
    actual version, then falls back to installed metadata.
    """
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject.is_file():
        try:
            for line in pyproject.read_text().splitlines():
                if line.startswith("version"):
                    return line.split("=")[-1].strip().strip('"')
        except OSError:
            pass

    try:
        return _pkg_version("rl-insight")
    except PackageNotFoundError:
        pass
    return "unknown"


__version__ = _get_version()

_EXPORTS = {
    "agent_loop_session": ".agent_loop",
    "finish": ".api",
    "get_context": ".api",
    "init": ".api",
    "metric_count": ".api",
    "metric_gauge": ".api",
    "metric_histogram": ".api",
    "metric_log": ".api",
    "trace_op": ".api",
    "trace_span": ".api",
    "trace_state": ".api",
    "update_prometheus_config": ".utils",
    "RuntimeConfigError": ".utils.monitor_config_loader",
    "serialize_runtime_config": ".utils.monitor_config_loader",
    "deserialize_runtime_config": ".utils.monitor_config_loader",
    "runtime_config_env": ".utils.monitor_config_loader",
}

__all__ = list(_EXPORTS) + ["__version__"]


def __getattr__(name: str) -> Any:
    """Load public exports on first access."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
