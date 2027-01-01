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

"""PR CI guard: every bundled dashboard must have a nightly check job.

The nightly workflow names each job ``check_<dashboard-title>``.  Adding or
renaming a dashboard under ``rl_insight/config/services/grafana/dashboards``
must therefore also add or rename the matching job in
``.github/workflows/nightly_ascend_e2e.yml`` and wire it to the corresponding
case in ``tests/monitor/ascend_nightly/verify_e2e.py``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

from rl_insight.utils.constants import MonitorPaths

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BUNDLED_DASHBOARDS = Path(MonitorPaths.GRAFANA_DASHBOARDS_DIR)
_NIGHTLY_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "nightly_ascend_e2e.yml"
_VERIFIER = _REPO_ROOT / "tests" / "monitor" / "ascend_nightly" / "verify_e2e.py"


def _bundled_dashboard_titles() -> dict[str, Path]:
    titles: dict[str, Path] = {}
    for path in sorted(_BUNDLED_DASHBOARDS.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        spec = payload.get("spec", payload)
        title = spec.get("title") or path.stem
        titles[title] = path
    return titles


def _nightly_jobs() -> dict[str, dict]:
    workflow = yaml.safe_load(_NIGHTLY_WORKFLOW.read_text(encoding="utf-8"))
    return workflow.get("jobs", {})


def _verifier_case_config() -> dict[str, dict]:
    spec = importlib.util.spec_from_file_location(
        "_ascend_nightly_verify_e2e", _VERIFIER
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CASE_CONFIG


def test_every_bundled_dashboard_has_matching_nightly_check_job() -> None:
    titles = _bundled_dashboard_titles()
    assert titles, "no bundled dashboards found"

    jobs = _nightly_jobs()
    expected_jobs = {f"check_{title}" for title in titles}
    missing = sorted(expected_jobs - set(jobs))
    assert not missing, (
        "bundled dashboards without a nightly check_<dashboard> job: "
        f"{missing}; expected jobs: {sorted(expected_jobs)}"
    )


def test_nightly_check_jobs_are_wired_to_their_dashboard() -> None:
    case_config = _verifier_case_config()
    jobs = _nightly_jobs()

    for title in _bundled_dashboard_titles():
        job = jobs[f"check_{title}"]
        case_name = job.get("with", {}).get("case_name")
        assert case_name in case_config, (
            f"nightly job check_{title} uses unknown case_name={case_name!r}"
        )
        assert case_config[case_name]["dashboard"] == title, (
            f"nightly job check_{title} is wired to case {case_name!r}, "
            f"whose dashboard is {case_config[case_name]['dashboard']!r}"
        )


def test_nightly_skip_panels_are_explicit_and_valid() -> None:
    case_config = _verifier_case_config()
    panel_titles_by_dashboard: dict[str, set[str]] = {}
    for title, path in _bundled_dashboard_titles().items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        spec = payload.get("spec", payload)
        panel_titles_by_dashboard[title] = {
            element.get("spec", {}).get("title")
            for element in spec.get("elements", {}).values()
            if element.get("kind") == "Panel" and element.get("spec", {}).get("title")
        }

    for case_name, config in case_config.items():
        dashboard = config["dashboard"]
        skip_panels = config.get("skip_panels")
        assert isinstance(skip_panels, dict), (
            f"{case_name}: skip_panels must be an explicit title -> reason mapping"
        )
        panel_titles = panel_titles_by_dashboard[dashboard]
        for title, reason in skip_panels.items():
            assert title in panel_titles, (
                f"{case_name}: skip_panels entry {title!r} is not a panel in "
                f"dashboard {dashboard!r}"
            )
            assert isinstance(reason, str) and reason.strip(), (
                f"{case_name}: skip_panels entry {title!r} must include a reason"
            )
