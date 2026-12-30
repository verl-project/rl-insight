#!/usr/bin/env python3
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

"""Run the rl-insight quick-start demo workload for the quick_start_demo dashboard.

This is the finite-loop version of the ``monitor_demo.py`` example in
``docs/tutorial/quick_start.md``.  It needs no accelerator and exists only
because the demo dashboard has no upstream training script of its own.
"""

from __future__ import annotations

import argparse
import os
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", default="http://127.0.0.1:18080")
    parser.add_argument("--project", default="quick_start_demo")
    parser.add_argument("--experiment", default="quick_start_demo")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--sleep-trace", type=float, default=2.0)
    parser.add_argument("--sleep-step", type=float, default=0.5)
    args = parser.parse_args()

    os.environ["RL_INSIGHT_SERVER_URL"] = args.server_url

    import ray
    import rl_insight as insight

    ray.init(namespace="rl-insight-monitor")
    insight.init(project=args.project, experiment_name=args.experiment)

    labels = {"worker": "trainer_0"}
    for step in range(args.steps):
        with insight.trace_state(
            "rollout_generate", state_lane_id="replica_0", step=step
        ):
            time.sleep(args.sleep_trace)

        insight.metric_count("train_step_total", amount=1, **labels)
        insight.metric_gauge("reward_mean", value=1.0 + step * 0.01, **labels)
        insight.metric_log("reward_mean", value=1.0 + step * 0.01, step=step, **labels)
        insight.metric_histogram(
            "step_latency_ms", value=200 + (step % 5) * 20, **labels
        )
        time.sleep(args.sleep_step)

    # Give the OTLP exporter and hub actor a moment to flush before teardown.
    time.sleep(3.0)
    ray.shutdown()


if __name__ == "__main__":
    main()
