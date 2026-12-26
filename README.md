<p align="center">
  <img src="https://raw.githubusercontent.com/verl-project/rl-insight/main/assets/monitor/rl-insight-logo.png" width="180" alt="RL-Insight logo">
</p>

<h1 align="center">RL-Insight</h1>

<p align="center">
  Online observability for reinforcement learning training. RL-Insight connects training-side metrics, RL state traces, and service dashboards across distributed rollout and optimization workloads.
</p>

<div align="center">

[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-blue)](https://deepwiki.com/verl-project/rl-insight)
[![GitHub Repo stars](https://img.shields.io/github/stars/verl-project/rl-insight)](https://github.com/verl-project/rl-insight/stargazers)
[![Twitter](https://img.shields.io/twitter/follow/verl_project)](https://twitter.com/verl_project)
[![Documentation](https://img.shields.io/badge/documentation-blue)](https://rl-insight.readthedocs.io/en/latest/)

</div>

## Why RL-Insight

RL-Insight focuses on the online observability path that RL training needs most:

- **One-command server startup**: install dependencies and start the RL-Insight server with Prometheus, Tempo, and Grafana with `rl-insight server install` and `rl-insight server start`.
- **Trainer and rollout metric aggregation**: collect key actor, rollout, and transfer queue metrics in one monitoring view while keeping training-side instrumentation lightweight.
- **Hardware monitoring**: collect CPU, memory, network, disk, NVIDIA GPU, and Ascend NPU metrics with the monitor started by `rl_insight.init()`; no exporter deployment is required. Legacy exporter guides remain available for existing Prometheus deployments.
- **Grafana dashboards for RL workloads**: provide ready-to-use dashboard structure for training metrics, rollout behavior, engine metrics, and RL state timelines.

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/verl-project/rl-insight/main/assets/monitor/rl-insight-monitor-architecture.svg" width="960" alt="RL-Insight monitor architecture">
</p>

RL-Insight has two metric sources. Training code reports framework-internal signals through the Python API, and RL subsystems such as rollout engines and transfer queues register their own `/metrics` endpoints through the metric aggregation interface. The RL-Insight server coordinates the training side and manages Prometheus, Tempo, and Grafana so metrics, traces, and subsystem signals converge into unified RL dashboards.

## Demo

Two VeRL Trainer v1 + vLLM integration demos:

### Sync with vLLM

https://github.com/user-attachments/assets/b0f05f3e-8b21-4813-8ba6-4796aa844d62

<p align="center">
  <a href="https://github.com/user-attachments/assets/b0f05f3e-8b21-4813-8ba6-4796aa844d62">Watch the demo video</a>
</p>

### Separate Async with vLLM

https://github.com/user-attachments/assets/d0ef242d-e108-468f-afa5-ec9a5321f0e8

<p align="center">
  <a href="https://github.com/user-attachments/assets/d0ef242d-e108-468f-afa5-ec9a5321f0e8">Watch the demo video</a>
</p>

## News

- [2026/11/27] [RL-Insight 0.4.0](https://github.com/verl-project/rl-insight/releases/tag/v0.4.0) was released with multi-framework support, Push-backend integration for external services, multi-client concurrency, and built-in hardware monitoring. See the [release notes](https://github.com/verl-project/rl-insight/releases/tag/v0.4.0) for details.
- [2026/10/27] RL-Insight is integrated into [slime-ascend](https://gitcode.com/Ascend/slime-ascend). See the [integration guide](https://gitcode.com/Ascend/slime-ascend/blob/main/docs/en/advanced/rl_insight.md).
- [2026/10/20] Tuning guides are available for [verl asynchronous training](https://rl-insight.readthedocs.io/en/latest/tuning_cases/async_rl_training_tuning_guide.html) and [verl-omni multimodal training](https://rl-insight.readthedocs.io/en/latest/tuning_cases/multimodal_model_tuning_using_rl_insight.html).
- [2026/09/15] RL-Insight is integrated into verl-omni. See the [integration guide](https://github.com/verl-project/verl-omni/blob/main/docs/start/rl_insight.md).
- [2026/07/15] [RL-Insight 0.2.0](https://github.com/verl-project/rl-insight/releases/tag/v0.2.0) was released. See the [verl integration guide](https://github.com/verl-project/verl/blob/main/docs/advance/rl_insight.md) to enable training, rollout, TransferQueue, trace, and hardware monitoring.
- [2026/06/16] RL-Insight officially supports Online Monitor, including one-command server startup, trainer and rollout metric aggregation, and Grafana dashboards for RL workloads.

## Get Started

Start with the guide that matches your current setup:

| Document | What it covers | When to use it |
|---|---|---|
| [Server Installation](https://rl-insight.readthedocs.io/en/latest/tutorial/server_installation.html) | Prometheus, Tempo, and Grafana service setup, including supported Linux and Windows platforms, direct installation, offline installation, and existing service binaries. | Use this first if the monitor services are not installed or you need to verify the server environment. |
| [Quick Start](https://rl-insight.readthedocs.io/en/latest/tutorial/quick_start.html) | A full smoke-test flow: install the Python package, start the monitor stack, emit sample metric/trace data, and open Grafana. | Use this after the services are ready, or when you want to validate the monitor path end to end. |
| [Hardware Monitoring](https://rl-insight.readthedocs.io/en/latest/advanced_features/hardware/index.html) | Built-in hardware collection started by `rl_insight.init()` (CPU, memory, network, disk, NVIDIA GPU, Ascend NPU), plus the legacy exporter guides. | Use this when you want hardware metrics in the RL-Insight Grafana dashboards. |

Recommended order:

1. Prepare the server services with [Server Installation](https://rl-insight.readthedocs.io/en/latest/tutorial/server_installation.html).
2. Run the end-to-end flow with [Quick Start](https://rl-insight.readthedocs.io/en/latest/tutorial/quick_start.html).

## Server Stack

RL-Insight manages three open-source services locally on Linux and Windows x64:

| Service | Purpose | Default port | Required version | Installer version |
|---|---|---:|---:|---:|
| Prometheus | Metric storage and queries | `9090` | `>= 2.30.0` | `2.54.1` |
| Tempo | Trace storage and query API | `3200` | `>= 2.0.0` | `2.6.1` |
| Grafana | Dashboards and trace exploration | `3000` | `>= 13.0.0` | `13.0.0` |

`rl-insight server install` downloads supported platform binaries into `~/.rl-insight/services`. `rl-insight server start` runs the RL-Insight server with Prometheus, Tempo, and Grafana with data persisted under `~/.rl-insight/data` by default. Pass `--log-dir /path/to/data` to use or restore another data directory.

## Training API

`rl_insight/` exports the online monitor public API, so training code can import one module:

| API | Use |
|---|---|
| `init(project=None, experiment_name=None, config=None)` | Enable monitoring once per process and attach global labels. |
| `metric_count(name, amount=1.0, documentation="", **labels)` | Increment a Prometheus counter. |
| `metric_gauge(name, value, documentation="", **labels)` | Record the latest value for a gauge. |
| `metric_histogram(name, value, documentation="", **labels)` | Add one sample to a histogram. |
| `metric_log(name, value, *, step, **labels)` | Record a scalar for a specific training step through the trace path. |
| `trace_state(state_name, state_lane_id=None, **labels)` | Record a named RL state interval. |
| `trace_op(name=None, extra_labels=None, **static_labels)` | Decorate a sync or async function and emit one duration span per call. |
| `trace_span(name, start_time_ns, end_time_ns, attributes)` | Report one completed span directly, with a caller-supplied name, epoch-ns times, and attributes. |
| `finish()` | Reset monitor state. |

Configuration can be passed to `insight.init(config=...)` or through environment variables:

```python
import rl_insight as insight

insight.init(
    project="verl",
    experiment_name="ppo-smoke-test",
    config={
        "server": {
            "namespace": "rl_insight_monitor",
            "backend": "ray",
            "url": "http://<server-ip>:18080",
        },
        "prometheus": {
            "metrics_report_port": 9092,
        },
    },
)
```

Useful environment variables:

| Variable | Purpose |
|---|---|
| `RL_INSIGHT_SERVER_URL` | RL-Insight server URL, for example `http://<server-ip>:18080`. |
| `RL_INSIGHT_SERVER_BACKEND` | Trainer-side monitor client backend (`server.backend`), for example `ray`. Also applies to worker processes that call `rl_insight.init()` without a config. |

## Roadmap

- [RL-Insight 27Q1 Roadmap](https://github.com/verl-project/rl-insight/issues/251)
- [All open roadmap issues](https://github.com/verl-project/rl-insight/issues?q=is%3Aissue%20state%3Aopen%20label%3Aroadmap)

## Documentation

- [Configuration](https://rl-insight.readthedocs.io/en/latest/programming_guide/interfaces/configuration.html): server and client settings, defaults, and override precedence.
- [Python API](https://rl-insight.readthedocs.io/en/latest/programming_guide/interfaces/python_api.html): initialization, metrics, traces, and cleanup.
- [Quick Start](https://rl-insight.readthedocs.io/en/latest/tutorial/quick_start.html): install RL-Insight, start the services, instrument code, and open Grafana.
- [Server Installation](https://rl-insight.readthedocs.io/en/latest/tutorial/server_installation.html): Linux and Windows service requirements, supported OS/CPU combinations, and version policy.
- [Hardware Monitoring](https://rl-insight.readthedocs.io/en/latest/advanced_features/hardware/index.html): built-in hardware collection, metric names, Grafana panels, and the legacy exporter guides.
- [Default server config](https://github.com/verl-project/rl-insight/blob/main/rl_insight/config/config.yaml): bundled ports, retention settings, and service config paths.

## Community

Join our Lark group to connect with the team and other developers:

<p align="center">
  <img src="https://raw.githubusercontent.com/verl-project/rl-insight/main/assets/community/lark-qr.png" width="240" alt="Join RL-Insight on Lark">
</p>

## Contribution Guide

See [CONTRIBUTING.md](https://github.com/verl-project/rl-insight/blob/main/CONTRIBUTING.md).
