# Python API

Import the public API with `import rl_insight as insight`. The examples below use the default Ray backend and the Prometheus/Tempo stack started in [Quick Start](../../tutorial/quick_start.md). Backend selection and configuration precedence are covered in [Configuration](configuration.md).

## Initialize and finish

`init(project=None, experiment_name=None, config=None)` initializes monitoring once per process. `project` and `experiment_name` become labels on metrics and attributes on traces. `config` accepts a partial mapping or OmegaConf `DictConfig`.

```python
import ray
import rl_insight as insight

ray.init()
insight.init(
    project="my_project",
    experiment_name="run_001",
    config={"server": {"url": "http://<server-ip>:18080"}},
)
try:
    insight.metric_gauge("reward_mean", 0.8, worker="trainer_0")
finally:
    insight.finish()
```

Replace the address with the server API URL. Environment overrides still take precedence over this mapping. For Ray, a missing URL or uninitialized Ray leaves monitoring inactive. Calls to metric and trace helpers are no-ops while monitoring is inactive. A repeated `init()` after successful initialization warns and is ignored.

`finish()` closes monitoring for the current process. Outside Ray, local hardware sampling stops. In a Ray job, shared hardware sampling can continue. The server stays running and collected data remains available. Framework integrations normally manage initialization and cleanup.

## Record metrics

| Function | Parameters | Use |
| --- | --- | --- |
| `metric_count` | `name, amount=1.0, documentation="", **labels` | Increment a counter, such as completed requests; use nonnegative increments |
| `metric_gauge` | `name, value, documentation="", **labels` | Set the latest value, such as reward or queue depth |
| `metric_histogram` | `name, value, documentation="", **labels` | Observe one sample, such as request latency |
| `metric_log` | `name, value, *, step, **labels` | Record a scalar for a specific training step through the trace path; stored in Tempo with the Ray backend |

```python
insight.metric_count("completed_requests", amount=1, worker="rollout_0")
insight.metric_gauge("queue_depth", value=8, worker="rollout_0")
insight.metric_histogram("request_latency_seconds", value=0.25, worker="rollout_0")
insight.metric_log("reward_mean", value=0.8, step=12, worker="trainer_0")
```

Use consistent label keys for each metric and stable values such as worker roles or replica IDs. Avoid per-request IDs as Prometheus labels. `documentation` supplies metric help text; omitting it uses generated text.

With the default Ray namespace, gauges such as `queue_depth` are exposed as `rl_insight_monitor_queue_depth`. Prometheus samples gauges at scrape time, so intermediate updates can be missed. Use `metric_log` for step-tagged trace records; it is not a Prometheus gauge and requires a working trace export path. Histograms expose `_bucket`, `_sum`, and `_count` series for aggregation and percentile queries. Push sinks may translate names and types differently; see [Push Metric Distributions](../../advanced_features/push_distributions.md).

## Trace a runtime state

`trace_state(state_name, *, state_lane_id=None, **labels)` is a context manager that records an interval on a logical timeline lane:

```python
with insight.trace_state("rollout_generate", state_lane_id="replica_0", step=12):
    responses = generate_responses()  # Your training code.
```

The span is emitted when the block exits. The default lane is the current process ID. Same-name overlapping states on one lane merge into one interval; a different state entered while that lane is occupied is dropped. Use distinct lanes for independently active workers. `state_name`, `state_lane_id`, and `monitor.trace_segment` are reserved trace attributes.

Push workers can send state spans before `init()` using the YAML selected by `RL_INSIGHT_CONFIG`: select `server.backend: push` and configure a sink subscribed to `trace`. These spans carry the supplied labels and configured sink tags; call `finish()` when the worker stops.

Configure Push before the first monitoring call; its settings remain fixed until `finish()`. Calling `init()` later adds the project name and experiment name to subsequent spans. Spans already sent retain their original attributes.

When using multiple application threads, initialize Push before starting them.

Set the task names in the client YAML. Add these rules to each Push sink and use the same project and experiment names as the training logger. When a rule omits `env`, the SDK uses its `default` value directly.

```yaml
tags_from_env:
  - {tag: project, default: verl_grpo}
  - {tag: experiment_name, default: qwen3_8b_grpo}
```

Make the YAML available at the same path on every worker node. When using Ray, forward `RL_INSIGHT_CONFIG` before creating workers.

```python
import os
import ray

ray.init(runtime_env={"env_vars": {"RL_INSIGHT_CONFIG": os.environ["RL_INSIGHT_CONFIG"]}})
```

In verl, set `ray_kwargs.ray_init.runtime_env.env_vars.RL_INSIGHT_CONFIG` to the absolute path of the YAML.

Push workers that register rollout targets before logger initialization use these configured `project` and `experiment_name` tags for their first `init()`. Later initialization keeps the existing rule: it warns and is ignored.

## Trace a function call

`trace_op(name=None, *, extra_labels=None, **static_labels)` decorates synchronous or asynchronous functions and records one duration span per call:

```python
@insight.trace_op("update_policy", component="actor")
def update_policy(batch):
    return train_on_batch(batch)  # Your training code.
```

The default name is the function's qualified name. `extra_labels`, when supplied, receives the first positional argument (often `self`) and returns a mapping merged over static labels. It is not called without positional arguments. Exceptions and cancellation still emit a span; the wrapped function's result or exception is preserved. Use this helper for individual call durations rather than state-lane occupancy.

## Report a completed span

`trace_span(*, name, start_time_ns, end_time_ns, attributes)` accepts caller-provided timestamps and attributes:

```python
import time

start_ns = time.time_ns()
perform_work()  # Your training code.
insight.trace_span(
    name="custom_operation",
    start_time_ns=start_ns,
    end_time_ns=time.time_ns(),
    attributes={"worker": "trainer_0", "step": 12},
)
```

Times are Unix epoch nanoseconds, not monotonic-clock readings. The API does not validate or normalize timestamps; supply an end time at or after the start. Attribute values must be OpenTelemetry scalars (`str`, `bool`, `int`, `float`) or homogeneous sequences. Unlike `trace_state` and `trace_op`, this helper does not add a `monitor.trace_segment` marker. Initialization labels are merged into the record.

For structured agent trajectories, see [Agent Loop Protocol](../agent_loop_protocol.md).

## Read-only queries

Use `rl_insight.query.QueryClient` with Prometheus and Tempo. Python and CLI
queries have no output byte limit by default. To limit compact UTF-8 JSON,
set `max_response_bytes` on the client or a call. The smaller specified limit
wins. MCP callers must set the client ceiling to `DEFAULT_MAX_RESPONSE_BYTES`
(32 KiB). The default 10 MiB upstream response limit, timeouts, result counts,
attribute limits and seven-day metric window still apply.

```python
from rl_insight.query import QueryClient

client = QueryClient()
offset = 0
while offset is not None:
    page = client.query_traces(trace_id="0123456789abcdef", span_offset=offset,
                               max_spans=200, max_response_bytes=32768)
    for span in page["spans"]:
        print(span["span_id"], span["name"])
    offset = page["next_span_offset"]
```

Tempo search can omit a matched span's name. In that case `name` is an empty
string and `root_trace_name` identifies only the root. Fetch detail to see the
recorded child name. Match spans by `(trace_id, span_id)`. Query results use
lowercase hex for hex IDs and canonical padded Base64 IDs of the expected
width (8 bytes for spans and parents, 8 or 16 for traces). This preserves
leading zeros and changes previously returned Base64 detail IDs. Other ID
strings pass through unchanged. Supply hex when requesting trace detail.
Restart pagination from zero after upgrading because ID ordering can change.

Each detail call fetches the trace again and sorts deduplicated spans by
`(start_time_ns, span_id)`. Use a static trace for repeatable pages. The default
page size is 50 spans and the maximum is 200. A byte limit may shorten a page.
`next_span_offset` advances by `returned_spans` after trimming and is `None`
when no more spans remain. An insufficient budget for metadata or a single
remaining span raises `ValueError`. Pagination cannot bypass the upstream limit.

- Use `trace_id` alone for detail. Only detail accepts `span_offset` and
  `max_spans`. Search accepts either structured filters or raw `traceql`.
  Both search forms accept time bounds, `limit` and `spss`. Generated searches
  select `global_step` and `metric.value` for metric logs. Raw TraceQL is
  forwarded unchanged.
- Search can return incomplete results. Narrow the time range, filter and
  deduplicate overlapping results by `(trace_id, span_id)` across calls.
  Search has no stable offset or completeness guarantee.
- For metrics, supply exactly one of `metric`, `promql` or `discover_pattern`.
  Raw PromQL cannot use project or experiment filters. Only discovery accepts
  `limit`. Discovery accepts time bounds but no query mode, evaluation time,
  step or series/point limits. Use `time` for instant queries and `step` for
  range queries. A start, end or lookback implies range mode for metric data.
  Use either `start` or `lookback_seconds` when specifying a time window.
  Conflicting options raise `ValueError` before a backend request.
