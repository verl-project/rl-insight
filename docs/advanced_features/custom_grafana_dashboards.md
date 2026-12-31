# Custom Grafana Dashboards

RL-Insight can copy Dashboard files from additional directories into its existing Grafana runtime directory while keeping the bundled dashboards.

## Add a dashboard directory

Pass the dashboard directory when starting the stack:

```bash
rl-insight server start --extra-dashboard-dir ./dashboards
```

The path is resolved from the current working directory and must be visible on the machine that runs the RL-Insight server. Put all custom Dashboard files under this directory; subdirectories are supported.

## Copy behavior

RL-Insight first copies its bundled dashboards to `runtime/dashboards`, then copies the extra directory into the same location while preserving relative paths.

Before copying the extra directory, RL-Insight checks whether an extra `.json` file would use the same relative path as a bundled dashboard. A conflict stops startup before any extra files are copied.

RL-Insight does not parse or validate Dashboard JSON during this copy. Grafana remains responsible for accepting the file and reporting invalid Dashboard content.

Source directories are copied when the server stack starts. Restart the stack after adding, updating, or removing source files. A filesystem copy error stops startup; RL-Insight does not restore the previous runtime directory.

The external JSON file remains the maintenance source. Grafana UI changes are not written back to it and can be replaced after a later restart.

## Shipped dashboards outside the default set

The optional dashboards in `recipe/dashboards` keep the bundled dashboards unchanged. From the repository root, start the stack with the extra directory to load them.

```bash
rl-insight server start --extra-dashboard-dir recipe/dashboards
```

Each subdirectory becomes a Grafana folder.

- **sglang → SGLang: Request Length** plots the prompt and generation token-length histograms of an SGLang rollout.
- **vllm_router → vLLM Router decisions** shows where an external [vLLM Router](https://github.com/vllm-project/router) sends new work, how many requests it tracks in flight per worker and which workers it considers healthy.

### Register a vLLM Router

Copy `recipe/config/vllm_router_targets.yaml` to `router-targets.yaml` on the server host. Set `target` to the router's metrics host and port as seen by Prometheus. Keep `router_source: vllm_router` so the dashboard can find the target. Register each router process once.

For a dedicated router, match `project` and `experiment_name` to the run. For a shared router, use a separate infrastructure project. Static scrape labels apply to all traffic through that router.

```bash
rl-insight server targets add router-targets.yaml
```

Select the project, experiment, job and router in Grafana. **Prometheus scrape status** shows whether Prometheus could read the router's metrics. A successful scrape can still report an unhealthy worker. Missing **Worker health** data leaves that worker's state unknown.

### Compare routing decisions with engine queues

When one engine has a queue, check whether it still receives most new requests.

1. Match each `worker` URL to its engine metrics target using your deployment configuration. For numeric [worker slots](https://github.com/vllm-project/router/pull/711), first use `GET /list_workers` on the router API port. Slots can be reused, so the current mapping only applies while the assignment is unchanged.
2. Read the target's `replica` and `engine` labels on `vllm:num_requests_waiting` in Prometheus. Two workers can both have `engine="0"`. Use the replica to distinguish them when available. If the labels do not identify the worker uniquely, inspect the individual scrape targets before comparing them.
3. Compare **Share of recorded decisions** with **vLLM: Scheduler State** on the engine dashboard over the same time range. Each share uses one router and one policy. Windows with no recorded selections have no share.

A selection can fail or be retried before the engine completes a request. On vLLM Router 0.1.18.1, `power_of_two` can skip recording decisions when only one worker is healthy ([upstream #656](https://github.com/vllm-project/router/pull/656)). Short requests can also fall between samples of **In-flight requests by worker**.
