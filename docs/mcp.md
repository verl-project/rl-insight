# RL-Insight MCP Server (Streamable HTTP)

Optional read-only `streamable-http` MCP server exposing `list_experiments`, `query_metrics`, and `query_traces` (hard 32 KiB UTF-8 JSON cap).

## Install

```bash
pip install "rl-insight[mcp]"
```

## Start & Security Constraints

- **Loopback default** (`127.0.0.1:18081/mcp`):
  ```bash
  rl-insight mcp --host 127.0.0.1 --port 18081 --auth-token "your-secret-token"
  ```
- **Non-loopback / LAN bind**: unconditionally requires `--auth-token` (Bearer auth, `401` on missing/invalid) and `--allowed-hosts` for non-loopback `Host` headers:
  ```bash
  rl-insight mcp --host 0.0.0.0 --port 18081 \
    --auth-token "your-secret-token" \
    --allowed-hosts "rl-insight.internal,10.0.0.5"
  ```

## Client Configuration

### Claude Code (`.mcp.json` or `~/.claude.json`)

```json
{
  "mcpServers": {
    "rl-insight": {
      "type": "http",
      "url": "http://127.0.0.1:18081/mcp",
      "headers": { "Authorization": "Bearer your-secret-token" }
    }
  }
}
```

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "rl-insight": {
      "url": "http://127.0.0.1:18081/mcp",
      "headers": { "Authorization": "Bearer your-secret-token" }
    }
  }
}
```

### T3 Code (`t3_mcp_server_update`)

```json
{
  "name": "rl-insight",
  "server": {
    "url": "http://127.0.0.1:18081/mcp",
    "headers": { "Authorization": "Bearer your-secret-token" }
  }
}
```

## Start with a local monitoring server

Managed MCP is off by default. Install the extra above and add this section to
your existing server YAML, keeping the configured Prometheus and Tempo services
enabled.

```yaml
mcp:
  enable: true
  port: 18081
```

```bash
rl-insight server start --config server.yaml --auto-port --detach
rl-insight server status --config server.yaml
rl-insight server stop --config server.yaml
```

One local server starts one loopback-only MCP process for all training jobs
that share it. MCP uses the selected Prometheus HTTP and Tempo query ports,
including ports reassigned by `--auto-port`. The MCP port itself stays fixed.
If dependencies are missing, a backend is disabled or the MCP listener fails,
startup warns and monitoring continues. Check the service log `logs/mcp.log`
under the install root. A foreground server also warns if MCP exits later.

Status reports the managed endpoint and PID alongside persisted data.
Both start and status resolve the data directory from `--log-dir`, then
`server.data_dir`, then `~/.rl-insight/data`.
Stop checks the recorded PID, process creation time and command line. It skips
processes whose identity cannot be verified. If graceful shutdown times out,
stop verifies ownership again before forcing termination. A failed termination
returns a nonzero status and retains the pending process record for retry. Standalone `rl-insight mcp`
remains independent and accepts `--prom-url` and `--tempo-url` overrides.
Use it for external backends or authenticated LAN access.

## Read-only query coverage

| Tool | Backend and results | Limits and empty results |
| --- | --- | --- |
| `list_experiments` | Prometheus series and Tempo search merged by project and experiment name. Inspect `source_status` and `warnings`. | Counts cover fetched data only. A single backend failure allows partial discovery. Both failing returns an error. |
| `query_metrics` | Prometheus series names, instant samples and range data. Prefer `metric` with labels. Raw `promql` must include its own selectors. | Discovery returns observed names, including custom metrics. An empty `metrics` or `series` array means no matches within the request if untruncated. |
| `query_traces` | Tempo search by structured filters or raw `traceql`, and span details by `trace_id`. Look for `metric_log` values in span attributes. | Search is sampled. Narrow the time window, filter and deduplicate by trace ID. Empty `traces` does not prove that no spans exist outside the window. |

Start with `list_experiments`. Use both labels from one returned pair when
discovering names, for example
`{"project":"train","experiment_name":"run-1","discover_pattern":"^custom_"}`.
Use the returned names directly. This interface has no offline catalog, disk
reader, dashboard rendering or write operations.

Read `tools/list` for parameter defaults, units, clamping and incompatible
options. Unknown argument names are rejected before querying a backend.
Check `isError` before decoding compact JSON from the text content.
Inspect `truncated`, `truncation_reasons` and any `partial` flag before drawing
conclusions. The 32 KiB ceiling applies to MCP tool JSON, excluding the
transport envelope. Python and the query CLI default to no output byte budget.
An explicit CLI budget includes the final newline. The 10 MiB upstream
response limit and per-query resource limits still apply.

For a static trace, call `query_traces` with only `trace_id` and optional
detail controls. Start at `span_offset=0`, then reuse the returned
`next_span_offset` until it is null. The cursor advances by spans actually
returned in start-time and span-ID order, including pages shortened by byte
limits. If one span cannot fit, reduce `max_attr_chars` or use the query CLI.
Offsets provide no snapshot guarantee for a changing trace.

```bash
rl-insight query traces --trace-id 0123456789abcdef --span-offset 0 --max-spans 200
```
