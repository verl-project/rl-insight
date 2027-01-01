# Ascend nightly E2E for rl-insight

This directory contains the rl-insight verification code for
`.github/workflows/nightly_ascend_e2e.yml`.  Each case uses the upstream
project's own CI runner label, container image, checkout, and launch
script/test where one exists.  The uni-agent case is the one exception: its
public NPU CI only runs router inference tests, so `run_uniagent_npu.sh` is a
standalone script adapted from upstream `examples/mem_agent/train_mem_agent.sh`
using the NPU changes documented in uni-agent PR #124.  It runs on the current
`verl:latest-vllm-a3-ubuntu` image on the A3 8-NPU pool rather than the older
`uniagent:v0.1.0-verlv0.9.1-a2-vllm` image, whose bundled vLLM is too old for
uni-agent main's pinned verl release/v0.10.0; the A3 pool is available while
no A2 runner is configured.

## Cases

| Case | Upstream runner / image | Upstream workload | Dashboard |
|---|---|---|---|
| `verl_vllm` | verl nightly: `linux-aarch64-a3-800i-16`, `verl:latest-vllm-a3-ubuntu` | `tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh` | `verl_trainer_v1_with_vllm_engine` |
| `verl_sglang` | verl nightly: `linux-aarch64-a3-800i-8`, `verl:latest-sglang-a3-ubuntu` | `tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_sglang_ascend.sh` | `verl_trainer_v1_with_sglang_engine` |
| `uni_agent` | `linux-aarch64-a3-800i-8`, `verl:latest-vllm-a3-ubuntu` (current verl A3 image; uni-agent checkout + pinned verl) | standalone `run_uniagent_npu.sh`: `examples/mem_agent/train_mem_agent.sh` + PR #124 NPU diff, launched through `verl.trainer.main_ppo` | `agent_loop_trajectory` |
| `slime` | `linux-aarch64-a3-800i-8`, `pr-slime-ascend:main-a3-20261208104456` (slime-ascend A3 build; `main-latest` is an A2 build) | `tests/tests_npu/nightly_CI/test_qwen2.5_0.5B_short_npu.py` | `slime_training_with_sglang` |
| `verl_omni` | verl-omni `npu_smoke.yml`: `linux-aarch64-a2-8`, `pr-verl-omni-a2:v010-vllm030-omni030` | `tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_npu_smoke.sh` (tiny Qwen3-Omni GSPO LoRA V1) | `verl_omni_trainer_v1_with_vllm_omni_engine` |
| `quick_start_demo` | rl-insight docs quick-start (run on the verl A3 8-NPU image) | standalone `run_quickstart_demo.py` (docs `monitor_demo.py` finite loop) | `quick_start_demo` |

Upstream image references:

- verl `.github/workflows/nightly_ascend.yml`: `swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/verl/verl:latest-vllm-a3-ubuntu` / `latest-sglang-a3-ubuntu`.
- uni-agent `.github/workflows/ci-npu.yml` uses `swr.cn-north-4.myhuaweicloud.com/mindspeed/uniagent:v0.1.0-verlv0.9.1-a2-vllm`; this workflow instead uses `swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/verl/verl:latest-vllm-a3-ubuntu` on the A3 8-NPU pool so the pinned verl v0.10.0 matches the bundled vLLM/Ray and the current runner inventory.  It also patches the image's namespace-only `nvidia_resiliency_ext` package version for Megatron imports in uni-agent workers.
- slime-ascend `.gitcode/workflows/pr-pipeline-slime-ascend.yml`: `swr.cn-north-4.myhuaweicloud.com/mindspeed/pr-slime-ascend:main-latest`.
- verl-omni `.github/workflows/npu_smoke.yml`: `swr.cn-north-4.myhuaweicloud.com/mindspeed/pr-verl-omni-a2:v010-vllm030-omni030` (the workflow also runs upstream `tests/npu_smoke/sync_npu_stack.sh` to install the pinned NPU stack, as its own CI does).

## What rl-insight adds

Only these pieces live in this repository:

1. `.github/workflows/nightly_ascend_e2e.yml` + `ascend_e2e_case.yml`:
   checkout the upstream repo, install rl-insight (and the upstream package as
   its own CI does), install/start the rl-insight server stack, run the
   upstream command with the rl-insight switches appended, then verify.
2. `run_uniagent_npu.sh`: standalone uni-agent NPU mem_agent training script
   (only used because uni-agent has no NPU training CI job).
3. `run_quickstart_demo.py`: standalone finite loop of the docs quick-start
   demo (only used because quick_start_demo has no upstream training script).
4. `verify_e2e.py`: unified dashboard/data verification (see below).

The rl-insight switches appended to upstream commands:

- **verl**: the upstream quick-start scripts already forward `"$@"` to Hydra.
  The workflow appends `trainer.logger='["console","rl_insight"]'`,
  `actor_rollout_ref.rollout.disable_log_stats=False`,
  `+trainer.rl_insight.server.url=http://127.0.0.1:18080`,
  `trainer.project_name=...`, `trainer.experiment_name=...`, and
  steps/devices/save settings.
- **uni-agent**: `run_uniagent_npu.sh` is adapted from upstream
  `examples/mem_agent/train_mem_agent.sh` with the NPU changes documented in
  uni-agent PR #124 (`docs/source/concepts/rl-insight-integration.md`): local
  Ray on physical NPUs with the custom `NPU` resource, NPU preflight, runtime
  env propagation.  It appends `trainer.logger="['console','rl_insight']"`,
  `+trainer.rl_insight.server.url=...`,
  `actor_rollout_ref.rollout.disable_log_stats=False`, and sets
  `VERL_RL_INSIGHT_ENABLE=1` / `RL_INSIGHT_SERVER_URL` inside the Ray job
  runtime env.  It uses the Qwen3-0.6B cache and builds a tiny
  mem_agent-compatible parquet from the cached GSM8K split (8 rows by default)
  so no HotpotQA download or external sandbox is needed.
- **slime-ascend**: the workflow runs the upstream
  `test_qwen2.5_0.5B_short_npu.py` unchanged through `runpy`, wrapping
  `command_utils.execute_train` only to append
  `--num-rollout 2 --use-rl-insight --rl-insight-project slime --rl-insight-experiment-name ...`
  to `train_args` and pass `RL_INSIGHT_SERVER_URL` through Ray runtime env.
  Two rollouts ensure Prometheus scrapes the SGLang latency histograms at
  least twice so the dashboard `rate`/`increase` panels have samples.
  The registry image's preinstalled slime predates the optional rl-insight
  adapter patch, so the workflow clones slime-ascend main and applies
  `patches/features/rl-insight-adapter.patch` to
  `/workspace/slime-ascend/slime` before running; it also initializes the four
  proxy env vars that the upstream test unconditionally pops.  The workflow
  uses the slime-ascend CI cache under `/home/slime-ascend_CI/slime-ascend/`
  when present, and otherwise prepares Qwen2.5-0.5B-Instruct from ModelScope,
  converts it to Megatron torch_dist, and builds a small dapo-math-17k JSONL
  (from the GSM8K cache when available, otherwise synthetic arithmetic prompts).
  The `main-latest` image is an A2 (910B) build and fails on A3 with missing
  `aclnnArange` operator JSONs; use the published A3 image tag
  `pr-slime-ascend:main-a3-20261208104456` on the A3 8-NPU pool.
- **verl-omni**: the workflow mirrors the upstream `npu_smoke.yml` setup
  (pinned verl, `sync_npu_stack.sh`, writable HOME cache) and runs the upstream
  `run_gspo_qwen3_omni_thinker_lora_v1_npu_smoke.sh` with appended Hydra
  overrides: `trainer.logger='["console","rl_insight"]'`,
  `actor_rollout_ref.rollout.disable_log_stats=False`,
  `++transfer_queue.metrics.enabled=True`,
  `+trainer.rl_insight.server.url=...`, project/experiment/steps, and
  `RL_INSIGHT_SERVER_URL` exported for the upstream entrypoint.
- **quick_start_demo**: `run_quickstart_demo.py` runs the docs
  `monitor_demo.py` loop for a finite number of steps with
  `--server-url`/`--project`/`--experiment` CLI options and emits the four
  metrics and one `trace_state` span expected by the demo dashboard.

## Verification

`verify_e2e.py` is dashboard-driven and unified across all cases:

Each nightly job is named `check_<dashboard title>`.  The normal PR CI job
`monitor_unit_test.yml` runs `tests/monitor/ut/test_nightly_dashboard_coverage.py`,
which fails if any dashboard under `rl_insight/config/services/grafana/dashboards`
lacks its matching `check_<dashboard>` job in `nightly_ascend_e2e.yml` or if that
job is wired to a different dashboard in `CASE_CONFIG`.  The same PR CI test
validates every `skip_panels` entry: it must name a real panel in that dashboard
and include a non-empty reason.

- `online` checks server health, Prometheus targets, Grafana provisioning and
  datasources, then loads the bundled dashboard JSON and executes **all panels
  by default** through Grafana's `/api/ds/query` (Prometheus and Tempo
  datasources), after substituting dashboard variables.  Each query also
  carries `maxDataPoints`/`intervalMs` like the Grafana frontend; without
  `maxDataPoints`, Grafana's Prometheus backend can choose an unusably large
  step for long ranges and drop sparse series.  `CASE_CONFIG` declares
  the dashboard title, engine target regex, and an explicit
  `skip_panels: {panel_title: reason}` mapping for features not enabled in that
  scenario (for example TransferQueue, speculative decoding, hardware
  monitoring, diffusion rollout, evaluation, or user-selected metric panels).
  Skipped panels are printed with their reasons in the report.
- `persisted` runs while the stack is stopped: it checks the data directory
  and uses `rl_insight.utils.data_inspection` (the offline reader behind
  `rl-insight server status`) to require the run in both Prometheus and Tempo
  persisted data.
- The workflow runs `online`, stops the stack, restarts the same data directory
  once and waits for Tempo to flush a parquet block from its WAL (the offline
  reader only reads flushed blocks), stops again, runs `persisted`, copies the
  data directory, restarts from the copy, and runs `online` again.

## Runner / asset prerequisites

- verl cases: verl Ascend runner group available to `verl-project/rl-insight`
  (`linux-aarch64-a3-800i-16` and `linux-aarch64-a3-800i-8`), SWR pull access,
  and the runner's ModelScope caches for Qwen3-0.6B and GSM8K.
- uni-agent case: an A3 8-NPU runner available to the repository, SWR pull
  access for `verl:latest-vllm-a3-ubuntu`, Qwen3-0.6B in the ModelScope cache,
  and the raw GSM8K cache under
  `/root/.cache/modelscope/dataset/openai/gsm8k` (or pass
  `--train-file`/`--val-file`).  The script uses the local mem_agent sandbox,
  so no external sandbox credentials are required.  (The old A2 `uniagent`
  image is incompatible with uni-agent main's pinned verl v0.10.0; a working
  A3 image + uni-agent source was validated on the A3 8-NPU pool.)
- slime case: an A3 8-NPU runner (`linux-aarch64-a3-800i-8`) that can pull
  `swr.cn-north-4.myhuaweicloud.com/mindspeed/pr-slime-ascend:main-a3-20261208104456`
  (the A3 build; `main-latest` is A2 and fails on A3 with missing `aclnnArange`
  operator JSONs).  The workflow prepares `/home/slime-ascend_CI/slime-ascend/`
  when the runner cache is absent (downloads Qwen2.5-0.5B-Instruct from
  ModelScope, converts it to Megatron torch_dist, and builds a small
  dapo-math-17k JSONL from the GSM8K cache or synthetic prompts).
- verl-omni case: `linux-aarch64-a2-8` runner available to the repository,
  SWR pull access for the verl-omni A2 image, network access for upstream
  `sync_npu_stack.sh` (pip/git builds), and the image's CANN/NPU stack.  The
  A2 image fails on the A3 910_93 SoC with `aclnnInplaceZero_1_ZerosLikeAiCore`
  JSON missing, so verl-omni still needs an A2 runner (or an A3-compatible
  vllm-omni stack).
- quick_start_demo case: no NPU workload; uses the verl A3 image runner so
  Python/Ray/rl-insight are available.
- all cases: the job container can download Prometheus/Tempo/Grafana release
  archives (or the runner caches them under `~/.rl-insight/services`).  The
  workflow prefetches stripped arm64 archives on a GitHub-hosted runner and
  passes one artifact per case to the self-hosted job; Grafana must include
  `public/app/plugins/datasource` so `/api/ds/query` can register Prometheus
  and Tempo plugins.

## Real-runner findings (2026-12-31)

- A3 `linux-aarch64-a3-800i-{2,4,8,16}` handshake jobs all passed.
- `verl_vllm` passed end-to-end on A3 16 (2-step PR run and 12-step run,
  including persisted and restored-data verification) after pointing the
  HuggingFace cache at a writable directory and prefetching server binaries.
- `uni_agent` passed end-to-end on A3 8 with the A3 vLLM image and uni-agent's
  pinned verl; `rl_insight.api.trace_span` now lazily initializes in Ray
  task/gateway workers when `RL_INSIGHT_SERVER_URL` is set, so task/turn spans
  are not dropped.
- `verl_sglang` passed end-to-end on A3 8 with smaller PR/nightly Hydra
  overrides (`train_batch_size=8`, `max_prompt_length=512`,
  `max_response_length=256`, `rollout.n=1`); upstream defaults (batch 16,
  response 2048) took close to an hour on A3.
- `quick_start_demo` passed end-to-end on A3 8 after including promtool and
  Grafana's datasource plugin assets.
- `slime` passed end-to-end on A3 8 using the published A3 image
  `pr-slime-ascend:main-a3-20261208104456` (the `main-latest` tag is an A2
  build and fails on A3 with missing `aclnnArange` operator JSONs).  The A3
  image tag is from slime-ascend's A3 Dockerfile and has full 910_93 ops.
- The A2 `pr-verl-omni-a2` image still fails on A3 with missing
  `aclnnInplaceZero` operator JSONs (SoC mismatch); `verl_omni` needs the A2
  8-NPU runner (no A2 runner was configured on 2026-12-31, so that job queues).
- The runners mount `/root/.cache` read-only; jobs set `HF_HOME`,
  `HF_DATASETS_CACHE`, `HF_HUB_CACHE` and `XDG_CACHE_HOME` to a per-job temp
  directory.
- The runner container has an HTTP proxy; `NO_PROXY` includes localhost.
- The slime CI asset cache is not present on the runners; the workflow now
  prepares it.  HuggingFace endpoints returned 429/503 from the runners, so the
  model is downloaded directly from ModelScope instead.
- `quick_start_demo` verification failed with Grafana `404 plugin.notRegistered`
  when the stripped Grafana archive omitted `public/app/plugins/datasource`;
  including that directory fixes `/api/ds/query`.
