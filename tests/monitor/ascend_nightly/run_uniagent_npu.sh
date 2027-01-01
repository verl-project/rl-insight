#!/usr/bin/env bash
# Standalone uni-agent NPU training entry for rl-insight E2E.
#
# Upstream has no NPU training CI job; this is adapted from
# examples/mem_agent/train_mem_agent.sh on uni-agent main, using the NPU changes
# documented in uni-agent PR #124 (docs/source/concepts/rl-insight-integration.md):
#   - local Ray cluster on physical NPUs with a custom "NPU" resource
#   - NPU preflight and runtime-env propagation
#   - trainer.logger includes rl_insight, rollout stats enabled
#
# The upstream model/data/script are used as-is; only the rl-insight switches
# and the small NPU smoke defaults are added here.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNI_AGENT_DIR=""
SERVER_URL="http://127.0.0.1:18080"
PROJECT_NAME=""
EXPERIMENT_NAME=""
MODEL_PATH=""
SERVED_MODEL_NAME=""
TRAIN_FILE=""
VAL_FILE=""
DATASET_DIR="/root/.cache/modelscope/dataset/openai/gsm8k"
TASK_CONFIG="examples/mem_agent/task_config.yaml"
STEPS="1"
MAX_ROWS="8"
GPU_IDS="0,1,2,3,4,5,6,7"
TRAINER_GPUS_PER_NODE="4"
ROLLOUT_GPUS_PER_NODE="4"
ROLLOUT_TP="4"
ROLLOUT_N="1"
PPO_MINI_BATCH_SIZE="4"
PARAMETER_SYNC_STEP="1"
NUM_WARMUP_BATCHES="0"
MAX_PROMPT_LENGTH="1024"
MAX_RESPONSE_LENGTH="256"
CONTEXT_CHUNK_SIZE="1024"
PPO_MAX_TOKEN_LEN_PER_GPU="4096"
GATEWAY_COUNT="1"
CONCURRENCY="2"
NUM_AGENT_WORKERS="1"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RAY_BIN="${RAY_BIN:-ray}"
RAY_PREFLIGHT_TIMEOUT="${RAY_PREFLIGHT_TIMEOUT:-30}"

usage() {
    cat <<'USAGE'
Usage: run_uniagent_npu.sh --uni-agent-dir DIR --project NAME --experiment NAME [options]

Options:
  --uni-agent-dir DIR              uni-agent checkout (with its verl submodule)
  --server-url URL                 rl-insight server URL
  --project NAME                   trainer.project_name / rl-insight project
  --experiment NAME                trainer.experiment_name / rl-insight experiment prefix
  --model-path DIR                 policy checkpoint (default: ModelScope/HF cache Qwen3-0.6B)
  --served-model-name NAME         model name passed to the uni-agent gateway
  --train-file FILE                mem_agent training parquet
  --val-file FILE                  mem_agent validation parquet
  --dataset-dir DIR                raw GSM8K parquet cache used to build smoke data
  --max-rows N                     rows per generated smoke split (default 8)
  --task-config PATH               uni-agent task config (default examples/mem_agent/task_config.yaml)
  --steps N                        trainer.total_training_steps (default 1)
  --devices LIST                   physical NPU ids (default 0,1,2,3,4,5,6,7)
  --trainer-gpus-per-node N        actor training NPUs (default 4)
  --rollout-gpus-per-node N        rollout NPUs (default 4)
  --rollout-tp N                   vLLM tensor parallel size (default 4)
  --rollout-n N                    samples per prompt (default 1)
  --ppo-mini-batch-size N          actor mini batch size (default 4)
  --parameter-sync-step N          separate_async parameter sync step (default 1)
  --max-prompt-length N            prompt length (default 1024)
  --max-response-length N          response length (default 256)
  --gateway-count N                gateway actors (default 1)
  --concurrency N                  max concurrent agent sessions (default 2)
  --num-agent-workers N            agent workers (default 1)
  --python-bin PATH                python executable (default python3)
  --ray-bin PATH                   ray executable (default ray)
  -h, --help                       show this help
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --uni-agent-dir) UNI_AGENT_DIR="$2"; shift 2 ;;
        --server-url) SERVER_URL="$2"; shift 2 ;;
        --project) PROJECT_NAME="$2"; shift 2 ;;
        --experiment) EXPERIMENT_NAME="$2"; shift 2 ;;
        --model-path) MODEL_PATH="$2"; shift 2 ;;
        --served-model-name) SERVED_MODEL_NAME="$2"; shift 2 ;;
        --train-file) TRAIN_FILE="$2"; shift 2 ;;
        --val-file) VAL_FILE="$2"; shift 2 ;;
        --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
        --max-rows) MAX_ROWS="$2"; shift 2 ;;
        --task-config) TASK_CONFIG="$2"; shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --devices) GPU_IDS="$2"; shift 2 ;;
        --trainer-gpus-per-node) TRAINER_GPUS_PER_NODE="$2"; shift 2 ;;
        --rollout-gpus-per-node) ROLLOUT_GPUS_PER_NODE="$2"; shift 2 ;;
        --rollout-tp) ROLLOUT_TP="$2"; shift 2 ;;
        --rollout-n) ROLLOUT_N="$2"; shift 2 ;;
        --ppo-mini-batch-size) PPO_MINI_BATCH_SIZE="$2"; shift 2 ;;
        --parameter-sync-step) PARAMETER_SYNC_STEP="$2"; shift 2 ;;
        --max-prompt-length) MAX_PROMPT_LENGTH="$2"; shift 2 ;;
        --max-response-length) MAX_RESPONSE_LENGTH="$2"; shift 2 ;;
        --gateway-count) GATEWAY_COUNT="$2"; shift 2 ;;
        --concurrency) CONCURRENCY="$2"; shift 2 ;;
        --num-agent-workers) NUM_AGENT_WORKERS="$2"; shift 2 ;;
        --python-bin) PYTHON_BIN="$2"; shift 2 ;;
        --ray-bin) RAY_BIN="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "${UNI_AGENT_DIR}" || -z "${PROJECT_NAME}" || -z "${EXPERIMENT_NAME}" ]]; then
    echo "--uni-agent-dir, --project and --experiment are required" >&2
    usage >&2
    exit 2
fi
UNI_AGENT_DIR="$(cd "${UNI_AGENT_DIR}" && pwd)"
REPO_ROOT="${UNI_AGENT_DIR}"
VERL_ROOT="${VERL_ROOT:-${REPO_ROOT}/verl}"
if [[ ! -d "${VERL_ROOT}" ]]; then
    echo "verl checkout not found at ${VERL_ROOT}; set VERL_ROOT or init the uni-agent submodule" >&2
    exit 1
fi
cd "${REPO_ROOT}"

# Ascend environment (same setup as the other Ascend CI jobs).
set +u
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/nnal/atb/set_env.sh
fi
set -u

export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}:${VERL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-3600}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_IF_IP="${HCCL_IF_IP:-127.0.0.1}"
export RAY_AUTH_MODE="${RAY_AUTH_MODE:-disabled}"

# Resolve the small policy checkpoint from the runner caches.
if [[ -z "${MODEL_PATH}" ]]; then
    if [[ -f /root/.cache/modelscope/hub/models/Qwen/Qwen3-0.6B/config.json ]]; then
        MODEL_PATH="/root/.cache/modelscope/hub/models/Qwen/Qwen3-0.6B"
    else
        snapshot="$(find /root/.cache/huggingface/hub -maxdepth 4 -path '*models--Qwen--Qwen3-0.6B/snapshots/*/config.json' -print -quit 2>/dev/null || true)"
        if [[ -n "${snapshot}" ]]; then
            mkdir -p /root/models
            ln -sfn "$(dirname "${snapshot}")" /root/models/Qwen3-0.6B
            MODEL_PATH="/root/models/Qwen3-0.6B"
        fi
    fi
fi
if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}/config.json" ]]; then
    echo "Qwen3-0.6B checkpoint not found; pass --model-path" >&2
    exit 1
fi
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "${MODEL_PATH}")}"

if [[ -z "${TRAIN_FILE}" ]]; then
    TRAIN_FILE="/root/data/uni_agent_gsm8k/train.parquet"
fi
if [[ -z "${VAL_FILE}" ]]; then
    VAL_FILE="/root/data/uni_agent_gsm8k/test.parquet"
fi

# Build a tiny mem_agent-compatible parquet from the cached GSM8K split when
# the caller did not provide the HotpotQA parquet files.
if [[ ! -f "${TRAIN_FILE}" || ! -f "${VAL_FILE}" ]]; then
    "${PYTHON_BIN}" - "${DATASET_DIR}" "${TRAIN_FILE}" "${VAL_FILE}" "${MAX_ROWS}" <<'PY'
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

dataset_dir = Path(sys.argv[1])
train_out = Path(sys.argv[2])
val_out = Path(sys.argv[3])
max_rows = int(sys.argv[4])


def find_split(split: str) -> list[Path]:
    files = sorted(dataset_dir.rglob(f"*{split}*.parquet"))
    if not files:
        files = sorted(dataset_dir.rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files found under {dataset_dir}")
    return files


def convert(files: list[Path], output: Path) -> None:
    tables = [pq.read_table(path, columns=["question", "answer"]) for path in files]
    rows = pa.concat_tables(tables).to_pylist()[:max_rows]
    columns = {
        "data_source": [],
        "prompt": [],
        "context": [],
        "reward_model": [],
        "extra_info": [],
    }
    for row in rows:
        question = str(row["question"])
        answer = str(row["answer"])
        columns["data_source"].append("hotpotqa")
        columns["prompt"].append([{"role": "user", "content": question}])
        columns["context"].append(answer)
        columns["reward_model"].append({"ground_truth": answer})
        columns["extra_info"].append({"question": question})
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), output)
    print(f"wrote {len(rows)} rows to {output}")


if not train_out.is_file():
    convert(find_split("train"), train_out)
if not val_out.is_file():
    convert(find_split("test") if list(dataset_dir.rglob("*test*.parquet")) else find_split("train"), val_out)
PY
fi
if [[ ! -f "${TRAIN_FILE}" || ! -f "${VAL_FILE}" ]]; then
    echo "missing uni-agent training data: ${TRAIN_FILE} / ${VAL_FILE}" >&2
    exit 1
fi
if [[ ! -f "${TASK_CONFIG}" ]]; then
    echo "missing uni-agent task config: ${TASK_CONFIG}" >&2
    exit 1
fi

TRAINER_NNODES="${TRAINER_NNODES:-1}"
ROLLOUT_NNODES="${ROLLOUT_NNODES:-1}"
IFS=',' read -r -a GPU_ID_ARRAY <<< "${GPU_IDS}"
GPU_COUNT="${#GPU_ID_ARRAY[@]}"
REQUESTED_GPUS=$((TRAINER_NNODES * TRAINER_GPUS_PER_NODE + ROLLOUT_NNODES * ROLLOUT_GPUS_PER_NODE))
if ((REQUESTED_GPUS != GPU_COUNT)); then
    echo "Trainer + rollout request ${REQUESTED_GPUS} NPUs, but --devices ${GPU_IDS} contains ${GPU_COUNT}" >&2
    exit 1
fi

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-$((PARAMETER_SYNC_STEP * PPO_MINI_BATCH_SIZE))}"
MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
CKPTS_DIR="${CKPTS_DIR:-${REPO_ROOT}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"
AGENT_LOG_DIR="${AGENT_LOG_DIR:-${REPO_ROOT}/logs/${PROJECT_NAME}/${EXPERIMENT_NAME}}"

# Start a local Ray cluster with the NPU resource used by the uni-agent NPU
# recipe (PR #124 minimal NPU changes).
if ! "${RAY_BIN}" status >/dev/null 2>&1; then
    echo "Starting a local Ray cluster on physical NPUs ${GPU_IDS}..."
    ASCEND_RT_VISIBLE_DEVICES="${GPU_IDS}" "${RAY_BIN}" start --head --resources="{\"NPU\": ${GPU_COUNT}}"
fi

GPU_IDS="${GPU_IDS}" GPU_COUNT="${GPU_COUNT}" RAY_PREFLIGHT_TIMEOUT="${RAY_PREFLIGHT_TIMEOUT}" \
    "${PYTHON_BIN}" - <<'PY'
import os

import ray

expected = set(os.environ["GPU_IDS"].split(","))
ray.init(address="auto", logging_level="ERROR")


@ray.remote(resources={"NPU": int(os.environ["GPU_COUNT"])})
def visible_npu_ids() -> str:
    return os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")


probe = visible_npu_ids.remote()
try:
    visible = ray.get(probe, timeout=float(os.environ["RAY_PREFLIGHT_TIMEOUT"]))
except ray.exceptions.GetTimeoutError:
    ray.cancel(probe, force=True)
    raise SystemExit("Timed out waiting for all requested NPUs; another Ray job may still be using them.") from None
actual = set(visible.split(","))
ray.shutdown()
if actual != expected:
    raise SystemExit(
        f"Ray cluster exposes physical NPUs {sorted(actual)}, expected {sorted(expected)}. "
        "Stop the existing Ray cluster or pass --devices matching it."
    )
print(f"Ray NPU preflight passed: {','.join(sorted(actual, key=int))}")
PY

export VERL_RL_INSIGHT_ENABLE=1
export RL_INSIGHT_SERVER_URL="${SERVER_URL}"

RUNTIME_ENV_JSON="$("${PYTHON_BIN}" - <<'PY'
import json
import os

print(
    json.dumps(
        {
            "env_vars": {
                "PYTHONPATH": os.environ["PYTHONPATH"],
                "VERL_RL_INSIGHT_ENABLE": "1",
                "RL_INSIGHT_SERVER_URL": os.environ["RL_INSIGHT_SERVER_URL"],
                "RAY_OVERRIDE_JOB_RUNTIME_ENV": "1",
                "RAY_DEDUP_LOGS": "0",
                "NCCL_DEBUG": "INFO",
                "NCCL_P2P_DISABLE": "1",
                "NCCL_IB_DISABLE": "1",
            }
        }
    )
)
PY
)"

# Blocking submit: CI should not proceed to verification until the job ends.
"${RAY_BIN}" job submit \
    --working-dir="${REPO_ROOT}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- "${PYTHON_BIN}" -m verl.trainer.main_ppo \
    --config-name=ppo_trainer \
    trainer.use_v1=True \
    trainer.v1.trainer_mode=separate_async \
    trainer.v1.separate_async.num_warmup_batches="${NUM_WARMUP_BATCHES}" \
    trainer.v1.separate_async.parameter_sync_step="${PARAMETER_SYNC_STEP}" \
    transfer_queue.enable=True \
    data.train_files="['${TRAIN_FILE}']" \
    data.val_files="['${VAL_FILE}']" \
    data.prompt_key=prompt \
    data.return_raw_chat=True \
    ++data.apply_chat_template_kwargs.enable_thinking=False \
    data.shuffle=False \
    data.filter_overlong_prompts=True \
    data.truncation=center \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.custom_cls.path=pkg://examples.mem_agent.dataset \
    data.custom_cls.name=HotpotQAMemAgentDataset \
    ++data.context_chunk_size="${CONTEXT_CHUNK_SIZE}" \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=False \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.bypass_mode=False \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=20 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.nnodes="${ROLLOUT_NNODES}" \
    actor_rollout_ref.rollout.n_gpus_per_node="${ROLLOUT_GPUS_PER_NODE}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.prompt_length="${MAX_PROMPT_LENGTH}" \
    actor_rollout_ref.rollout.response_length="${MAX_RESPONSE_LENGTH}" \
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.agent.num_workers="${NUM_AGENT_WORKERS}" \
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter \
    ++actor_rollout_ref.rollout.custom.agent_framework.allowed_request_sampling_param_keys="[temperature,top_p,top_k]" \
    ++actor_rollout_ref.rollout.custom.agent_framework.gateway_count="${GATEWAY_COUNT}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.log_dir="${AGENT_LOG_DIR}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions="${CONCURRENCY}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection=all \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path="${TASK_CONFIG}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name="${SERVED_MODEL_NAME}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode=False \
    reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner \
    reward.custom_reward_function.name=score_from_runner_result \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.logger="['console','rl_insight']" \
    "+trainer.rl_insight.server.url=${SERVER_URL}" \
    trainer.nnodes="${TRAINER_NNODES}" \
    trainer.n_gpus_per_node="${TRAINER_GPUS_PER_NODE}" \
    trainer.val_before_train=False \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=1 \
    "trainer.total_training_steps=${STEPS}" \
    trainer.resume_mode=auto \
    trainer.default_local_dir="${CKPTS_DIR}"
