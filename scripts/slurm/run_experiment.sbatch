#!/bin/bash
# Start vLLM and run an experiment (or a sweep) on the same GPU node, then shut the server down.
#   mkdir -p logs && sbatch scripts/slurm/run_experiment.sbatch meta-llama/Llama-3.1-8B-Instruct llama31_8b \
#       experiment=pilot system=agentic_rag
#   sbatch -t 03:00:00 scripts/slurm/run_experiment.sbatch Qwen/Qwen3-8B qwen3_8b -m experiment=pilot \
#       system=standard_rag,agentic_rag corpus.misleading_share=0,0.25,0.5
# Arguments: <hf model id> <configs/model name> [extra Hydra arguments...]. See docs/cluster.md.
# Options given to sbatch override the defaults below, e.g. --gres=gpu:a100:1 for an A100, -t to size the run.
#SBATCH --job-name=pressurerag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1           # H200 (one node of 8); --gres=gpu:a100:1 for an A100. Never t4/p100 (16 GB)
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00             # gpu partition maximum; a shorter -t sized to the run starts sooner
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

HF_MODEL=$1; MODEL_CFG=$2; shift 2
PORT=${PORT:-8000}
MAX_LEN=${MAX_LEN:-8192}
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}

source .venv/bin/activate
[[ -f .env ]] && set -a && source .env && set +a
# Explorer sets http(s)_proxy but no no_proxy, and Slurm copies it into the job: without this, requests to
# localhost (the readiness check below, the experiment's calls to vLLM) go to the proxy and fail.
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}" NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"

CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || true)
DTYPE=bfloat16; [[ -n "$CC" && ${CC%%.*} -lt 8 ]] && DTYPE=half
echo "node=$(hostname -s) model=$HF_MODEL config=$MODEL_CFG dtype=$DTYPE args=$*"

python -m vllm.entrypoints.openai.api_server --model "$HF_MODEL" --port "$PORT" \
  --dtype "$DTYPE" --max-model-len "$MAX_LEN" > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

# Wait for the server, but stop early if it crashed or takes more than 30 minutes (first download included).
for _ in $(seq 180); do
  curl -sf "http://localhost:$PORT/v1/models" > /dev/null && break
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM exited; last lines of logs/vllm-$SLURM_JOB_ID.log:"; tail -n 30 "logs/vllm-$SLURM_JOB_ID.log"; exit 1
  fi
  sleep 10
done
curl -sf "http://localhost:$PORT/v1/models" > /dev/null || { echo "vLLM did not start in 30 min"; exit 1; }

export VLLM_BASE_URL="http://localhost:$PORT/v1"
# Extra arguments first: Hydra's -m (multirun) flag must come before the overrides, and a -m after
# model=<cfg> makes its argument parser reject every override that follows.
python scripts/run_experiment.py "$@" model="$MODEL_CFG"
