#!/bin/bash
# Start vLLM and run an experiment on the same GPU node, then shut the server down.
#   mkdir -p logs && sbatch scripts/slurm/run_experiment.sbatch meta-llama/Llama-3.1-8B-Instruct llama31_8b \
#       experiment=pilot system=agentic_rag
# Arguments: <hf model id> <configs/model name> [extra Hydra overrides...]
#SBATCH --job-name=pressurerag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

HF_MODEL=$1; MODEL_CFG=$2; shift 2
PORT=${PORT:-8000}

source .venv/bin/activate   # adapt to the cluster
python -m vllm.entrypoints.openai.api_server --model "$HF_MODEL" --port "$PORT" \
  --dtype bfloat16 --max-model-len 8192 > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID' EXIT

until curl -sf "http://localhost:$PORT/v1/models" > /dev/null; do sleep 10; done
export VLLM_BASE_URL="http://localhost:$PORT/v1"
python scripts/run_experiment.py model="$MODEL_CFG" "$@"
