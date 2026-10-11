#!/bin/bash
# Start an OpenAI-compatible vLLM server on one GPU node.
#   mkdir -p logs && sbatch scripts/slurm/vllm_server.sbatch meta-llama/Llama-3.1-8B-Instruct
# Then point experiments at it: export VLLM_BASE_URL=http://<node>:8000/v1
# Adapt partition, GPU type and environment activation to the cluster's documentation.
#SBATCH --job-name=vllm-server
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

MODEL=${1:-meta-llama/Llama-3.1-8B-Instruct}
PORT=${PORT:-8000}

source .venv/bin/activate   # or: module load ... / conda activate ...
echo "node=$(hostname) port=$PORT model=$MODEL"
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --port "$PORT" --dtype bfloat16 --max-model-len 8192
