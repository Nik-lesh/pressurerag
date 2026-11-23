#!/bin/bash
# Start an OpenAI-compatible vLLM server on one GPU of Northeastern's Explorer cluster (see docs/cluster.md).
#   mkdir -p logs && sbatch scripts/slurm/vllm_server.sbatch meta-llama/Llama-3.1-8B-Instruct
#   sbatch -p gpu-short -t 02:00:00 scripts/slurm/vllm_server.sbatch Qwen/Qwen3-8B   # a session of up to 2 h
# The log (logs/vllm-server-<jobid>.out) prints the node and the exact VLLM_BASE_URL / SSH tunnel to use.
# Cancel the job when you are done: scancel <jobid>. Idle GPUs block the whole class.
#SBATCH --job-name=vllm-server
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1           # H200 (one node of 8); --gres=gpu:a100:1 for an A100. Never t4/p100 (16 GB)
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00             # gpu partition maximum; size -t to the session
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

MODEL=${1:-meta-llama/Llama-3.1-8B-Instruct}
PORT=${PORT:-8000}
MAX_LEN=${MAX_LEN:-8192}
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}   # model weights (~16 GB per 8B model); point at a roomy folder

source .venv/bin/activate
[[ -f .env ]] && set -a && source .env && set +a   # HF_TOKEN for gated models such as Llama 3.1

# V100s (compute capability 7.x) have no bfloat16 support; use float16 there.
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || true)
DTYPE=bfloat16; [[ -n "$CC" && ${CC%%.*} -lt 8 ]] && DTYPE=half
NODE=$(hostname -s)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "node=$NODE port=$PORT model=$MODEL dtype=$DTYPE"
echo "Ready when this log shows 'Application startup complete.'; check: curl --noproxy '*' http://$NODE:$PORT/v1/models"
# Explorer sets http(s)_proxy for internet access; requests to a cluster node must bypass it.
echo "On the cluster:  export VLLM_BASE_URL=http://$NODE:$PORT/v1 no_proxy=$NODE,localhost,127.0.0.1"
echo "From a laptop:   ssh -N -L $PORT:$NODE:$PORT explorer   (the Host alias from docs/cluster.md section 3)"
echo "                 then VLLM_BASE_URL=http://localhost:$PORT/v1"

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --host 0.0.0.0 --port "$PORT" --dtype "$DTYPE" --max-model-len "$MAX_LEN"
