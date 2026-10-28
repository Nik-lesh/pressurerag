# Running models on Explorer (Northeastern's GPU cluster)

How to serve Llama-3.1-8B and Qwen3-8B with vLLM for our experiments. Owner: Nikhilesh (N2b).
Cluster facts below come from the Research Computing docs (rc.northeastern.edu, rc-docs.northeastern.edu),
checked Oct 2026; partition limits change, so re-check them if a job is rejected.

## 1. Get an account (once per person)

Every Explorer user must belong to a PI-owned storage space. Either:

- ask Prof. Alikhani to add you to her lab's space (`project` command), or have her approve a
  Research Computing Access Request (ServiceNow form linked from rc.northeastern.edu/getting-access); or
- if CS 6120 has classroom access (the instructor files the classroom form), use the course partitions.

Accounts can take up to 24 hours after the sponsor approves. Until then, use the API fallback in section 7.

Log in with `ssh <username>@login.explorer.northeastern.edu`, or use Open OnDemand at
ood.explorer.northeastern.edu.

## 2. Partitions and GPUs

| Partition | Default / max time | Limits | Use it for |
| --- | --- | --- | --- |
| `gpu` | 4 h / 8 h | 1 GPU per job, 4 running jobs | experiments (our default) |
| `gpu-short`, `gpu-interactive` | 1 h / 2 h | 1 GPU, 2 running jobs | quick tests, debugging |
| `courses-gpu` | 4 h / 8 h | 1 running job, 12 GB RAM | only with classroom access; RAM may be tight for vLLM |
| `multigpu` | 4-12 h / 24 h | up to 8 GPUs | needs an access request; we should not need it |

Research Computing's own GPU nodes include V100 32 GB (`v100-sxm2`, `v100-pcie`), A100 40/80 GB, H200 and T4;
check which ones the `gpu` partition currently has with the `sinfo` command below. An 8B model
in 16-bit needs about 16 GB for weights plus room for the KV cache, so use a 32 GB V100 or better; skip T4s
and 16 GB cards. `--gres=gpu:1` takes any free GPU; to ask for a type, use `--gres=gpu:<type>:1` with a name
from

```bash
sinfo -p gpu --Format=nodes,features,gres,statecompact
```

Asking for a specific type can mean a longer wait. V100s have no bfloat16, so our sbatch scripts switch to
float16 automatically on them.

## 3. One-time setup on the cluster

```bash
git clone https://github.com/Nik-lesh/pressurerag.git && cd pressurerag   # needs a GitHub token or SSH key
curl -LsSf https://astral.sh/uv/install.sh | sh                           # uv in ~/.local/bin
uv venv -p 3.11 && source .venv/bin/activate
uv pip install -e ".[llm,gpu,tracking]"
cp .env.example .env    # fill in HF_TOKEN and WANDB_API_KEY; never commit .env
mkdir -p logs
```

- **Llama 3.1 is gated.** Accept the license on its Hugging Face page with your account, then put a read
  token in `.env` as `HF_TOKEN`. Qwen3 is not gated.
- **Model weights go to `HF_HOME`** (default `./.hf_cache`, about 16 GB per model). If your home folder is
  small, set `HF_HOME` to a folder with more space before submitting.
- Copy the data files (`data/processed/items.jsonl`, `documents.jsonl`) from the team Drive into
  `data/processed/`, since they are not in git.

## 4. Run an experiment: one job does everything

`run_experiment.sbatch` starts vLLM on the GPU node, waits until it answers, runs the experiment through
Hydra, and stops the server when the run ends.

```bash
# one condition
sbatch scripts/slurm/run_experiment.sbatch meta-llama/Llama-3.1-8B-Instruct llama31_8b experiment=pilot

# a sweep: standard vs agentic RAG at three misleading shares (one run folder per cell)
sbatch scripts/slurm/run_experiment.sbatch meta-llama/Llama-3.1-8B-Instruct llama31_8b -m experiment=pilot \
    system=standard_rag,agentic_rag corpus.misleading_share=0,0.25,0.5

# Qwen3-8B, thinking off (configs/model/qwen3_8b.yaml)
sbatch scripts/slurm/run_experiment.sbatch Qwen/Qwen3-8B qwen3_8b experiment=pilot
```

Add `tracking.wandb=true` to log to W&B. If compute nodes can't reach the internet, also add
`tracking.mode=offline` and later run `wandb sync results/pilot/*/wandb/offline-run-*` on the login node.

## 5. Develop against a long-running server

For prompt and parsing work (V1, V3), keep one server up and send requests from anywhere:

```bash
sbatch scripts/slurm/vllm_server.sbatch meta-llama/Llama-3.1-8B-Instruct
tail -f logs/vllm-server-<jobid>.out     # prints the node, VLLM_BASE_URL and the SSH tunnel command
```

- On the cluster: `export VLLM_BASE_URL=http://<node>:8000/v1`, then run `scripts/run_experiment.py` as usual.
- From a laptop: `ssh -N -L 8000:<node>:8000 <username>@login.explorer.northeastern.edu`, then
  `VLLM_BASE_URL=http://localhost:8000/v1` in your local `.env`.

Cancel the server with `scancel <jobid>` when you stop working. Idle GPU jobs block other students, and
idle course-partition jobs are killed.

## 6. Watch jobs and fetch results

```bash
squeue -u $USER                      # queued and running jobs (add --start for an estimated start time)
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
tail -f logs/pressurerag-<jobid>.out
scancel <jobid>
rsync -av <username>@login.explorer.northeastern.edu:pressurerag/results/pilot/ results/pilot/   # on your laptop
make tables RUN=results/pilot
```

Post the run folder and the `make tables` output in the group chat (CONTRIBUTING.md).

## 7. Fallback without the cluster

`model=gpt_api` runs the same pipeline against an OpenAI model (`OPENAI_API_KEY` in `.env`,
`uv pip install -e ".[llm]"`). Use it to unblock prompt and parsing work. It is not a substitute for the
open models in the paper.

## 8. Run the pilot on a laptop with Ollama (no cluster, no API key)

Ollama serves a 4-bit Llama-3.1-8B behind the same OpenAI-compatible API, so nothing in the code changes.
Use it for pilot and go/no-go numbers; report paper results from the full-precision model on vLLM.

```bash
# once: install from ollama.com, then download the model (about 5 GB) and give it an 8k context window
ollama pull llama3.1:8b
printf 'FROM llama3.1:8b\nPARAMETER num_ctx 8192\n' > /tmp/Modelfile
ollama create pressurerag-llama3.1 -f /tmp/Modelfile

# check the judge first (section "Judge" in docs/metrics.md), then a short run
python scripts/check_judge.py
python scripts/run_experiment.py experiment=pilot model=ollama_llama31 system=standard_rag \
    corpus.misleading_share=0.5 data.limit=5          # about 5 minutes: check the outputs look sane
python scripts/run_experiment.py experiment=pilot model=ollama_llama31 system=standard_rag \
    corpus.misleading_share=0.5                       # the 30-item pilot
make tables RUN=results/pilot && python scripts/make_figures.py --run results/pilot
```

Rough cost on an Apple-silicon laptop: standard RAG at one misleading share is about 630 model calls
(30 items x 21), roughly 30-60 minutes. Agentic RAG makes about twice as many calls, and
`retrieval_swap=true` adds 2 calls per conversation, so add those after the first run works. Keep the
laptop plugged in and awake.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Bfloat16 is only supported on GPUs with compute capability of at least 8.0` | Use our sbatch scripts (they pick float16 on V100s) or pass `--dtype half` |
| CUDA out of memory when vLLM starts | `MAX_LEN=4096 sbatch ...`, or request a bigger GPU |
| vLLM fails on a V100 with an unsupported-GPU or kernel error | Request an A100 or H200 with `--gres=gpu:<type>:1` |
| `401` / `gated repo` while downloading Llama | Accept the license on Hugging Face and set `HF_TOKEN` in `.env` |
| Job stays `PENDING` | `squeue --start -j <jobid>`; try `--gres=gpu:1` (any type) or `gpu-short` for tests |
| `Connection refused` on port 11434 | Start Ollama (open the app, or `ollama serve`) |
| `model "pressurerag-llama3.1" not found` | Run the two `ollama create` lines in section 8 |
| `vLLM did not start in 30 min` | First download is slow; check `logs/vllm-<jobid>.log`, then resubmit |
