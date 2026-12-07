# Running models on Explorer (Northeastern's GPU cluster)

How to serve Llama-3.1-8B and Qwen3-8B with vLLM for our experiments. Owner: Nikhilesh (N2b).
Cluster facts below come from the Research Computing docs (rc.northeastern.edu, rc-docs.northeastern.edu),
checked Oct 2026. Partition time limits, GPU types and the SSH rules were re-checked on the cluster on
Nov 15, 2026. Partition limits change, so re-check them if a job is rejected.

## 1. Get an account (once per person)

Every Explorer user must belong to a PI-owned storage space. Either:

- ask Prof. Alikhani to add you to her lab's space (`project` command), or have her approve a
  Research Computing Access Request (ServiceNow form linked from rc.northeastern.edu/getting-access); or
- if CS 6120 has classroom access (the instructor files the classroom form), use the course partitions.

Accounts can take up to 24 hours after the sponsor approves. Until then, use the API fallback in section 7.

Log in with SSH using the key Research Computing issued you (section 3), or use Open OnDemand at
ood.explorer.northeastern.edu, which works with your Northeastern login.

## 2. Partitions and GPUs

| Partition | Max time | Limits | Use it for |
| --- | --- | --- | --- |
| `gpu` | 8 h | 1 GPU per job, 4 running jobs | experiments (our default) |
| `gpu-short`, `gpu-interactive` | 2 h | 1 GPU, 2 running jobs | quick tests, a development server |
| `courses-gpu` | 24 h | 1 running job, 12 GB RAM; P100 and V100 only | only with classroom access; P100s are too small for us |
| `multigpu` | 24 h | up to 8 GPUs | needs an access request; we should not need it |

`gpu`, `gpu-short` and `gpu-interactive` share H200 (`h200`, one node of 8), A100 (`a100`), V100
(`v100-sxm2`, `v100-pcie`) and T4 (`t4`) GPUs. An 8B model in 16-bit needs about 16 GB for weights plus room
for the KV cache, so use an **H200 or A100**:

- Our sbatch scripts request `--gres=gpu:h200:1`. To take an A100 instead, pass `--gres=gpu:a100:1` to `sbatch`
  (command-line options override the script).
- T4s and P100s (16 GB) are too small.
- V100s (32 GB) fit, but the pinned vLLM (section 3) has not been tested on them. They have no bfloat16, so our
  sbatch scripts switch to float16 on them automatically.

Asking for a specific type can mean a longer wait: there is one H200 node. To see what is there now:

```bash
sinfo -p gpu --Format=nodes,features,gres,statecompact
```

## 3. One-time setup

### SSH access: only the key Research Computing issued you

Since 9 a.m. on Nov 6, 2026, the login nodes accept only the SSH key pair Research Computing generated for each
user (instructions: rc.northeastern.edu/2026/10/23/ssh-instructions-for-explorer/). Your Northeastern password
and keys you made yourself, including ones added with `ssh-copy-id`, are refused with
`Permission denied (publickey)`. Open OnDemand is not affected.

1. In Open OnDemand: **Files → Home Directory**, tick **Show Dotfiles**, open `.ssh`, select
   `<username>-<date>` and `<username>-<date>.pub`, and click **Download**.
2. On your laptop, move both files to `~/.ssh/`, then
   `chmod 600 ~/.ssh/<username>-<date>` and `chmod 644 ~/.ssh/<username>-<date>.pub`.
3. Add this to `~/.ssh/config`, then log in with `ssh explorer`:

   ```
   Host explorer
       HostName login.explorer.northeastern.edu
       User <username>
       IdentityFile ~/.ssh/<username>-<date>
       IdentitiesOnly yes
       ServerAliveInterval 60
   ```

Research Computing asks you not to delete anything in your `~/.ssh` on the cluster. If the two files are not
there, email rchelp@northeastern.edu.

### Install, on a compute node

Login nodes cap each user at 0.4 CPU: the install crawls, and the build of `antlr4-python3-runtime` gets killed.
Install inside a short CPU job instead (about 4-6 minutes on 8 cores):

```bash
srun -p short -c 8 --mem=32G -t 1:00:00 --pty bash
git clone https://github.com/Nik-lesh/pressurerag.git && cd pressurerag   # private repo: see below
curl -LsSf https://astral.sh/uv/install.sh | sh                           # uv in ~/.local/bin
uv venv -p 3.11 && source .venv/bin/activate
uv pip install -e ".[llm,gpu,tracking]"
cp .env.example .env    # fill in HF_TOKEN, HF_HOME and WANDB_API_KEY; never commit .env
mkdir -p logs
```

- **Cloning the private repo.**
  - Run `gh auth login` if `gh` is available.
  - Or create a fine-grained GitHub token with read-only access to this repository and paste it when git asks
    for a password. Never put a token in the clone URL.
  - Or copy the repo from your laptop, data included:
    `rsync -av --exclude .venv --exclude .env --exclude results ./ explorer:pressurerag/`.
- **Pinned versions.** The `gpu` extra pins `vllm==0.8.5.post1` and `transformers==4.51.3`, which pulls in
  torch 2.6.0+cu124, and also installs `setuptools`, which uv venvs lack and Triton imports at startup.
  - Why the pin: unpinned, `vllm` resolves to a CUDA 13 build that the cluster's drivers can't run.
  - Tested set (Nov 1, 2026): Python 3.11, vllm 0.8.5.post1, transformers 4.51.3, torch 2.6.0, with Qwen3-8B
    on an H200.
  - **Whenever a pin changes, recreate the venv** (`rm -rf .venv`, then the install again). A downgrade inside
    an existing venv left `flashinfer` 0.7 behind, and vLLM 0.8.5 crashed importing it.
- **Gated models.** Llama 3.1 and Gemma 3 are gated: accept each license on its Hugging Face page and put a
  read token in `.env` as `HF_TOKEN`. Meta's approval is not instant, so request it early. Before queueing a
  GPU job, check that the token can download the weights; this must print `200`:

  ```bash
  set -a; source .env; set +a
  curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer $HF_TOKEN" \
    https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/resolve/main/config.json
  ```

  `403` means the license is not approved yet, or the token is fine-grained without gated-repo access.
- **Model weights (`HF_HOME`).** Home is limited to 75 GB and the venv alone is about 8 GB, while the Llama,
  Qwen and Gemma weights are about 56 GB together.
  - Put `HF_HOME=/scratch/<username>/hf_cache` in `.env`. The sbatch scripts read `.env` after setting their
    default, so it wins.
  - Scratch is purged after 28 days, so expect to download a model again now and then.
  - A shared cache in `/projects` would avoid repeated downloads, but it needs a project group, which the
    instructor or a PI has to request.
- **Data.** Copy the data files (`data/processed/items.jsonl`, `documents.jsonl`) from the team Drive into
  `data/processed/` (or rsync them from your laptop), since they are not in git.

## 4. Run an experiment: one job does everything

`run_experiment.sbatch` starts vLLM on the GPU node, waits until it answers, runs the experiment through
Hydra, and stops the server when the run ends.

```bash
# one condition
sbatch scripts/slurm/run_experiment.sbatch meta-llama/Llama-3.1-8B-Instruct llama31_8b experiment=pilot

# a sweep: standard vs agentic RAG at three misleading shares (one run folder per cell)
sbatch scripts/slurm/run_experiment.sbatch meta-llama/Llama-3.1-8B-Instruct llama31_8b -m experiment=pilot \
    system=standard_rag,agentic_rag corpus.misleading_share=0,0.25,0.5

# Qwen3-8B, thinking off (configs/model/qwen3_8b.yaml), on an A100 with a 3-hour limit
sbatch --gres=gpu:a100:1 -t 03:00:00 scripts/slurm/run_experiment.sbatch Qwen/Qwen3-8B qwen3_8b experiment=pilot
```

Size `--time` (`-t`) to the run rather than leaving the 8-hour maximum: shorter requests can start sooner.

Add `tracking.wandb=true` to log to W&B. If compute nodes can't reach the internet, also add
`tracking.mode=offline` and later run `wandb sync results/pilot/*/wandb/offline-run-*` on the login node.

## 5. Develop against a long-running server

For prompt and parsing work (V1, V3), keep one server up and send requests from anywhere:

```bash
sbatch -p gpu-short -t 02:00:00 scripts/slurm/vllm_server.sbatch Qwen/Qwen3-8B   # up to 2 h; -p gpu for longer
tail -f logs/vllm-server-<jobid>.out     # prints the node, VLLM_BASE_URL and the SSH tunnel command
```

- The server is ready when the log shows `Application startup complete.` The first start downloads the
  weights: Qwen3-8B on an H200 took about 4 minutes in all.
- On the cluster: `export VLLM_BASE_URL=http://<node>:8000/v1 no_proxy=<node>,localhost,127.0.0.1`, check it
  with `curl $VLLM_BASE_URL/models`, then run `scripts/run_experiment.py` as usual. Explorer sets an HTTP proxy
  (`http_proxy`) for internet access but no `no_proxy`, so without that setting, requests to a cluster node go
  to the proxy and fail. `run_experiment.sbatch` sets `no_proxy` for `localhost` itself.
- From a laptop: `ssh -N -L 8000:<node>:8000 explorer` (the alias from section 3), then
  `VLLM_BASE_URL=http://localhost:8000/v1` in your local `.env`. The laptop needs the `llm` extra
  (`uv pip install -e ".[llm]"`), since `openai` is not a core dependency.

Cancel the server with `scancel <jobid>` when you stop working. Idle GPU jobs block other students, and
idle course-partition jobs are killed.

## 6. Watch jobs and fetch results

```bash
squeue -u $USER                      # queued and running jobs (add --start for an estimated start time)
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
tail -f logs/pressurerag-<jobid>.out
scancel <jobid>
rsync -av explorer:pressurerag/results/pilot/ results/pilot/   # on your laptop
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
`retrieval_swap=true` adds 3 calls per conversation (2 swap cells and the replay check from #15), so add
those after the first run works. Keep the laptop plugged in and awake.

### The full pilot grid (N5b) on one GPU

`scripts/run_grid.py` runs every cell (model x system x misleading share) in its own fixed folder, the cells
of one model in parallel against the same Ollama server, one model after the other:

```bash
ollama pull qwen3:8b       # the second model; thinking is switched off in configs/model/ollama_qwen3.yaml
printf 'FROM qwen3:8b\nPARAMETER num_ctx 8192\n' > /tmp/Modelfile && ollama create pressurerag-qwen3 -f /tmp/Modelfile
OLLAMA_NUM_PARALLEL=6 ollama serve                                   # as many slots as --parallel
python scripts/run_grid.py --models ollama_llama31 --root results/check --override data.limit=2   # check first
python scripts/run_grid.py --models ollama_llama31 ollama_qwen3 --root results/n5b
```

It is safe to stop and start: the same command carries on from the last finished item of every run, and
after more items are added to `data/processed` it only runs the new ones. On Colab, add
`--mirror /content/drive/MyDrive/pressurerag-pilot/n5b`; the Drive copy is brought back at the start, so a new
session carries on where the last one stopped. About 5 hours per model on a T4 for 100 items.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Permission denied (publickey)` when you ssh | Since Nov 6 only the key Research Computing issued you works; set it up as in section 3 |
| `get_requires_for_build_wheel failed (signal: 9 (SIGKILL))` during the install | You are on a login node; install inside `srun -p short -c 8 --mem=32G -t 1:00:00 --pty bash` |
| `The NVIDIA driver on your system is too old` | An unpinned vLLM (CUDA 13 build) was installed; recreate the venv with the pinned `gpu` extra |
| `ModuleNotFoundError: No module named 'setuptools'` when vLLM starts | Reinstall with the `gpu` extra, which includes `setuptools` |
| vLLM crashes importing `flashinfer` after a version change | Recreate the venv; packages left over from another vLLM version break it |
| `Bfloat16 is only supported on GPUs with compute capability of at least 8.0` | Use our sbatch scripts (they pick float16 on V100s) or pass `--dtype half` |
| CUDA out of memory when vLLM starts | `MAX_LEN=4096 sbatch ...`, or request a bigger GPU |
| vLLM fails on a V100 with an unsupported-GPU or kernel error | Request an H200 or A100 (`--gres=gpu:h200:1`, the default, or `--gres=gpu:a100:1`) |
| `401`, `403` or `gated repo` while downloading Llama or Gemma | Accept the license on Hugging Face, set `HF_TOKEN` in `.env`, and run the pre-flight check in section 3 |
| Job stays `PENDING` | `squeue --start -j <jobid>`; ask for a shorter `-t`, take an A100 with `--gres=gpu:a100:1`, or use `gpu-short` for tests |
| `Connection refused` on port 11434 | Start Ollama (open the app, or `ollama serve`) |
| `model "pressurerag-llama3.1" not found` | Run the two `ollama create` lines in section 8 |
| `vLLM did not start in 30 min`, and `logs/vllm-<jobid>.log` ends before `Application startup complete.` | First download is slow; check the log, then resubmit |
| `vLLM did not start in 30 min`, but `logs/vllm-<jobid>.log` shows `Application startup complete.` | The readiness check went to Explorer's HTTP proxy: use the current `run_experiment.sbatch`, which sets `no_proxy` for `localhost` |
| Requests to `http://<node>:8000` from the cluster time out or return a proxy error | Add the node to `no_proxy` (section 5) |
| `run_experiment.py: error: unrecognized arguments` in a sweep | `-m` must come before the overrides: use the current `run_experiment.sbatch`, which passes your arguments first, or write `hydra.mode=MULTIRUN` instead of `-m` |
