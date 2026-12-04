# Running FORUM on Explorer (Northeastern HPC)

A step-by-step guide for a first-time cluster user. Steps 1–6 are one-time setup, about 1–2 hours in total. After that, running FORUM is a single `sbatch` command.

## How the cluster works

- **Login node.** You arrive here when you log in. Use it only to edit files, copy files and submit jobs. Never run heavy work on it.
- **Compute nodes.** These do the work. You get one through Slurm, the job scheduler:
  - `srun … --pty bash` gives an interactive shell on a compute node.
  - `sbatch script.sbatch` queues a script that runs unattended.
- **FORUM's setup on the cluster:**
  - The code and the persona library live in your home folder, `/home/<you>/forum` (small).
  - The language models live in `/scratch/<you>/ollama` (about 40 GB). They are served by Ollama, the same program the Mac uses, run from a pinned container.
  - Each GPU job starts its own private Ollama server.

## 1. Get your SSH key (once)

Since November 6, 2026, Explorer accepts only the SSH keys Research Computing generated for you; passwords no longer work for SSH.

1. In a browser, open https://ood.explorer.northeastern.edu and sign in with your Northeastern account. That's Open OnDemand, or OOD.
   - If you were just added to the course group, use **Developer → Restart Web Server** once.
2. Go to **Files → Home Directory** and tick **Show Dotfiles**.
3. Open the `.ssh` folder. Select the two files named `<you>-<date>` and `<you>-<date>.pub`, then click **Download**.
   - Don't delete anything in `.ssh`.
   - If the files aren't there, email rchelp@northeastern.edu.
4. On the Mac, in Terminal, replace `<you>-<date>` with the real file name:
   ```bash
   mkdir -p ~/.ssh
   mv ~/Downloads/<you>-<date> ~/Downloads/<you>-<date>.pub ~/.ssh/
   chmod 600 ~/.ssh/<you>-<date>
   chmod 644 ~/.ssh/<you>-<date>.pub
   ```
5. Add these two shortcuts to `~/.ssh/config` (create the file if needed):
   ```
   Host explorer
       HostName login.explorer.northeastern.edu
       User <you>
       IdentityFile ~/.ssh/<you>-<date>

   Host explorer-xfer
       HostName xfer.discovery.neu.edu
       User <you>
       IdentityFile ~/.ssh/<you>-<date>
   ```
6. Test it with `ssh explorer`. You should land on a login node. Then run `groups`, which should list your course group.

## 2. Look around, and send me the output

On the login node:

```bash
sinfo -s
sacctmgr show assoc user=$USER format=Account%30,Partition%20,QOS%40
```

Then get a small compute node and check the rest. Type `exit` to leave it.

```bash
srun -p short --constraint=ib --pty bash
check-quota /home/$USER
check-quota /scratch/$USER
apptainer version
module avail python
nvidia-smi -L || true
exit
```

Paste all of it to me. It tells me which GPU partitions and Python versions your account has, so the job scripts match.

## 3. Copy FORUM to the cluster (from the Mac)

```bash
rsync -av --exclude .venv --exclude .claude --exclude '.env*' --exclude backtest/runs \
  --exclude personas/data/raw --exclude 'personas/data/*.v0*.duckdb' \
  --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache \
  ~/Documents/Forum/ explorer-xfer:/home/<you>/forum/
```

`.claude` and `.env` are excluded on purpose: they hold local settings and API keys that must never leave the Mac. The cluster needs no API key, because the models run on its own GPUs. Re-run this command whenever the code changes; it only copies what changed.

## 4. Python environment (on a compute node)

```bash
ssh explorer
srun -p short --constraint=ib --cpus-per-task=4 --mem=8G --time=01:00:00 --pty bash
module load python/<version>              # pick a 3.11+ version from step 2
cd ~/forum
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r hpc/requirements-lock.txt   # the Mac's exact package versions
pip install -e . --no-deps
python -m pytest -q                       # should end with "passed"
exit
```

Then set `PY_MODULE="python/<version>"` near the top of `~/forum/hpc/env.sh`, using `nano ~/forum/hpc/env.sh`. If the locked install fails on this Python version, use `pip install -e ".[dev]"` instead and tell me.

## 5. The Ollama container and the models (on a compute node; about 40 GB to download)

```bash
srun -p short --constraint=ib --cpus-per-task=4 --mem=16G --time=03:00:00 --pty bash
source ~/forum/hpc/env.sh && source ~/forum/hpc/ollama.sh
mkdir -p "$OLLAMA_DIR" && cd "$OLLAMA_DIR"
apptainer pull "$OLLAMA_SIF" docker://ollama/ollama:$OLLAMA_VERSION
start_ollama 11500
ollama_cli pull $QWEN_MODEL
ollama_cli pull $GEMMA_MODEL
check_digest $QWEN_MODEL $QWEN_DIGEST
check_digest $GEMMA_MODEL $GEMMA_DIGEST
stop_ollama
exit
```

Both digest checks must say "ok": the cluster must run byte-for-byte the same model files as the Mac. `/scratch` is cleared every 28 days. If a job ever reports a missing model, repeat this step; it takes a while but nothing else is lost.

## 6. The smoke test (one GPU, about 20–40 minutes)

```bash
ssh explorer
cd ~/forum && sbatch hpc/smoke.sbatch     # prints "Submitted batch job <id>"
squeue -u $USER                           # PD = waiting, R = running; empty = finished
cat forum-smoke-<id>.out                  # when it's finished: paste this to me
```

The job runs one room twice on an H200. It reports:
- the time per room (on the Mac, 4.7 minutes);
- whether the model stayed fully in GPU memory;
- whether the two runs match word for word.

The last one is FORUM's reproducibility guarantee, so it must hold on the cluster too.

## 7. The test phase (ADR-005 F9–F13)

Prepared on 2026-12-03. Nothing here runs before step 1, and step 1 waits for all 44 development results.

1. **The choice (C4), on the Mac.**

   ```bash
   .venv/bin/python -m backtest.report_v04 dev backtest/test_set/dev_config_v04.json backtest/test_set/choice_v04.json
   ```

   `dev_config_v04.json` names the six merged development sweeps and the direct-forecast files (`backtest/runs/v04-baselines/direct-dev-{qwen,gemma}.json`). The choice file freezes the chosen candidate's calibrations, the type base rate and the direct baseline's calibrations.

2. **The contamination probe (F10), both models, before any test room.**

   ```bash
   cd ~/forum
   for M in qwen gemma; do sbatch --export=ALL,MODEL=$M,SPLIT=test hpc/probe.sbatch; done
   ```

   The report is `backtest/runs/<time>-contam/contamination.md`. Test measures show "actual: sealed".

3. **Test rooms, blind (F11).**
   - Use one shard file per (design, model). Each file covers all 108 test measures, so two files for the same pair would run every room twice.
   - Run the chosen candidate's rooms first, then R (the before/after), then the other candidates (D2). D and the cold vote read C's rooms.

   ```bash
   # gpu partition, 7-hour blocks (4 jobs at once, 8 submitted):
   sbatch --array=0-5%4 --exclude=d4053 --export=ALL,VARIANT=C,MODEL=qwen,SPLIT=test,SHARDS=hpc/shards_test_C.txt hpc/sweep.sbatch
   sbatch --array=0-4%4 --exclude=d4053 --export=ALL,MODEL=qwen,SPLIT=test,SHARDS=hpc/shards_test_R.txt hpc/sweep_r.sbatch
   # two more H200s on gpu-short, 2-hour blocks (array indices start at 10):
   sbatch --partition=gpu-short --time=02:00:00 --array=10-36%2 --exclude=d4053 \
       --export=ALL,VARIANT=C,MODEL=gemma,SPLIT=test,SHARDS=hpc/shards_test_C_2h.txt hpc/sweep.sbatch
   ```

   - **Expected GPU time,** from the development rooms on the H200s (2.0, 1.6 and 0.6 minutes per room): per model, C about 37 hours, R about 30 and P about 12 (1,080 rooms each).
   - **When the H200 nodes are busy,** a model load can take longer than Ollama's 5-minute limit; on 2026-12-03 a Gemma load on d4055 took about 4.5 minutes. Add `APPTAINERENV_OLLAMA_LOAD_TIMEOUT=20m` to `--export`. It only changes how long the server waits, and the replay check still runs before any room. Rooms may also run slower than the times above, because each room reloads its model.
   - **Baselines on test,** at the same time:

     ```bash
     for M in qwen gemma; do sbatch --export=ALL,KIND=direct,MODEL=$M,SPLIT=test hpc/baseline.sbatch; done
     sbatch --export=ALL,KIND=partisan,MODEL=qwen,SPLIT=test hpc/baseline.sbatch    # the main model, as in ADR-004
     ```

4. **Merge and check, on the Mac, as for development.**
   - Copy the task folders without the server logs: `rsync -av --exclude='ollama_*' explorer:forum/backtest/runs/v04-test-* backtest/runs/`.
   - Merge each sweep: `.venv/bin/python -m backtest.merge_runs v04-test-C-qwen v04-test-C-qwen-t0 ...`.
   - Check each sweep: `FORUM_OLLAMA_MODEL=<model> .venv/bin/python -m forum.cli sensitivity --resume v04-test-C-qwen --blind`. This checks every room's stamp and measure hash, and makes no model call.
   - R's rooms carry no stamp, so check R's task logs for "digest ok" and "replay ok" on an H200.

5. **Test results (F12),** only after every scored test room has finished.
   - Record them in two independent, script-filtered passes (A4), as for development.
   - Tennessee Amendments 1 and 3 follow the 2026-12-03 rule in ADR-005. More no than yes votes fails outright. Otherwise the measure passes unless more than twice its yes votes were cast for governor, and a case that bound can't settle goes back to the owner. Confirm against the certified governor total in January 2027.

6. **Report (F13):**

   ```bash
   .venv/bin/python -m backtest.report_v04 test backtest/test_set/test_config_v04.json backtest/test_set/choice_v04.json <report.md>
   ```

## Everyday commands and rules

| Command | What it does |
|---|---|
| `squeue -u $USER` | your jobs |
| `scancel <id>` | stop a job |
| `sacct -j <id> --format=JobID,State,Elapsed,MaxRSS` | how a job went |
| `sinfo -p gpu` | how busy the GPU partition is |

- **Limits:** the `gpu` partition gives 1 GPU per job, up to 4 jobs at once and 8 hours each. `gpu-short` and `gpu-interactive` allow 2 hours.
- **Login nodes are for light work only.** Everything else goes through `srun` or `sbatch`.
- **Copy results back to the Mac** soon after a run: `rsync -av explorer-xfer:/home/<you>/forum/backtest/runs/ ~/Documents/Forum/backtest/runs/`.
- **Never share** your private key (the file without `.pub`) or your password. The `.out` files are safe to paste.
- **Help:** rchelp@northeastern.edu, or RC office hours (Wednesday 3–4 p.m. and Thursday 11 a.m.–12 p.m. ET).
