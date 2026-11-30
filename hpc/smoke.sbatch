#!/bin/bash
# FORUM smoke test on one GPU: runs the same room twice and reports its time,
# whether the model sat fully in GPU memory, and whether the two runs match word
# for word (ADR-005 Phase 3). Submit from the login node:
#
#   cd ~/forum && sbatch hpc/smoke.sbatch
#
# Then send the file forum-smoke-<jobid>.out.
#SBATCH --job-name=forum-smoke
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:45:00
#SBATCH --output=%x-%j.out

set -uo pipefail
source "${FORUM_DIR:-$HOME/forum}/hpc/env.sh"
source "$FORUM_DIR/hpc/ollama.sh"
cd "$FORUM_DIR" || exit 1
forum_python

MODEL="${SMOKE_MODEL:-$QWEN_MODEL}"
DIGEST="${SMOKE_DIGEST:-$QWEN_DIGEST}"
export FORUM_OLLAMA_MODEL="$MODEL"
export OLLAMA_LOG_DIR="$FORUM_DIR/backtest/runs/smoke-${SLURM_JOB_ID}"
mkdir -p "$OLLAMA_LOG_DIR"

echo "== node $(hostname), GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "== python $(python --version 2>&1), job ${SLURM_JOB_ID}"
start_ollama 11500 || exit 1
check_digest "$MODEL" "$DIGEST" || { stop_ollama; exit 1; }

# Log what the server holds every 20 s, to catch a model split between GPU and CPU.
( while true; do curl -s --noproxy '*' "$FORUM_OLLAMA_URL/api/ps" >> "$OLLAMA_LOG_DIR/ps.jsonl"; echo >> "$OLLAMA_LOG_DIR/ps.jsonl"; sleep 20; done ) &
PS_PID=$!

for run in a b; do
    rid="smoke-${SLURM_JOB_ID}-$run"
    mkdir -p "backtest/runs/$rid"
    start=$(date +%s)
    python -m forum.cli sensitivity --provider ollama --measures ca_prop38 --seeds 1 --n 12 \
        --blind --resume "$rid" > "backtest/runs/$rid/console.log" 2>&1
    echo "== room $run: exit $?, $(( $(date +%s) - start )) s"
done
kill "$PS_PID" 2>/dev/null
stop_ollama

python - "$SLURM_JOB_ID" <<'PY'
import json, sys
from pathlib import Path
job = sys.argv[1]
rooms = [json.loads(Path(f"backtest/runs/smoke-{job}-{r}/ca_prop38-seed1.json").read_text()) for r in "ab"]
same_text = [s["text"] for s in rooms[0]["statements"]] == [s["text"] for s in rooms[1]["statements"]]
same_votes = [(v["persona_id"], v["round"], v["stance"]) for v in rooms[0]["votes"]] == \
             [(v["persona_id"], v["round"], v["stance"]) for v in rooms[1]["votes"]]
print(f"== same statements: {same_text}; same votes: {same_votes}")
split = []
for line in Path(f"backtest/runs/smoke-{job}/ps.jsonl").read_text().splitlines():
    for m in (json.loads(line).get("models", []) if line.strip() else []):
        if m.get("size_vram", 0) < m.get("size", 0):
            split.append((m["name"], m["size"], m["size_vram"]))
print("== model fully in GPU memory every time it was checked:" , not split, split[:2])
PY
