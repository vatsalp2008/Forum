#!/bin/bash
# One block of candidate R (v0.3.1 as frozen in ADR-004) on one GPU (ADR-005 C1).
# R runs the frozen v0.3 code, from a worktree at commit 3ed133d with the v0.3
# persona library, set up once (see hpc/README.md, "Candidate R"):
#
#   sbatch --array=0-<N-1>%4 --export=ALL,MODEL=qwen,SPLIT=dev,SHARDS=hpc/shards_dev.txt hpc/sweep_r.sbatch
#
# The old code opens the persona library read-write, so each task works in a
# private copy on node-local disk; its rooms go straight to the shared run folder.
#SBATCH --job-name=forum-r
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -uo pipefail
source "${FORUM_DIR:-$HOME/forum}/hpc/env.sh"
source "$FORUM_DIR/hpc/ollama.sh"
: "${R_DIR:=$HOME/forum-r}" "${MODEL:?set MODEL=qwen or gemma}" "${SPLIT:?set SPLIT=dev or test}"
: "${SHARDS:?set SHARDS to a shard file}" "${SEEDS:=1,2,3,4,5,6,7,8,9,10}"
case "$MODEL" in
    qwen) export FORUM_OLLAMA_MODEL="$QWEN_MODEL"; DIGEST="$QWEN_DIGEST" ;;
    gemma) export FORUM_OLLAMA_MODEL="$GEMMA_MODEL"; DIGEST="$GEMMA_DIGEST" ;;
    *) echo "MODEL must be qwen or gemma"; exit 2 ;;
esac
[ "$(git -C "$R_DIR" rev-parse --short HEAD)" = "3ed133d" ] || { echo "$R_DIR is not at 3ed133d"; exit 2; }
TASK="${SLURM_ARRAY_TASK_ID:-0}"
MEASURES=$(sed -n "$((TASK + 1))p" "$FORUM_DIR/$SHARDS")
[ -n "$MEASURES" ] || { echo "no line $((TASK + 1)) in $SHARDS"; exit 2; }
RUN_ID="v04-${SPLIT}-R-${MODEL}-t${TASK}"
mkdir -p "$FORUM_DIR/backtest/runs/$RUN_ID" "$FORUM_DIR/logs"

# Private working copy: frozen v0.3 code and library, the frozen v0.4 measure files.
WORK="${TMPDIR:-/tmp}/forum-r-${SLURM_JOB_ID:-0}-$TASK"
rm -rf "$WORK" && mkdir -p "$WORK"
( cd "$R_DIR" && tar --exclude=.venv --exclude=backtest/runs --exclude=.git -cf - . ) | ( cd "$WORK" && tar -xf - )
rm -rf "$WORK/backtest/measures" && cp -r "$FORUM_DIR/backtest/measures" "$WORK/backtest/measures"
mkdir -p "$WORK/backtest" && ln -sfn "$FORUM_DIR/backtest/runs" "$WORK/backtest/runs"
export OLLAMA_LOG_DIR="$FORUM_DIR/backtest/runs/$RUN_ID"

echo "== R task $TASK on $(hostname): $MODEL/$SPLIT, measures $MEASURES"
start_ollama $((11500 + TASK % 400)) || exit 1
check_digest "$FORUM_OLLAMA_MODEL" "$DIGEST" || { stop_ollama; exit 1; }
( cd "$FORUM_DIR" && forum_python && python hpc/replay_check.py "$FORUM_OLLAMA_MODEL" ) || { stop_ollama; exit 1; }
# R's own interpreter links against the cluster's Python module, so load it in this shell too
# (the subshell above loads it only for the replay check).
if [ -n "$PY_MODULE" ]; then module load "$PY_MODULE" >/dev/null 2>&1 || true; fi

IFS=',' read -r -a MIDS <<< "$MEASURES"
ARGS=()
for m in "${MIDS[@]}"; do ARGS+=(--measures "$m"); done
cd "$WORK" || exit 1
"$R_DIR/.venv/bin/python" -m forum.cli sensitivity --provider ollama "${ARGS[@]}" --seeds "$SEEDS" \
    --n 12 --blind --resume "$RUN_ID"
STATUS=$?
stop_ollama
rm -rf "$WORK"
echo "== R task $TASK finished with exit $STATUS; rooms in backtest/runs/$RUN_ID"
exit $STATUS
