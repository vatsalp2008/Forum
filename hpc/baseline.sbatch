#!/bin/bash
# ADR-005 D2 baselines that call a model (backtest/baselines.py), on one H200:
# - direct: each model, as itself, reads candidate C's packet and states the
#   expected yes share (seeds 1-10); calibrated on development like every candidate;
# - partisan: the main model codes, at temperature 0, which party's voters a
#   ballot question favors.
#
#   cd ~/forum
#   sbatch --export=ALL,KIND=direct,MODEL=qwen,SPLIT=dev hpc/baseline.sbatch
#
# Output: backtest/runs/v04-baselines/<kind>-<split>-<model>.json, with the
# platform stamp. The server checks are the room jobs' (GPU found, model digest,
# replay of the reference room's opening calls), so the platform is the same (E3).
#SBATCH --job-name=forum-base
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
source "${FORUM_DIR:-$HOME/forum}/hpc/env.sh"
source "$FORUM_DIR/hpc/ollama.sh"
cd "$FORUM_DIR" || exit 1
forum_python

: "${KIND:?set KIND=direct or partisan}" "${MODEL:?set MODEL=qwen or gemma}" "${SPLIT:?set SPLIT=dev or test}"
: "${SEEDS:=1-10}"
case "$MODEL" in
    qwen) export FORUM_OLLAMA_MODEL="$QWEN_MODEL"; DIGEST="$QWEN_DIGEST" ;;
    gemma) export FORUM_OLLAMA_MODEL="$GEMMA_MODEL"; DIGEST="$GEMMA_DIGEST" ;;
    *) echo "MODEL must be qwen or gemma"; exit 2 ;;
esac
OUT_DIR="backtest/runs/v04-baselines"
OUT="$OUT_DIR/${KIND}-${SPLIT}-${MODEL}.json"
mkdir -p "$OUT_DIR" logs
if [ -e "$OUT" ] && [ "${FORCE:-0}" != 1 ]; then echo "$OUT exists; set FORCE=1 to redo it"; exit 2; fi
export FORUM_GPU_NAME
FORUM_GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
export OLLAMA_LOG_DIR="$FORUM_DIR/$OUT_DIR/ollama-${KIND}-${SPLIT}-${MODEL}"

echo "== $KIND/$SPLIT/$MODEL on $(hostname), $FORUM_GPU_NAME"
start_ollama $((11500 + ${SLURM_JOB_ID:-0} % 400)) || exit 1
check_digest "$FORUM_OLLAMA_MODEL" "$DIGEST" || { stop_ollama; exit 1; }
python hpc/replay_check.py "$FORUM_OLLAMA_MODEL" || { stop_ollama; exit 1; }

python -m backtest.baselines "$KIND" "$OUT" --split "$SPLIT" --seeds "$SEEDS" --provider ollama
STATUS=$?
stop_ollama
echo "== $KIND/$SPLIT/$MODEL finished with exit $STATUS: $OUT"
exit $STATUS
