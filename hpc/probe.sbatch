#!/bin/bash
# ADR-005 F10 / B3: the contamination probe on one split's measures, identity open,
# for one model on one H200. For the sealed test set it runs after the choice (C4)
# and before any test room:
#
#   cd ~/forum
#   sbatch --export=ALL,MODEL=qwen,SPLIT=test hpc/probe.sbatch
#
# The report goes to backtest/runs/<time>-contam/ (contamination.md, .json). Test
# measures carry no result, so their "actual" reads "sealed". The server checks
# are the room jobs' (GPU found, model digest, replay of the reference room).
#SBATCH --job-name=forum-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
source "${FORUM_DIR:-$HOME/forum}/hpc/env.sh"
source "$FORUM_DIR/hpc/ollama.sh"
cd "$FORUM_DIR" || exit 1
forum_python

: "${MODEL:?set MODEL=qwen or gemma}" "${SPLIT:?set SPLIT=dev or test}" "${SEEDS:=1}"
case "$MODEL" in
    qwen) export FORUM_OLLAMA_MODEL="$QWEN_MODEL"; DIGEST="$QWEN_DIGEST" ;;
    gemma) export FORUM_OLLAMA_MODEL="$GEMMA_MODEL"; DIGEST="$GEMMA_DIGEST" ;;
    *) echo "MODEL must be qwen or gemma"; exit 2 ;;
esac
export FORUM_GPU_NAME
FORUM_GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
export OLLAMA_LOG_DIR="$FORUM_DIR/backtest/runs/v04-probe-logs/${SPLIT}-${MODEL}"
mkdir -p "$OLLAMA_LOG_DIR" logs

ARGS=()
for m in $(python -c "from backtest.measure_loader import list_measures; print(' '.join(list_measures('$SPLIT')))"); do
    ARGS+=(--measures "$m")
done
echo "== probe $SPLIT/$MODEL on $(hostname), $FORUM_GPU_NAME: $(( ${#ARGS[@]} / 2 )) measures, seeds $SEEDS"
start_ollama $((11500 + ${SLURM_JOB_ID:-0} % 400)) || exit 1
check_digest "$FORUM_OLLAMA_MODEL" "$DIGEST" || { stop_ollama; exit 1; }
python hpc/replay_check.py "$FORUM_OLLAMA_MODEL" || { stop_ollama; exit 1; }

python -m forum.cli contamination-probe --provider ollama --seeds "$SEEDS" "${ARGS[@]}"
STATUS=$?
stop_ollama
echo "== probe $SPLIT/$MODEL finished with exit $STATUS"
exit $STATUS
