#!/bin/bash
# One block of a v0.4 sweep (candidate P or C) on one GPU. Submit an array, one
# task per line of a shard file (hpc/make_shards.py):
#
#   cd ~/forum
#   sbatch --array=0-<N-1>%4 --export=ALL,VARIANT=C,MODEL=qwen,SPLIT=dev,SHARDS=hpc/shards_dev.txt hpc/sweep.sbatch
#
# Each task runs in its own folder, backtest/runs/v04-<split>-<variant>-<model>-t<task>,
# with its own Ollama server, and starts with a determinism check. Afterwards
# merge them (python -m backtest.merge_runs) and copy the merged folder to the Mac.
#SBATCH --job-name=forum-v04
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -uo pipefail
source "${FORUM_DIR:-$HOME/forum}/hpc/env.sh"
source "$FORUM_DIR/hpc/ollama.sh"
cd "$FORUM_DIR" || exit 1
forum_python

: "${VARIANT:?set VARIANT=P or C}" "${MODEL:?set MODEL=qwen or gemma}" "${SPLIT:?set SPLIT=dev or test}"
: "${SHARDS:?set SHARDS to a shard file}" "${SEEDS:=1,2,3,4,5,6,7,8,9,10}"
: "${FORUM_PERSONA_MANIFEST:=$FORUM_DIR/backtest/test_set/persona_manifest_v04.json.gz}"
export FORUM_PERSONA_MANIFEST
case "$MODEL" in
    qwen) export FORUM_OLLAMA_MODEL="$QWEN_MODEL"; DIGEST="$QWEN_DIGEST" ;;
    gemma) export FORUM_OLLAMA_MODEL="$GEMMA_MODEL"; DIGEST="$GEMMA_DIGEST" ;;
    *) echo "MODEL must be qwen or gemma"; exit 2 ;;
esac
TASK="${SLURM_ARRAY_TASK_ID:-0}"
MEASURES=$(sed -n "$((TASK + 1))p" "$SHARDS")
[ -n "$MEASURES" ] || { echo "no line $((TASK + 1)) in $SHARDS"; exit 2; }
RUN_ID="v04-${SPLIT}-${VARIANT}-${MODEL}-t${TASK}"
mkdir -p "backtest/runs/$RUN_ID" logs
export FORUM_GPU_NAME
FORUM_GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
export OLLAMA_LOG_DIR="$FORUM_DIR/backtest/runs/$RUN_ID"

echo "== task $TASK on $(hostname), $FORUM_GPU_NAME: $VARIANT/$MODEL/$SPLIT, measures $MEASURES"
start_ollama $((11500 + TASK % 400)) || exit 1
check_digest "$FORUM_OLLAMA_MODEL" "$DIGEST" || { stop_ollama; exit 1; }
python hpc/replay_check.py "$FORUM_OLLAMA_MODEL" || { stop_ollama; exit 1; }

IFS=',' read -r -a MIDS <<< "$MEASURES"
ARGS=()
for m in "${MIDS[@]}"; do ARGS+=(--measures "$m"); done
python -m forum.cli sensitivity --provider ollama --variant "$VARIANT" "${ARGS[@]}" --seeds "$SEEDS" \
    --n 12 --blind --resume "$RUN_ID"
STATUS=$?
stop_ollama
echo "== task $TASK finished with exit $STATUS; rooms in backtest/runs/$RUN_ID"
exit $STATUS
