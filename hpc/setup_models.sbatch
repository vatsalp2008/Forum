#!/bin/bash
# One-time setup on a CPU node: pull the pinned Ollama container and both
# models into /scratch, then check the model digests match the Mac's.
#
#   cd ~/forum && sbatch hpc/setup_models.sbatch
#
# /scratch is cleared every 28 days; re-run this if a job reports a missing model.
#SBATCH --job-name=forum-setup-models
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
source "${FORUM_DIR:-$HOME/forum}/hpc/env.sh"
source "$FORUM_DIR/hpc/ollama.sh"
mkdir -p "$OLLAMA_DIR" "$OLLAMA_MODELS_DIR"
cd "$OLLAMA_DIR" || exit 1
export APPTAINER_CACHEDIR="$OLLAMA_DIR/apptainer_cache"
export APPTAINER_TMPDIR="$OLLAMA_DIR/apptainer_tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

if [ ! -s "$OLLAMA_SIF" ]; then
    echo "== pulling ollama/ollama:$OLLAMA_VERSION"
    apptainer pull "$OLLAMA_SIF" "docker://ollama/ollama:$OLLAMA_VERSION" || exit 1
fi
export OLLAMA_LOG_DIR="$OLLAMA_DIR"
OLLAMA_REQUIRE_GPU=0 start_ollama 11499 || exit 1
for model in "$QWEN_MODEL" "$GEMMA_MODEL"; do
    echo "== pulling $model"
    ollama_cli pull "$model" || { stop_ollama; exit 1; }
done
check_digest "$QWEN_MODEL" "$QWEN_DIGEST"; q=$?
check_digest "$GEMMA_MODEL" "$GEMMA_DIGEST"; g=$?
ollama_cli list
stop_ollama
du -sh "$OLLAMA_DIR" 2>/dev/null
[ $q -eq 0 ] && [ $g -eq 0 ] && echo "== setup complete" || { echo "== digest mismatch"; exit 1; }
