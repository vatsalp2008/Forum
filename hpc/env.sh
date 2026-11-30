# Settings shared by every FORUM job on Explorer. Source it: `source ~/forum/hpc/env.sh`.
# Edit PY_MODULE once you know which Python modules the cluster offers (`module avail python`).

export FORUM_DIR="${FORUM_DIR:-$HOME/forum}"
export OLLAMA_DIR="${OLLAMA_DIR:-/scratch/$USER/ollama}"
export OLLAMA_VERSION="${OLLAMA_VERSION:-0.40.19}"          # same as the Mac (ADR-005 B5)
export OLLAMA_SIF="${OLLAMA_SIF:-$OLLAMA_DIR/ollama_${OLLAMA_VERSION}.sif}"
export OLLAMA_MODELS_DIR="${OLLAMA_MODELS_DIR:-$OLLAMA_DIR/models}"
export PY_MODULE="${PY_MODULE:-python/3.13.5}"                # Explorer module (checked 2026-11-30)

# Model tags and the digests the Mac uses (`ollama list`); a job refuses a mismatch.
export QWEN_MODEL="qwen3.6:35b-a3b-q4_K_M"
export QWEN_DIGEST="07d35212591f"
export GEMMA_MODEL="gemma4:26b-a4b-it-qat"
export GEMMA_DIGEST="2dd70431afed"

# Compute nodes set an HTTP proxy. Calls to the local Ollama server must bypass it.
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

forum_python() {
    if [ -n "$PY_MODULE" ]; then module load "$PY_MODULE" >/dev/null 2>&1 || true; fi
    # shellcheck disable=SC1091
    source "$FORUM_DIR/.venv/bin/activate"
}
