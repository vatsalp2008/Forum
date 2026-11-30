# Start and stop a private Ollama server inside the pinned container.
# One server per worker: FORUM unloads every model on its server when a room
# starts, so two workers must never share one (ADR-005 E3).
#
#   source ~/forum/hpc/env.sh; source ~/forum/hpc/ollama.sh
#   start_ollama 11500      # sets FORUM_OLLAMA_URL for this shell
#   ... run FORUM ...
#   stop_ollama

start_ollama() {
    local port="${1:-11500}"
    export APPTAINERENV_OLLAMA_MODELS="$OLLAMA_MODELS_DIR"
    export APPTAINERENV_OLLAMA_HOST="127.0.0.1:$port"
    export APPTAINERENV_OLLAMA_NUM_PARALLEL=1
    export APPTAINERENV_OLLAMA_MAX_LOADED_MODELS=1
    mkdir -p "$OLLAMA_MODELS_DIR" "${OLLAMA_LOG_DIR:-$PWD}"
    apptainer run --nv -B /scratch:/scratch -B "$HOME:$HOME" "$OLLAMA_SIF" \
        > "${OLLAMA_LOG_DIR:-$PWD}/ollama_${port}.log" 2>&1 &
    OLLAMA_PID=$!
    export FORUM_OLLAMA_URL="http://127.0.0.1:$port"
    for _ in $(seq 1 90); do
        if curl -s --noproxy '*' "$FORUM_OLLAMA_URL/api/version" >/dev/null; then
            echo "ollama $(curl -s --noproxy '*' "$FORUM_OLLAMA_URL/api/version") on port $port (pid $OLLAMA_PID)"
            return 0
        fi
        sleep 2
    done
    echo "ollama did not start on port $port; see ollama_${port}.log" >&2
    return 1
}

stop_ollama() {
    if [ -n "${OLLAMA_PID:-}" ]; then kill "$OLLAMA_PID" 2>/dev/null; wait "$OLLAMA_PID" 2>/dev/null; fi
    unset OLLAMA_PID
}

# ollama_cli <args>: the Ollama client inside the container, talking to this shell's server.
ollama_cli() {
    APPTAINERENV_OLLAMA_HOST="${FORUM_OLLAMA_URL#http://}" apptainer exec "$OLLAMA_SIF" ollama "$@"
}

# check_digest <model tag> <expected digest prefix>: refuse a model that differs from the Mac's.
check_digest() {
    local got
    got=$(curl -s --noproxy '*' "$FORUM_OLLAMA_URL/api/tags" | python3 -c "
import json, sys
tags = {m['name']: m['digest'] for m in json.load(sys.stdin).get('models', [])}
print(tags.get('$1', 'missing'))")
    if [[ "$got" == "$2"* ]]; then echo "model $1 digest ok (${got:0:12})"; return 0; fi
    echo "model $1 digest ${got:0:12} != expected $2" >&2
    return 1
}
