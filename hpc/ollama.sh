# Start and stop a private Ollama server inside the pinned container.
# One server per worker: FORUM unloads every model on its server when a room
# starts, so two workers must never share one (ADR-005 E3).
#
#   source ~/forum/hpc/env.sh; source ~/forum/hpc/ollama.sh
#   start_ollama 11500      # sets FORUM_OLLAMA_URL for this shell
#   ... run FORUM ...
#   stop_ollama

start_ollama() {
    # Starts the server and checks that it found the GPU. Ollama gives GPU
    # discovery 30 s; on a slow node it times out and silently falls back to
    # the CPU (seen on d4053, 2026-12-02), so a CPU start is restarted, and
    # after three tries the job fails at once instead of running on the CPU.
    local port="${1:-11500}" dir="${OLLAMA_LOG_DIR:-$PWD}" log attempt
    log="$dir/ollama_${port}.log"
    export APPTAINERENV_OLLAMA_MODELS="$OLLAMA_MODELS_DIR"
    export APPTAINERENV_OLLAMA_HOST="127.0.0.1:$port"
    export APPTAINERENV_OLLAMA_NUM_PARALLEL=1
    export APPTAINERENV_OLLAMA_MAX_LOADED_MODELS=1
    export APPTAINERENV_OLLAMA_VULKAN=0     # every run computes on CUDA; skip the Vulkan probe
    export FORUM_OLLAMA_URL="http://127.0.0.1:$port"
    mkdir -p "$OLLAMA_MODELS_DIR" "$dir"
    for attempt in 1 2 3; do
        apptainer run --nv -B /scratch:/scratch -B "$HOME:$HOME" "$OLLAMA_SIF" > "$log" 2>&1 &
        OLLAMA_PID=$!
        local up=0 _
        for _ in $(seq 1 90); do
            if curl -s --noproxy '*' "$FORUM_OLLAMA_URL/api/version" >/dev/null; then up=1; break; fi
            sleep 2
        done
        if [ "$up" = 1 ] && [ "${OLLAMA_REQUIRE_GPU:-1}" = 0 ]; then   # model setup on a CPU node
            echo "ollama $(curl -s --noproxy '*' "$FORUM_OLLAMA_URL/api/version") on port $port (pid $OLLAMA_PID), GPU not required"
            return 0
        fi
        if [ "$up" = 1 ]; then
            for _ in $(seq 1 90); do       # wait for discovery to finish
                grep -q 'msg="inference compute"' "$log" && break
                sleep 2
            done
            if grep -qE 'msg="inference compute".*library=CUDA' "$log"; then
                echo "ollama $(curl -s --noproxy '*' "$FORUM_OLLAMA_URL/api/version") on port $port (pid $OLLAMA_PID), GPU found on try $attempt"
                return 0
            fi
            echo "try $attempt: ollama found no GPU (CPU fallback); restarting" >&2
        else
            echo "try $attempt: ollama did not start on port $port" >&2
        fi
        stop_ollama
        cp "$log" "$dir/ollama_${port}.try${attempt}.log" 2>/dev/null
        sleep 5
    done
    echo "ollama found no GPU after 3 tries; see $dir/ollama_${port}.try*.log" >&2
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
