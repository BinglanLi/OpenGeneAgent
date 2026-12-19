# Per-task Ollama setup for GPU Slurm jobs. SOURCE this file (do not execute):
#
#     source "$BASE_DIR/ollama_job_setup.sh" || exit 1
#     ollama_start || exit 1
#
# - Loads the canonical settings from ollama.env (base port + stability settings).
# - Gives this task its own PID file and server log under logs/, so tasks on
#   the same node (or sharing $HOME across nodes) don't interfere.
# - Starts the server on the first free port at or above the base port, and
#   exports OLLAMA_HOST so python (ChatOllama, cleanup_memory) uses that port.
# - Registers an EXIT trap that stops this task's server.

: "${BASE_DIR:?BASE_DIR must be set before sourcing ollama_job_setup.sh}"
OLLAMA_MANAGER="${OLLAMA_MANAGER:-$HOME/ollama/ollama-manager.sh}"

set -a
source "$BASE_DIR/ollama.env" || { echo "ERROR: $BASE_DIR/ollama.env not found"; set +a; return 1; }
set +a

OLLAMA_BIND_ADDR="${OLLAMA_HOST%:*}"
OLLAMA_BASE_PORT="${OLLAMA_HOST##*:}"

OLLAMA_RUN_DIR="$BASE_DIR/logs/ollama_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$OLLAMA_RUN_DIR"
export OLLAMA_PID_FILE="$OLLAMA_RUN_DIR/ollama.pid"
export OLLAMA_LOG_FILE="$OLLAMA_RUN_DIR/server.log"

# Print the first port >= $1 that can be bound on $OLLAMA_BIND_ADDR.
_ollama_free_port() {
    python3 - "$OLLAMA_BIND_ADDR" "$1" <<'EOF'
import socket, sys
host, start = sys.argv[1], int(sys.argv[2])
for port in range(start, start + 200):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError:
            continue
        print(port)
        sys.exit(0)
sys.exit(1)
EOF
}

ollama_start() {
    # Offset the starting port by array task ID so tasks that start at the
    # same moment on one node are unlikely to probe the same port. If two
    # still race for a port, the loser's server fails to bind and we retry.
    local next=$((OLLAMA_BASE_PORT + ${SLURM_ARRAY_TASK_ID:-0} % 100))
    local attempt port
    for attempt in 1 2 3 4 5; do
        port=$(_ollama_free_port "$next") || { echo "ERROR: no free port found from $next"; return 1; }
        export OLLAMA_HOST="$OLLAMA_BIND_ADDR:$port"
        if "$OLLAMA_MANAGER" start; then
            echo "OLLAMA_HOST: $OLLAMA_HOST"
            echo "Ollama PID file: $OLLAMA_PID_FILE"
            echo "Ollama log:      $OLLAMA_LOG_FILE"
            return 0
        fi
        echo "Retrying Ollama start on another port (attempt $attempt failed)..."
        next=$((port + 1))
    done
    echo "ERROR: could not start Ollama after 5 attempts"
    return 1
}

ollama_stop() {
    trap - EXIT   # stopped explicitly; don't stop again on exit
    "$OLLAMA_MANAGER" stop
}

# Make sure this task's server is stopped however the job script exits.
trap ollama_stop EXIT
