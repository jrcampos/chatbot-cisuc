#!/usr/bin/env bash
# Supervisor for the CISUC-server benchmark phases (Ollama HTTP API only; nothing runs on the server).
#
# Idempotent and resumable: every call is cached per item (results/raw/single_call/, git-ignored),
# so re-running skips finished work. Robust to VPN drops: the Python phases wait for /api/version
# (polled every 30 s, up to hours) and retry the item with backoff instead of aborting.
# Priority order: fresh slice first (decisive clean before/after), then holdout, vague, dev, qa508,
# then warm latency (sequential and 2 concurrent). Shared-server etiquette: <= 2 concurrent
# requests, no keep_alive, nothing unloaded, only already-loaded models (or --allow'ed ones).
# OLLAMA_URL (with basic-auth credentials) is read from the secrets file into the environment
# only; it is never printed, logged or written (the Python writers refuse files containing it).
#
# Usage (repo root):
#   QU_SECRETS_FILE=secrets/chatbot-common.env QU_STATUS_FILE=/path/status.jsonl \
#     nohup systemd-inhibit --what=sleep:idle --why="CISUC benchmark" \
#     query_understanding/scripts/run_server_phases.sh llama3.1:8b > /path/run.log 2>&1 &
set -uo pipefail
MODEL="${1:-llama3.1:8b}"
PY="${QU_PYTHON:-python3}"
SECRETS="${QU_SECRETS_FILE:-secrets/chatbot-common.env}"
cd "$(dirname "$0")/../.."
if [[ ! -f "$SECRETS" ]]; then echo "secrets file not found" >&2; exit 2; fi
set -a; . "$SECRETS" >/dev/null 2>&1; set +a
if [[ -z "${OLLAMA_URL:-}" ]]; then echo "OLLAMA_URL not set by the secrets file" >&2; exit 2; fi

phase() {   # phase <set>
  "$PY" -m query_understanding.scripts.bench_single_call --models "$MODEL" --sets "$1" --workers 2 \
      --only-loaded --allow "$MODEL" --timeout 60 --robust --name "server_${MODEL//:/-}_$1"
}
for s in fresh holdout vague dev qa508; do
  phase "$s" || echo "phase $s rc=$?"
done
"$PY" -m query_understanding.scripts.bench_single_call --models "$MODEL" --latency seq --latency-n 60 --timeout 60 \
    || echo "latency seq rc=$?"
"$PY" -m query_understanding.scripts.bench_single_call --models "$MODEL" --latency w2 --workers 2 --latency-n 60 \
    --timeout 60 || echo "latency w2 rc=$?"
echo "ALL PHASES DONE"
