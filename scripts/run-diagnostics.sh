#!/usr/bin/env bash
# Per-stage diagnostics of the pipeline on the evaluation questions: where, between the keyword extraction
# and the answer, does an entity a question needs get lost? Meant for the cross-entity questions.
#
# It starts its own stack (compose project "cisuc-diag", image tags :diag, query cache off, the diagnostics
# endpoint on), collects the per-stage record of each selected question (tests/diagnostics/collect_traces.py)
# and writes the report (tests/diagnostics/analyze_traces.py): report.md, stage_metrics.csv, scores.csv,
# failures.csv, next to traces.jsonl in DIAG_OUT_DIR.
#
# Everything is configured in config/evaluation.env (DIAG_*); a DIAG_* value given on the command line wins.
# Needs python3 with `requests`, and the English ground truth + corpus.json (not versioned: copy them
# to tests/qa_generation/output/ and tests/qa_generation/corpus/ as for the evaluation).
#
# It takes hours with answers on (DIAG_GENERATE=true); start it detached, e.g. in tmux, or
#   nohup ./scripts/run-diagnostics.sh > .local/diagnostics.log 2>&1 &
# Re-running resumes: questions already in traces.jsonl are skipped.
# Second run with the per-entity limit on, into its own folder (the baseline stays untouched):
#   DIAG_MAX_CHUNKS_PER_ENTITY=1 DIAG_OUT_DIR=.local/diagnostics-max1 ./scripts/run-diagnostics.sh
# Generator prompt test (3 variants on the 150 cross questions, one folder each):
#   for v in atual parcial separado; do DIAG_SCOPE=cross DIAG_PROMPT_VARIANT=$v DIAG_OUT_DIR=.local/diag-prompt-$v ./scripts/run-diagnostics.sh; done
# Smoke test (5 questions): DIAG_LIMIT=5 DIAG_OUT_DIR=.local/diag-smoke ./scripts/run-diagnostics.sh
# Only the report from an existing traces.jsonl: DIAG_ONLY_REPORT=true ./scripts/run-diagnostics.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT="cisuc-diag"

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# DIAG_* values the caller passed win over config/evaluation.env (as in run-evaluation.sh).
PROVIDED="$(env | grep '^DIAG_' || true)"

# Same loading order as run-application.sh / run-evaluation.sh; the evaluation file comes last so its
# RAG_API_URL etc. win over the chatbot ones. Always called in a subshell so the caller's environment stays clean.
load_env() {
  set -a
  source config/chatbot-common.env
  source config/chatbot.env
  source config/evaluation.env
  for f in secrets/chatbot-common.env secrets/chatbot.env secrets/evaluation.env; do
    if [[ -f "$f" ]]; then source "$f"; fi
  done
  while IFS='=' read -r k v; do
    if [[ -n "$k" ]]; then export "$k=$v"; fi
  done <<< "$PROVIDED"
  set +a
}

# ---- preflight -------------------------------------------------------------------------------------
for tool in docker curl python3 git; do command -v "$tool" > /dev/null || die "$tool not found"; done
for f in config/evaluation.env config/chatbot.env secrets/chatbot-common.env secrets/chatbot.env; do
  [[ -f "$f" ]] || die "$f is missing (see secrets/README.md)"
done

( load_env
  for v in DIAG_OUT_DIR DIAG_GROUND_TRUTH_FILE DIAG_CORPUS_FILE DIAG_SCOPE DIAG_CONTROL_SIZE DIAG_SEED DIAG_GENERATE DIAG_LIMIT DIAG_TIMEOUT DIAG_RETRIES DIAG_RETRY_DELAY DIAG_MAX_CHUNKS_PER_ENTITY DIAG_PROMPT_VARIANT; do
    [[ -n "${!v:-}" ]] || die "$v is missing (config/evaluation.env)"
  done
  [[ -f "$DIAG_GROUND_TRUTH_FILE" ]] || die "ground truth $DIAG_GROUND_TRUTH_FILE not found (it is not versioned: copy it there)"
  [[ -f "$DIAG_CORPUS_FILE" ]] || die "corpus $DIAG_CORPUS_FILE not found (not versioned: copy it there, or generate it with ./scripts/run-evaluation.sh extract)"
) || exit 1

eval "$(load_env; echo "OUT='$DIAG_OUT_DIR' PORT='$ORCHESTRATOR_HOST_PORT' GENERATE='$DIAG_GENERATE'")"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

analyze() { ( load_env; export DIAG_OUT_DIR="$OUT"; PYTHONUNBUFFERED=1 python3 tests/diagnostics/analyze_traces.py \
  && PYTHONUNBUFFERED=1 python3 tests/diagnostics/replay_merge.py ); }

if [[ "${DIAG_ONLY_REPORT:-false}" == "true" ]]; then
  analyze
  exit 0
fi

# The port may only be busy because of this script's own stack (a previous run that stopped early): that is fine.
if [[ -z "$(docker ps -q --filter "label=com.docker.compose.project=$PROJECT")" ]] \
   && [[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${PORT}/" || true)" != "000" ]]; then
  die "something already answers on port ${PORT} (the orchestrator host port). Stop that stack first, e.g. ./scripts/run-application.sh down"
fi

{
  echo "date: $(date '+%F %T')"
  echo "commit: $(git rev-parse HEAD), $(git status --porcelain | wc -l | tr -d ' ') uncommitted file(s)"
  ( load_env; echo "scope: $DIAG_SCOPE | control size: $DIAG_CONTROL_SIZE | seed: $DIAG_SEED | generate: $DIAG_GENERATE | limit: $DIAG_LIMIT | max chunks per entity: $DIAG_MAX_CHUNKS_PER_ENTITY | prompt: $DIAG_PROMPT_VARIANT" )
} > "$OUT/run.txt"
log "diagnostics started: $(tr '\n' ' ' < "$OUT/run.txt")"

# ---- stack -----------------------------------------------------------------------------------------
OVERRIDE="$OUT/override.yaml"
cat > "$OVERRIDE" <<'EOF'
services:
  gui:
    profiles: ["disabled"]   # not needed for the evaluation, and avoids clashing with a running GUI
  orchestrator:
    environment:
      ORCH_DIAGNOSTICS: "true"
      ORCH_MAX_CHUNKS_PER_ENTITY: "${DIAG_MAX_CHUNKS_PER_ENTITY}"
      ORCH_PROMPT_VARIANT: "${DIAG_PROMPT_VARIANT}"
  rag_cisuc:
    environment:
      RAG_QUERY_CACHE_SIZE: "0"
EOF

container_env() { # <service> <variable>
  local id
  id="$(docker ps -q --filter "label=com.docker.compose.project=$PROJECT" --filter "label=com.docker.compose.service=$1")"
  docker exec "$id" printenv "$2"
}

log "starting stack (project $PROJECT)"
( load_env
  COMPOSE_PROJECT_NAME="$PROJECT" RAG_IMAGE=cisuc-rag:diag ORCHESTRATOR_IMAGE=cisuc-orchestrator:diag GUI_IMAGE=cisuc-gui:diag \
    ./scripts/run-application.sh up-build "$OVERRIDE" > "$OUT/up.log" 2>&1 ) || die "stack failed to start, see $OUT/up.log"

for _ in $(seq 1 240); do
  [[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 -X POST "http://127.0.0.1:${PORT}/chat/diagnostico" -H 'Content-Type: application/json' -d '{}' || true)" == "422" ]] && break
  sleep 5
done

# Guard: the stack must really run with the flags it claims to (a wrong override would silently void the run).
[[ "$(container_env orchestrator ORCH_DIAGNOSTICS)" == "true" ]] || die "ORCH_DIAGNOSTICS is not true in the orchestrator container"
[[ "$(container_env rag_cisuc RAG_QUERY_CACHE_SIZE)" == "0" ]] || die "RAG_QUERY_CACHE_SIZE is not 0 in the rag container"
eval "$(load_env; echo "WANT_CAP='$DIAG_MAX_CHUNKS_PER_ENTITY'")"
[[ "$(container_env orchestrator ORCH_MAX_CHUNKS_PER_ENTITY)" == "$WANT_CAP" ]] || die "ORCH_MAX_CHUNKS_PER_ENTITY is not $WANT_CAP in the orchestrator container"
eval "$(load_env; echo "WANT_PROMPT='$DIAG_PROMPT_VARIANT'")"
[[ "$(container_env orchestrator ORCH_PROMPT_VARIANT)" == "$WANT_PROMPT" ]] || die "ORCH_PROMPT_VARIANT is not $WANT_PROMPT in the orchestrator container"
log "flags verified: diagnostics=true cache=0 max_chunks_per_entity=$WANT_CAP prompt=$WANT_PROMPT"

# Keep the chat, SLM and embedding models loaded (the lab Ollama is shared and evicts idle models).
( load_env
  for m in $(printf '%s\n' "$MODEL_CHAT" "$MODEL_SLM" | sort -u); do
    curl -s -o /dev/null --max-time 600 "$OLLAMA_URL/api/chat" -d "{\"model\":\"$m\",\"stream\":false,\"keep_alive\":\"60m\",\"options\":{\"num_predict\":1},\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}]}" || true
  done
  curl -s -o /dev/null --max-time 600 "$OLLAMA_URL/api/embed" -d "{\"model\":\"$MODEL_EMBEDDINGS\",\"input\":\"x\",\"keep_alive\":\"60m\"}" || true
)

# ---- collect, then analyse --------------------------------------------------------------------------
log "collecting (answers: $GENERATE); progress below and in $OUT/collect.log"
( load_env
  export DIAG_OUT_DIR="$OUT" DIAG_URL="http://127.0.0.1:${PORT}/chat/diagnostico" PYTHONUNBUFFERED=1
  python3 tests/diagnostics/collect_traces.py 2>&1 | tee -a "$OUT/collect.log" ) || die "collection failed, see $OUT/collect.log (re-run to resume)"

log "analysing"
analyze | tee -a "$OUT/analyze.log"

log "stopping the stack"
( load_env; COMPOSE_PROJECT_NAME="$PROJECT" ./scripts/run-application.sh down "$OVERRIDE" > "$OUT/down.log" 2>&1 ) || true
log "DIAGNOSTICS COMPLETE. Report: $OUT/report.md"
