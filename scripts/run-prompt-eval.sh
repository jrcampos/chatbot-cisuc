#!/usr/bin/env bash
# The three generator prompts (ORCH_PROMPT_VARIANT: atual, parcial, separado) on the standard Ragas evaluation
# (tests/rag_ravluator.py, every question of the ground truth, 508 by default), one folder per variant.
#
# Usage: ./scripts/run-prompt-eval.sh [plan|generate|judge|report|all]     (default: all)
#   plan      print what would run, what already exists and a time estimate (only creates the empty output folder)
#   generate  phase 2, per variant: its own stack with that prompt, every question through /chat/avaliacao
#   judge     phase 3, per variant: the Ragas judge on that variant's phase-2 dataset (hours; no stack needed)
#   report    compare the variants' CSVs (tests/compare_ragas.py) into OUT/compare_ragas.md
#   all       generate, then judge, then report
#
# Everything is configured in config/evaluation.env (PROMPT_EVAL_*); a PROMPT_EVAL_* value given on the command
# line wins, e.g.  PROMPT_EVAL_RAGAS_LIMIT=30 ./scripts/run-prompt-eval.sh judge
# Resume: a variant whose dataset (generate) or CSV (judge) already exists is skipped; delete the file to redo it.
# It takes days with the full set; start it detached, e.g. in tmux. The retrieval is identical for the three
# variants, so the judge's disk cache (the same /tmp folder for all runs) answers the context metrics of the
# 2nd and 3rd variant from the cache and only the answer-dependent metrics are judged again.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-all}"
case "$MODE" in plan|generate|judge|report|all) ;; *) echo "Usage: $0 [plan|generate|judge|report|all]" >&2; exit 1 ;; esac

PROJECT="cisuc-prompteval"

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# PROMPT_EVAL_* values the caller passed win over config/evaluation.env.
PROVIDED="$(env | grep '^PROMPT_EVAL_' || true)"

# Same loading order as run-application.sh / run-diagnostics.sh; always called in a subshell.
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

for f in config/evaluation.env config/chatbot.env config/chatbot-common.env; do
  [[ -f "$f" ]] || die "$f is missing"
done
( load_env
  for v in PROMPT_EVAL_VARIANTS PROMPT_EVAL_OUT_DIR PROMPT_EVAL_GROUND_TRUTH PROMPT_EVAL_RAGAS_LIMIT PROMPT_EVAL_TIMEOUT ORCHESTRATOR_HOST_PORT; do
    [[ -n "${!v:-}" ]] || die "$v is missing (config/evaluation.env, config/chatbot.env)"
  done ) || exit 1
eval "$(load_env; echo "VARIANTS='$PROMPT_EVAL_VARIANTS' OUT='$PROMPT_EVAL_OUT_DIR' GT='$PROMPT_EVAL_GROUND_TRUTH' LIMIT='$PROMPT_EVAL_RAGAS_LIMIT' TIMEOUT='$PROMPT_EVAL_TIMEOUT' PORT='$ORCHESTRATOR_HOST_PORT'")"

for v in $VARIANTS; do
  case "$v" in atual|parcial|separado) ;; *) die "unknown variant '$v' in PROMPT_EVAL_VARIANTS (atual, parcial or separado)" ;; esac
done

DATASET_NAME="ragas_test_dataset.json"
CSV_NAME="ragas_evaluation_results.csv"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

n_questions() { python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['qa_pairs']))" "$GT" 2> /dev/null || echo "?"; }

# ---- plan ------------------------------------------------------------------------------------------
if [[ "$MODE" == "plan" ]]; then
  N="$(n_questions)"
  echo "variants:      $VARIANTS"
  echo "ground truth:  $GT ($N questions)$( [[ -f "$GT" ]] || echo '  <- NOT FOUND, copy it there')"
  echo "judge sample:  $( [[ "$LIMIT" == "0" ]] && echo "all" || echo "$LIMIT (stratified)")"
  echo "output:        $OUT"
  for v in $VARIANTS; do
    echo "  $v: dataset $( [[ -s "$OUT/$v/$DATASET_NAME" ]] && echo present || echo missing ), results csv $( [[ -s "$OUT/$v/$CSV_NAME" ]] && echo present || echo missing )"
  done
  echo
  echo "rough time (from the 27 Oct full run: phase 2 2.6 h, phase 3 16 h, per variant; the generation is slower now):"
  echo "  generate: ~3-5 h per variant;  judge: ~16 h for the first variant, less for the others (judge cache)"
  exit 0
fi

# ---- preflight ---------------------------------------------------------------------------------------
if [[ "$MODE" == "generate" || "$MODE" == "all" ]]; then
  for tool in docker curl python3 git; do command -v "$tool" > /dev/null || die "$tool not found"; done
  for f in secrets/chatbot-common.env secrets/chatbot.env; do [[ -f "$f" ]] || die "$f is missing (see secrets/README.md)"; done
fi
if [[ "$MODE" != "report" ]]; then
  [[ -f "$GT" ]] || die "ground truth $GT not found (not versioned: copy it there)"
fi

STACK_OVERRIDE=""
cleanup() {
  if [[ -n "$STACK_OVERRIDE" ]]; then
    log "stopping the stack"
    ( load_env; COMPOSE_PROJECT_NAME="$PROJECT" ./scripts/run-application.sh down "$STACK_OVERRIDE" > /dev/null 2>&1 ) || true
    STACK_OVERRIDE=""
  fi
}
trap cleanup EXIT

container_env() { # <service> <variable>
  local id
  id="$(docker ps -q --filter "label=com.docker.compose.project=$PROJECT" --filter "label=com.docker.compose.service=$1")"
  docker exec "$id" printenv "$2"
}

BUILT="false"

start_stack() { # <variant>
  # Always up-build: plain "up" runs "compose up --pull always", which tries to pull the locally built
  # cisuc-*:prompteval / cisuc-chromadb images from a registry and fails. After the first build it is a cache hit.
  local v="$1" override="$OUT/$1/override.yaml" cmd="up-build"
  cat > "$override" <<EOF
services:
  gui:
    profiles: ["disabled"]   # not needed for the evaluation, and avoids clashing with a running GUI
  orchestrator:
    environment:
      ORCH_PROMPT_VARIANT: "$v"
EOF
  log "starting stack (project $PROJECT, prompt $v, $cmd)"
  STACK_OVERRIDE="$override"
  ( load_env
    COMPOSE_PROJECT_NAME="$PROJECT" RAG_IMAGE=cisuc-rag:prompteval ORCHESTRATOR_IMAGE=cisuc-orchestrator:prompteval GUI_IMAGE=cisuc-gui:prompteval \
      ./scripts/run-application.sh "$cmd" "$override" > "$OUT/$v/up.log" 2>&1 ) || die "stack failed to start, see $OUT/$v/up.log"
  BUILT="true"

  local ready="false"
  for _ in $(seq 1 240); do
    if [[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 -X POST "http://127.0.0.1:${PORT}/chat/avaliacao" -H 'Content-Type: application/json' -d '{}' || true)" == "422" ]]; then
      ready="true"; break
    fi
    sleep 5
  done
  [[ "$ready" == "true" ]] || die "the orchestrator did not become ready on port $PORT (see $OUT/$v/up.log)"

  # Guard: the stack must really run the prompt it claims to (a wrong override would silently void the run).
  [[ "$(container_env orchestrator ORCH_PROMPT_VARIANT)" == "$v" ]] || die "ORCH_PROMPT_VARIANT is not $v in the orchestrator container"
  log "prompt variant verified: $v"

  # Keep the chat, SLM and embedding models loaded (the lab Ollama is shared and evicts idle models).
  ( load_env
    for m in $(printf '%s\n' "$MODEL_CHAT" "$MODEL_SLM" | sort -u); do
      curl -s -o /dev/null --max-time 600 "$OLLAMA_URL/api/chat" -d "{\"model\":\"$m\",\"stream\":false,\"keep_alive\":\"60m\",\"options\":{\"num_predict\":1},\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}]}" || true
    done
    curl -s -o /dev/null --max-time 600 "$OLLAMA_URL/api/embed" -d "{\"model\":\"$MODEL_EMBEDDINGS\",\"input\":\"x\",\"keep_alive\":\"60m\"}" || true )
}

# ---- generate (phase 2) ----------------------------------------------------------------------------
generate() {
  if [[ -z "$(docker ps -q --filter "label=com.docker.compose.project=$PROJECT")" ]] \
     && [[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${PORT}/" || true)" != "000" ]]; then
    die "something already answers on port ${PORT} (the orchestrator host port). Stop that stack first, e.g. ./scripts/run-application.sh down"
  fi
  for v in $VARIANTS; do
    local ds="$OUT/$v/$DATASET_NAME"
    mkdir -p "$OUT/$v"
    if [[ -s "$ds" ]]; then log "generate: $v already done ($ds), skipping"; continue; fi

    { echo "date: $(date '+%F %T')"; echo "commit: $(git rev-parse HEAD), $(git status --porcelain | wc -l | tr -d ' ') uncommitted file(s)"
      echo "variant: $v | ground truth: $GT | questions: $(n_questions)"; } > "$OUT/$v/run.txt"
    log "generate: $v started: $(tr '\n' ' ' < "$OUT/$v/run.txt")"
    start_stack "$v"

    ( load_env
      export ORCHESTRATOR_AVALIACAO_URL="http://127.0.0.1:${PORT}/chat/avaliacao" ORCHESTRATOR_TIMEOUT="$TIMEOUT" \
             RAGAS_GROUND_TRUTH_FILE="$GT" RAGAS_TEST_DATASET_FILE="$ds" PYTHONUNBUFFERED=1
      python3 tests/rag_ravluator.py --fase 2 ) 2>&1 | tee -a "$OUT/$v/phase2.log" || die "phase 2 failed for $v, see $OUT/$v/phase2.log (re-run to redo it)"
    cleanup

    [[ -s "$ds" ]] || die "phase 2 wrote no dataset for $v"
    # Questions the orchestrator could not answer carry an 'erro' and are dropped by the judge: more than 10% would
    # make the variant incomparable, so the dataset is set aside and the variant is regenerated on the next run.
    read -r total erros < <(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d), sum(1 for x in d if x.get('erro')))" "$ds")
    log "generate: $v done: $total questions, $erros with an orchestrator error"
    if (( erros * 10 > total )); then
      mv "$ds" "$ds.incompleto"
      die "$v: $erros of $total questions failed in the orchestrator; dataset kept as $ds.incompleto, re-run to regenerate"
    fi
  done
}

# ---- judge (phase 3) -------------------------------------------------------------------------------
judge() {
  for v in $VARIANTS; do
    local ds="$OUT/$v/$DATASET_NAME" csv="$OUT/$v/$CSV_NAME"
    if [[ -s "$csv" ]]; then log "judge: $v already done ($csv), skipping"; continue; fi
    [[ -s "$ds" ]] || die "judge: no dataset for $v ($ds); run '$0 generate' first"
    log "judge: $v started (limit: $LIMIT, 0 = all)"
    ( load_env
      export RAGAS_TEST_DATASET_FILE="$ds" RAGAS_RESULTS_CSV="$csv" RAGAS_LIMITE="$LIMIT" PYTHONUNBUFFERED=1
      python3 tests/rag_ravluator.py --fase 3 ) 2>&1 | tee -a "$OUT/$v/phase3.log" || die "phase 3 failed for $v, see $OUT/$v/phase3.log"
    # The evaluator prints the error and exits 0 when the judge fails, so the CSV is what proves it finished.
    [[ -s "$csv" ]] || die "judge produced no CSV for $v (see $OUT/$v/phase3.log); re-run to resume (the judge cache keeps finished calls)"
    log "judge: $v done: $csv"
  done
}

# ---- report ----------------------------------------------------------------------------------------
report() {
  local csvs=()
  for v in $VARIANTS; do
    [[ -s "$OUT/$v/$CSV_NAME" ]] && csvs+=("$OUT/$v/$CSV_NAME")
  done
  (( ${#csvs[@]} >= 2 )) || die "report needs at least two variants with a results CSV (found ${#csvs[@]})"
  ( load_env; COMPARE_OUT="$OUT/compare_ragas.md" python3 tests/compare_ragas.py "${csvs[@]}" )
  log "report: $OUT/compare_ragas.md"
}

case "$MODE" in
  generate) generate ;;
  judge) judge ;;
  report) report ;;
  all) generate; judge; report ;;
esac
log "PROMPT EVAL ($MODE) COMPLETE. Folder: $OUT"
