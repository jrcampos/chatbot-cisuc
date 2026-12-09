#!/usr/bin/env bash
# The corrections of the query-understanding (QU) path on the Ragas evaluation, one configuration at a time.
# A configuration is a set of QU_* switches (config/evaluation.env, QU_EVAL_ENV_<name>); each runs on its own stack
# (calls source off, plan model call with a generous timeout) over the dev split of the ground truth, so the
# judge sees the questions the planner was tuned on and nothing else is tuned on the test split.
#
# Usage: ./scripts/run-qu-eval.sh [plan|generate|judge|report|correctness|all]     (default: all)
#   plan      print the configurations, what already exists and a time estimate (only creates the output folder)
#   generate  phase 2, per configuration: its own stack, every question of the split through /chat/avaliacao,
#             the orchestrator log kept, and a summary of the paths taken (paths.txt)
#   judge     phase 3, per configuration: the Ragas judge on that dataset (hours; no stack needed)
#   report    compare the configurations' CSVs (tests/compare_ragas.py) into OUT/compare_ragas.md
#   correctness  is each answer right? (tests/judge_correctness.py over the datasets; the first configuration is the
#             baseline; no phase 3 needed; Ollama only) into OUT/correctness/correctness.md
#   all       generate, then judge, then report, then correctness
#
# Everything is configured in config/evaluation.env (QU_EVAL_*); a QU_EVAL_* value given on the command line wins,
# e.g.  QU_EVAL_CONFIGS="base cue" ./scripts/run-qu-eval.sh generate
# Resume: a configuration whose dataset (generate) or CSV (judge) already exists is skipped; delete it to redo it.
# Stop the application stack first (it uses the same orchestrator host port). Start this detached, e.g. in tmux.
# The retrieval of many questions is identical across configurations, so the judge's disk cache (the same /tmp
# folder for all runs) answers their context metrics from the cache and only what changed is judged again.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-all}"
case "$MODE" in plan|generate|judge|report|correctness|all) ;; *) echo "Usage: $0 [plan|generate|judge|report|correctness|all]" >&2; exit 1 ;; esac

PROJECT="cisuc-queval"
TAG="queval"
SWITCHES="QU_RETRIEVE_ON_DIRECT QU_REQUIRE_CUE QU_ENTITY_PRECEDENCE QU_FACTS_ENTITY_MODE QU_BREAKER_TRANSPORT_ONLY QU_SCHEMA_RELAX QU_FACTS_SKIP_EMPTY QU_INTERSECT"
ALLOWED="^(QU_MODE|QU_TIMEOUT_S|RAG_TOP_K|RAG_FUSION|${SWITCHES// /|})=[A-Za-z0-9._]+\$"

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# QU_EVAL_* values the caller passed win over config/evaluation.env.
PROVIDED="$(env | grep '^QU_EVAL_' || true)"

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
  for v in QU_EVAL_OUT_DIR QU_EVAL_GROUND_TRUTH QU_EVAL_SPLIT QU_EVAL_DEV_SIZE QU_EVAL_TIMEOUT QU_EVAL_QU_TIMEOUT_S QU_EVAL_RAGAS_LIMIT QU_EVAL_CONFIGS ORCHESTRATOR_HOST_PORT; do
    [[ -n "${!v:-}" ]] || die "$v is missing (config/evaluation.env, config/chatbot.env)"
  done ) || exit 1
eval "$(load_env; echo "CONFIGS='$QU_EVAL_CONFIGS' OUT='$QU_EVAL_OUT_DIR' GT='$QU_EVAL_GROUND_TRUTH' SPLIT='$QU_EVAL_SPLIT' DEV_SIZE='$QU_EVAL_DEV_SIZE' TIMEOUT='$QU_EVAL_TIMEOUT' QU_TIMEOUT='$QU_EVAL_QU_TIMEOUT_S' LIMIT='$QU_EVAL_RAGAS_LIMIT' PORT='$ORCHESTRATOR_HOST_PORT'")"

case "$SPLIT" in dev|test|all) ;; *) die "QU_EVAL_SPLIT must be dev, test or all (got '$SPLIT')" ;; esac

# The environment of a configuration (QU_EVAL_ENV_<name>), validated: only known variables, plain values.
config_env() { # <name> -> its assignments, one per line
  [[ "$1" =~ ^[a-z0-9_]+$ ]] || die "invalid configuration name '$1' (lower case letters, digits and _)"
  local value
  value="$( load_env; v="QU_EVAL_ENV_$1"; if [[ -z "${!v+x}" ]]; then echo "__UNDEFINED__"; else echo "${!v}"; fi )"
  [[ "$value" != "__UNDEFINED__" ]] || die "configuration '$1' has no QU_EVAL_ENV_$1 in config/evaluation.env"
  local a
  for a in $value; do
    [[ "$a" =~ $ALLOWED ]] || die "configuration '$1': '$a' is not allowed (QU_MODE, QU_TIMEOUT_S, RAG_TOP_K and the QU_* switches, plain values)"
    echo "$a"
  done
}
for c in $CONFIGS; do config_env "$c" > /dev/null; done

DATASET_NAME="ragas_test_dataset.json"
CSV_NAME="ragas_evaluation_results.csv"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
if [[ "$SPLIT" == "all" ]]; then GT_USED="$GT"; else GT_USED="$OUT/ground_truth_${SPLIT}.json"; fi

n_questions() { python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['qa_pairs']))" "$1" 2> /dev/null || echo "?"; }

# ---- plan ------------------------------------------------------------------------------------------
if [[ "$MODE" == "plan" ]]; then
  echo "configurations: $CONFIGS   (the first, $(echo "$CONFIGS" | awk '{print $1}'), is the baseline of the comparison)"
  for c in $CONFIGS; do
    echo "  $c: $(config_env "$c" | tr '\n' ' ')| dataset $( [[ -s "$OUT/$c/$DATASET_NAME" ]] && echo present || echo missing ), results csv $( [[ -s "$OUT/$c/$CSV_NAME" ]] && echo present || echo missing )"
  done
  echo "ground truth:   $GT$( [[ -f "$GT" ]] || echo '  <- NOT FOUND, copy it there')"
  echo "split:          $SPLIT$( [[ "$SPLIT" == "all" ]] || echo " (dev size $DEV_SIZE) -> $GT_USED, $(n_questions "$GT_USED") questions" )"
  echo "planner timeout in the stacks: ${QU_TIMEOUT} s (a configuration can set QU_TIMEOUT_S)"
  echo "judge sample:   $( [[ "$LIMIT" == "0" ]] && echo "every question of the split" || echo "$LIMIT (stratified)")"
  echo "output:         $OUT"
  echo
  echo "rough time per configuration for 100 questions (from the full 508-question runs: phase 2 ~3-5 h, judge ~16 h):"
  echo "  generate ~0.6-1 h;  judge up to ~3 h (less when contexts repeat: the judge cache)"
  exit 0
fi

# ---- preflight ---------------------------------------------------------------------------------------
if [[ "$MODE" == "generate" || "$MODE" == "all" ]]; then
  for tool in docker curl python3 git; do command -v "$tool" > /dev/null || die "$tool not found"; done
  for f in secrets/chatbot-common.env secrets/chatbot.env; do [[ -f "$f" ]] || die "$f is missing (see secrets/README.md)"; done
fi
if [[ "$MODE" != "report" && "$MODE" != "correctness" ]]; then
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

container_id() { # <service>
  docker ps -q --filter "label=com.docker.compose.project=$PROJECT" --filter "label=com.docker.compose.service=$1"
}
container_env() { # <service> <variable>
  docker exec "$(container_id "$1")" printenv "$2"
}

start_stack() { # <configuration>
  local c="$1" override="$OUT/$1/override.yaml"
  local assignments=() a has_timeout="false" qu_on="true"
  while IFS= read -r a; do
    [[ -n "$a" ]] || continue
    assignments+=("$a")
    [[ "$a" == QU_TIMEOUT_S=* ]] && has_timeout="true"
    [[ "$a" == "QU_MODE=off" ]] && qu_on="false"
  done < <(config_env "$c")
  [[ "$has_timeout" == "true" ]] || assignments+=("QU_TIMEOUT_S=$QU_TIMEOUT")
  # config/chatbot.env turns some switches on: a configuration means only what it names, so the others are off.
  local s
  for s in $SWITCHES; do
    [[ " ${assignments[*]} " == *" $s="* ]] || assignments+=("$s=false")
  done
  # RAG_FUSION belongs to the RAG service, not the orchestrator; a configuration that does not name it runs with off.
  [[ " ${assignments[*]} " == *" RAG_FUSION="* ]] || assignments+=("RAG_FUSION=off")
  {
    echo "services:"
    echo "  rag_cisuc:"
    echo "    environment:"
    for a in "${assignments[@]}"; do [[ "${a%%=*}" == RAG_FUSION ]] && echo "      RAG_FUSION: \"${a#*=}\""; done
    echo "  gui:"
    echo "    profiles: [\"disabled\"]   # not needed for the evaluation, and avoids clashing with a running GUI"
    echo "  calls_ingest:"
    echo "    profiles: [\"disabled\"]   # the funding calls are off in these runs: nothing to load"
    echo "  orchestrator:"
    echo "    environment:"
    echo "      CALLS_SOURCE: \"off\""
    for a in "${assignments[@]}"; do [[ "${a%%=*}" == RAG_FUSION ]] || echo "      ${a%%=*}: \"${a#*=}\""; done
  } > "$override"
  # Always up-build: plain "up" runs "compose up --pull always", which tries to pull the locally built images from a registry.
  log "starting stack (project $PROJECT, configuration $c: ${assignments[*]}, up-build)"
  STACK_OVERRIDE="$override"
  ( load_env
    COMPOSE_PROJECT_NAME="$PROJECT" RAG_IMAGE="cisuc-rag:$TAG" ORCHESTRATOR_IMAGE="cisuc-orchestrator:$TAG" \
      GUI_IMAGE="cisuc-gui:$TAG" CALLS_IMAGE="cisuc-calls:$TAG" \
      ./scripts/run-application.sh up-build "$override" > "$OUT/$c/up.log" 2>&1 ) || die "stack failed to start, see $OUT/$c/up.log"

  local ready="false"
  for _ in $(seq 1 240); do
    if [[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 -X POST "http://127.0.0.1:${PORT}/chat/avaliacao" -H 'Content-Type: application/json' -d '{}' || true)" == "422" ]]; then
      ready="true"; break
    fi
    sleep 5
  done
  [[ "$ready" == "true" ]] || die "the orchestrator did not become ready on port $PORT (see $OUT/$c/up.log)"

  # Guard: the stack must really run the configuration it claims to (a wrong override would silently void the run).
  [[ "$(container_env orchestrator CALLS_SOURCE)" == "off" ]] || die "CALLS_SOURCE is not off in the orchestrator container"
  local svc
  for a in "${assignments[@]}"; do
    svc="orchestrator"; [[ "${a%%=*}" == RAG_FUSION ]] && svc="rag_cisuc"
    [[ "$(container_env "$svc" "${a%%=*}")" == "${a#*=}" ]] || die "${a%%=*} is not ${a#*=} in the orchestrator container"
  done
  log "configuration verified: ${assignments[*]}"

  # With QU on, the entity index loads in a background thread; until it is ready every question takes the Base path.
  if [[ "$qu_on" == "true" ]]; then
    local qu_ready="false"
    for _ in $(seq 1 120); do
      if docker logs "$(container_id orchestrator)" 2>&1 | grep -q '\[QU\] pronto'; then qu_ready="true"; break; fi
      sleep 5
    done
    [[ "$qu_ready" == "true" ]] || die "the query understanding did not become ready in 10 minutes (see docker logs of the orchestrator)"
    log "query understanding ready"
  fi

  # Keep the chat, SLM and embedding models loaded (the lab Ollama is shared and evicts idle models).
  ( load_env
    for m in $(printf '%s\n' "$MODEL_CHAT" "$MODEL_SLM" "${QU_MODEL:-$MODEL_SLM}" | sort -u); do
      curl -s -o /dev/null --max-time 600 "$OLLAMA_URL/api/chat" -d "{\"model\":\"$m\",\"stream\":false,\"keep_alive\":\"60m\",\"options\":{\"num_predict\":1},\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}]}" || true
    done
    curl -s -o /dev/null --max-time 600 "$OLLAMA_URL/api/embed" -d "{\"model\":\"$MODEL_EMBEDDINGS\",\"input\":\"x\",\"keep_alive\":\"60m\"}" || true )
}

# The log of the orchestrator says which path every question took ([QU_PATH]); keep it and summarise it.
keep_logs() { # <configuration>
  local c="$1" log_file="$OUT/$1/orchestrator.log"
  docker logs "$(container_id orchestrator)" > "$log_file" 2>&1 || true
  grep -o '\[QU_PATH\] {[^}]*}' "$log_file" | sed 's/\[QU_PATH\] //' | sort | uniq -c | sort -rn > "$OUT/$c/paths.txt" || true
  local total base
  total="$(grep -c '\[QU_PATH\]' "$log_file" || true)"
  base="$(grep -c '\[QU_PATH\] {"caminho": "base", "motivo": "\(timeout\|breaker_open\|schema\|connection\|not_ready\|plan_none\|planner_error\|truncated\|invalid_json\|bad_response\|http_[0-9]*\)"' "$log_file" || true)"
  { echo "requests: $total | fell back to the Base path by a failure: $base"; cat "$OUT/$c/paths.txt"; } >> "$OUT/$c/run.txt"
  log "paths of $c: $total requests, $base fell back by a failure (see $OUT/$c/paths.txt)"
  if [[ "$(config_env "$c" | grep -c '^QU_MODE=off$' || true)" == "0" ]] && (( total > 0 && base * 20 > total )); then
    log "WARNING: more than 5% of the requests of $c did not use the query understanding: its numbers are diluted"
  fi
}

# ---- generate (phase 2) ----------------------------------------------------------------------------
generate() {
  if [[ -z "$(docker ps -q --filter "label=com.docker.compose.project=$PROJECT")" ]] \
     && [[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${PORT}/" || true)" != "000" ]]; then
    die "something already answers on port ${PORT} (the orchestrator host port). Stop that stack first, e.g. ./scripts/run-application.sh down"
  fi
  if [[ "$SPLIT" != "all" && ! -s "$GT_USED" ]]; then
    python3 tests/diagnostics/eval_planner.py split --ground-truth "$GT" --split "$SPLIT" --dev-size "$DEV_SIZE" --out "$GT_USED"
  fi
  for c in $CONFIGS; do
    local ds="$OUT/$c/$DATASET_NAME"
    mkdir -p "$OUT/$c"
    if [[ -s "$ds" ]]; then log "generate: $c already done ($ds), skipping"; continue; fi

    { echo "date: $(date '+%F %T')"; echo "commit: $(git rev-parse HEAD), $(git status --porcelain | wc -l | tr -d ' ') uncommitted file(s)"
      echo "configuration: $c ($(config_env "$c" | tr '\n' ' ')) | split: $SPLIT | ground truth: $GT_USED | questions: $(n_questions "$GT_USED")"; } > "$OUT/$c/run.txt"
    log "generate: $c started: $(tr '\n' ' ' < "$OUT/$c/run.txt")"
    start_stack "$c"

    ( load_env
      export ORCHESTRATOR_AVALIACAO_URL="http://127.0.0.1:${PORT}/chat/avaliacao" ORCHESTRATOR_TIMEOUT="$TIMEOUT" \
             RAGAS_GROUND_TRUTH_FILE="$GT_USED" RAGAS_TEST_DATASET_FILE="$ds" PYTHONUNBUFFERED=1
      python3 tests/rag_ravluator.py --fase 2 ) 2>&1 | tee -a "$OUT/$c/phase2.log" || { keep_logs "$c"; die "phase 2 failed for $c, see $OUT/$c/phase2.log (re-run to redo it)"; }
    keep_logs "$c"
    cleanup

    [[ -s "$ds" ]] || die "phase 2 wrote no dataset for $c"
    # Questions the orchestrator could not answer carry an 'erro' and are dropped by the judge: more than 10% would
    # make the configuration incomparable, so the dataset is set aside and regenerated on the next run.
    read -r total erros < <(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d), sum(1 for x in d if x.get('erro')))" "$ds")
    log "generate: $c done: $total questions, $erros with an orchestrator error"
    if (( erros * 10 > total )); then
      mv "$ds" "$ds.incompleto"
      die "$c: $erros of $total questions failed in the orchestrator; dataset kept as $ds.incompleto, re-run to regenerate"
    fi
  done
}

# ---- judge (phase 3) -------------------------------------------------------------------------------
judge() {
  for c in $CONFIGS; do
    local ds="$OUT/$c/$DATASET_NAME" csv="$OUT/$c/$CSV_NAME"
    if [[ -s "$csv" ]]; then log "judge: $c already done ($csv), skipping"; continue; fi
    [[ -s "$ds" ]] || die "judge: no dataset for $c ($ds); run '$0 generate' first"
    log "judge: $c started (limit: $LIMIT, 0 = all)"
    ( load_env
      export RAGAS_TEST_DATASET_FILE="$ds" RAGAS_RESULTS_CSV="$csv" RAGAS_LIMITE="$LIMIT" PYTHONUNBUFFERED=1
      python3 tests/rag_ravluator.py --fase 3 ) 2>&1 | tee -a "$OUT/$c/phase3.log" || die "phase 3 failed for $c, see $OUT/$c/phase3.log"
    # The evaluator prints the error and exits 0 when the judge fails, so the CSV is what proves it finished.
    [[ -s "$csv" ]] || die "judge produced no CSV for $c (see $OUT/$c/phase3.log); re-run to resume (the judge cache keeps finished calls)"
    log "judge: $c done: $csv"
  done
}

# ---- report ----------------------------------------------------------------------------------------
report() {
  local csvs=()
  for c in $CONFIGS; do
    [[ -s "$OUT/$c/$CSV_NAME" ]] && csvs+=("$OUT/$c/$CSV_NAME")
  done
  (( ${#csvs[@]} >= 2 )) || die "report needs at least two configurations with a results CSV (found ${#csvs[@]})"
  ( load_env; COMPARE_OUT="$OUT/compare_ragas.md" python3 tests/compare_ragas.py "${csvs[@]}" )
  log "report: $OUT/compare_ragas.md"
}

# ---- correctness -----------------------------------------------------------------------------------
correctness() {
  local datasets=()
  for c in $CONFIGS; do
    [[ -s "$OUT/$c/$DATASET_NAME" ]] && datasets+=("$OUT/$c/$DATASET_NAME")
  done
  (( ${#datasets[@]} >= 1 )) || die "correctness needs at least one dataset; run '$0 generate' first"
  ( load_env; PYTHONUNBUFFERED=1 python3 tests/judge_correctness.py --out "$OUT/correctness" "${datasets[@]}" )
  log "correctness: $OUT/correctness/correctness.md"
}

case "$MODE" in
  generate) generate ;;
  judge) judge ;;
  report) report ;;
  correctness) correctness ;;
  all) generate; judge; report; correctness ;;
esac
log "QU EVAL ($MODE) COMPLETE. Folder: $OUT"
