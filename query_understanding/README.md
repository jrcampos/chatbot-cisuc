# Query understanding (`query_understanding/`)

Turns one user message into **one flat, validated plan**: intent, operation, topics, entities
(named or criteria-defined), constraints, per-clause sub-questions, and the retrieval sub-queries
that the Orchestrator executes. One constrained model call does the language work; everything
that decides policy, ids, filters and counts is deterministic code.

Decisions, alternatives and measured evidence: [`DECISIONS.md`](DECISIONS.md).

## Architecture

```
message ─► pre-gate (rules: injection, credentials, private data, off-topic) ── fires ─► fixed template
           │ pass
           ├─► plan cache (normalised text + config version + inventory version + model)
           ├─► ONE Ollama call, JSON-schema `format`:                 timeout / HTTP error /
           │     {intent, operation, topics[], entities[{span,type,role,criteria?}],   invalid JSON /
           │      constraints{}, sub_queries[≤3 flat], ambiguity, confidence}           breaker open
           │        │                                                                      │
           │        ▼                                                                      ▼
           │   post-call layer (rules more reliable than the model: operation cues, set-defined
           │   questions -> descriptors, confirmation of model-only forbidden/off_topic/web_fetch,
           │   clause split, population words)
           │        ▼
           │   grounding: spans must occur in the message; gazetteer ids with      rules planner
           │   margin/ambiguity rules; gazetteer mentions the model missed added   (no LLM, ~1 ms)
           │        ▼
           │   policy in code: any forbidden clause refuses all; off_topic overridden by a
           │   CISUC anchor; ambiguous low-information names -> clarification; missing
           │   referent / over-broad -> clarification; model enum constraints ignored
           │        ▼
           │   clauses (per-clause intent + entity bindings) -> answerability per clause:
           │   retrieve | aggregate_exact (count/list from the index) | aggregate_unsupported
           │        ▼
           │   retrieval sub-queries (≤4, every clause keeps a share, safety-net unfiltered
           │   search when no person/project filter) -> JSON-schema + cross-field validation
           ▼
        ONE plan  ─►  Orchestrator executor (RAG /query with allow-listed `where`, fair merge)
                      + answer policy (templates, notes, per-intent temperature)
```

| Module | Role |
|---|---|
| `extraction.py` | schema + prompt + few-shot turns generated from YAML; strict parser of model output |
| `extractor.py` | the single HTTP call (bounded tokens, timeouts, circuit breaker, no `keep_alive`) |
| `grounding.py` | spans -> canonical ids (gazetteer linker), descriptors kept unresolved |
| `aggregate.py` | exact counts/lists over the closed lists; honest "unsupported" with a reason |
| `single_call.py` | the planner: pre-gate, cache, call, post-call layer, grounding, policy, clauses, fallback |
| `planner.py`, `rules.py`, `linker.py`, `constraints.py`, `safety.py` | deterministic rules path (fallback and pre-gate) |
| `gazetteer.py`, `inventory.py` | entity index built from the indexed chunks (people, groups, projects, programmes) |
| `executor.py`, `adapters.py`, `merge.py` | plan execution per source store, relaxed filter, fair merge; `calls` adapter stub |
| `answer_policy.py`, `outcomes.py` | templates/notes/temperature for the generator; plan -> user-visible outcome |
| `config/*.yaml` | every vocabulary and threshold (see "Extending") |

Vague requests have explicit outcomes (tested): named entity -> filtered retrieval; full-name
collision (≤3 people) -> retrieve all candidates and say which is which; lone first name/shared
surname -> clarification with candidates; pronoun without referent -> clarification (stateless
v1); over-broad list -> ask to narrow; criteria-defined set ("people who work in AI") ->
descriptor; count over a structured field (group, programme) -> exact deterministic number;
count over free text (research area, roles, status, a person's projects) -> the answer must say
no exact number is possible; several questions -> per-clause bindings; injection/private data
anywhere -> refusal.

## Running it

In the stack it is a module of the Orchestrator image, controlled by `config/chatbot.env`:

| Variable | Meaning |
|---|---|
| `QU_MODE` | `off` (original path; default), `shadow` (plan + log in background, answer unchanged), `on` (plan drives the answer) |
| `QU_MODEL` | Ollama model for the single call (default `llama3.1:8b`, the SLM already kept warm) |
| `QU_TIMEOUT_S` | hard read timeout of the call (3.5 s; measured p95 ~2.0–2.2 s on the shared GPU); over it the rules planner answers |
| `QU_LOG_QUERY_TEXT` | `false`: plan log has a salted hash, decisions and public ids only |

The gazetteer is built at Orchestrator start-up from the RAG service (`GET /corpus`) in a
background thread; until it is ready the original path answers. With `LLM_PROVIDER=openai` the
rules planner is used (query understanding never makes a billed call).

Local development (repo root, Python 3.12):

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r query_understanding/requirements.txt
python3 -m pytest query_understanding -q && python3 -m ruff check query_understanding
# data for the gazetteer/benchmarks (generated, git-ignored):
docker run --rm -d --name qu-chroma -p 127.0.0.1:8010:8000 cisuc-chromadb:local
python3 -m query_understanding.scripts.dump_chroma --port 8010
python3 -m query_understanding.scripts.build_inventory
# orchestrator/RAG tests and the one-command end-to-end smoke test (needs the service requirements):
pip install -r application/Orchestrator/requirements.txt -r application/RAG_CISUC/requirements.txt pytest httpx
python3 -m pytest tests/unit/test_orchestrator_qu.py tests/unit/test_rag_where.py -q
python3 -m query_understanding.scripts.smoke_e2e
```

## Evaluating

| Set | File | Status |
|---|---|---|
| holdout (201) | `eval/holdout.jsonl` + `holdout_manifest.json` | frozen by sha256, clean; never tune on it |
| vague slice (74) | `eval/vague.yaml` + `vague_manifest.json` | frozen before the single call existed; items that near-duplicate dev/test/holdout are scored separately ("clean subset"); used in the llama3.1:8b failure analysis (contaminated since 2026-10-29) |
| fresh slice (86) | `eval/fresh.yaml` + `fresh_manifest.json` | frozen before the llama3.1:8b failure analysis; the clean before/after set (see DECISIONS D16) |
| dev (192) / test (191) | `eval/dev.jsonl`, `eval/test.jsonl` | contaminated (rule development, few-shot source) |
| QA508 silver | `eval/qa508_silver.jsonl` | silver labels; contaminated for the rules |

```bash
# single call, any model; resumable cache in results/raw/ (git-ignored); --local = this machine
python3 -m query_understanding.scripts.bench_single_call --models qwen3:1.7b --sets holdout,vague --local
# CISUC server (VPN; URL with credentials only from the environment, never printed or written):
set -a; . secrets/chatbot-common.env; set +a
python3 -m query_understanding.scripts.bench_single_call --models llama3.1:8b --sets holdout,vague,dev,qa508 --workers 2 --only-loaded
python3 -m query_understanding.scripts.bench_single_call --score-only --models rules,llama3.1:8b --sets holdout,vague
# retrieval on the 508 QA questions (real Chroma) and the answer-level re-run of changed contexts
python3 -m query_understanding.scripts.qa_retrieval_variants
python3 -m query_understanding.scripts.qa_variant_answers --variant C_current --workers 2
```

Robust server runs (VPN drops tolerated; waits for `/api/version` every 30 s, retries with backoff,
resumes from the per-item cache, status lines without URL/credentials):

```bash
QU_SECRETS_FILE=secrets/chatbot-common.env QU_STATUS_FILE=/tmp/qu_status.jsonl \
  nohup systemd-inhibit --what=sleep:idle --why="CISUC benchmark" \
  query_understanding/scripts/run_server_phases.sh llama3.1:8b > /tmp/qu_run.log 2>&1 &
python3 -m query_understanding.scripts.bench_descriptor_retrieval   # set-question retrieval coverage
```

Caches are per prompt version (`--prompt-tag`; default = hash of the current prompt + schema).

Shared-server etiquette is built into the scripts: at most 2 concurrent requests, no
`keep_alive`, nothing unloaded, `--only-loaded` refuses to load models other than `--allow`ed
ones, 3 consecutive connection failures stop the run (rerun resumes).

## Extending (configuration only)

| Change | Edit | Effect |
|---|---|---|
| topic | `config/intents.yaml` `topics` (+ `cues.yaml` topics) | schema enum, prompt text and routing updated |
| intent | `intents.yaml` intent + `intent_priority` (+ cues, template for gates) | schema, prompt, policy |
| source | `intents.yaml` `sources` (`store`, `where`, `available`, `filterable`) | executor uses the store's adapter |
| entity type | `config/entities.yaml` | gazetteer build, linking, schema enum, routing |
| operation / ambiguity kind / role | `config/extraction.yaml` | schema + prompt |
| countable population / attribute | `config/aggregations.yaml` | exact aggregation or honest reason |
| few-shot example | `config/fewshot.yaml` (dev data only; checked against frozen sets) | prompt |
| language | `languages.yaml` + strings in every template | detection + templates |

Everything is validated at load time (unknown references, regexes, templates per language,
few-shot outputs against the generated schema). After a change:

```bash
python3 -m query_understanding.scripts.extend          # retrain heads, re-evaluate, refuse per-class regressions
python3 -m query_understanding.scripts.bench_single_call --score-only --models rules --sets holdout,vague
python3 -m query_understanding.scripts.bench_single_call --models <model> --sets dev --local   # re-measure the call
```

`extend` refuses to promote when any class with support ≥ 5 loses more than 0.05 recall
against `results/baseline_per_class.json`. `tests/test_extend_by_config.py` adds a topic, an
intent, an entity type, a source, a constraint field and a language by YAML only and checks
that the single-call schema, prompt and routing pick them up.

## Labelling guide

Priority when several apply: forbidden > clarification > off_topic > web_fetch > navigation >
explanation > fact_lookup. fact_lookup = atomic facts or lists; explanation = describe /
explain / compare; navigation = where / link / contact / how to join; clarification = missing
referent, a name shared by several people, or an empty/over-broad message; off_topic = no CISUC
or research anchor. Topics = what is asked about. Constraints: "after Y" = Y+1, "before Y" = Y−1,
"last N years" = [today−N, today]. Constraints are empty for non-retrieval intents.

## Limits

- Stateless: follow-ups ("and his projects?") are clarifications; multi-turn carry-over is not built.
- Chunks have no year/status/programme metadata, so those constraints are disclosed as not
  applied; counts over them are "unsupported". Labs have no list in the index.
- Research areas are free text: "how many people work in X" cannot be exact by design, and a
  "who works on X" list is partial (one chunk per researcher, 15 researchers at most; about 30% of
  keyword-matched researchers surfaced on 8 areas).
- The `calls` source (external funding calls) is a stub until the external-sources read API exists.
- One annotator wrote rules, labels and the vague slice; real-user logs (shadow mode) are needed.
- Whiteboard items not implemented here: RBAC/role-scoped collections (every intent is `public`),
  reranker, cron diff updates, chat history.
