# Query understanding (`query_understanding/`)

Turns one user message into one plan: intent, operation, topics, named entities linked to the
entity index, set criteria, constraints, clauses and a retrieval map. One constrained model call
does the language work. Policy, ids, filters and sets are decided in code. `structured.py` compiles
the plan into searches and a facts block, which the Orchestrator runs (see `qu_integration.py`).

```
message ─► policy gate (cue regexes) ── fires ─► fixed answer (refusal / decline)
           │ pass
           ├─► plan cache (normalised text + config version + model + day)
           ├─► ONE Ollama call, JSON-schema `format`        timeout / HTTP error / invalid output
           │     {gate, route, domain, operation, entities,           │
           │      constraints, clauses, retrieval map, ...}           ▼
           │        │                                     no plan: the Base path answers
           │        ▼
           │   deterministic corrections (operation cues, set questions, model-only
           │   forbidden / off_topic / web_fetch confirmed by cues, clause split)
           │        ▼
           │   grounding: spans must occur in the message; ids from the linker
           │        ▼
           │   policy in code: any forbidden clause refuses all; off_topic overridden by an
           │   entity or a research term; ambiguous short names and missing referents ask
           ▼
        plan ─► structured.compile_plan: sets and relations from the entity index, topic
                match inside a set (match / possible / no match), filtered searches
```

| Module | Role |
|---|---|
| `config.py` | loads and checks `config/*.yaml` at start-up |
| `cues.py` | cue regexes, intent and topic classification, the policy gate |
| `contract.py` | the model's output schema, system prompt, few-shot turns and parser |
| `extractor.py` | the single HTTP call (bounded output, timeouts, circuit breaker) |
| `planner.py` | gate, cache, call, corrections, grounding, policy, clauses, retrieval map |
| `inventory.py`, `linker.py`, `grounding.py` | name aliases from the entity index; mention → id |
| `constraints.py` | years, limit, status, sort and programmes stated in the message |
| `entity_store.py`, `structured.py` | the entity index (relations, research areas) and plan compilation |
| `text.py` | normalisation, language detection, de-obfuscation |

| Config | Holds |
|---|---|
| `config/intents.yaml` | intents, topics, cue regexes, entity-linking thresholds, clarification texts, languages |
| `config/entities.yaml` | entity types, set populations and attributes, constraint fields, funding programmes |
| `config/extraction.yaml` | model settings, output vocabulary, correction cues, few-shot examples |
| `config/taxonomy.yaml` | research-area taxonomy used by the entity store |

The prompt and the schema are generated from the config. `tests/unit/query_understanding/test_contract.py`
pins their fingerprint, so any change to what the model receives must be deliberate.

## Running it

It is part of the Orchestrator image. Settings live in `config/chatbot.env`:

| Variable | Meaning |
|---|---|
| `QU_MODE` | `off` (Base path only) or `on` (the plan drives the answer) |
| `QU_MODEL` | Ollama model for the single call |
| `QU_TIMEOUT_S` | read timeout of the call; past it the Base path answers |
| `QU_LOG_QUERY_TEXT` | `false`: the plan log keeps a salted hash, the decisions and public ids only |

At start-up the entity index is fetched from the RAG service (`GET /entities`) in a background
thread, and the linker is built from it. Until it is ready, the Base path answers. The same happens
with `LLM_PROVIDER=openai`, because the call is Ollama-only and never billed.

```bash
python -m pytest tests/unit/query_understanding -q
python -m ruff check application/Orchestrator/query_understanding
```

## Limits

- Stateless: a follow-up such as "and his projects?" gets a clarification question.
- Chunks have no year, status or programme metadata. Constraints that no filter applies are passed
  to the answer model as notes.
- Research areas are free text, so a "who works on X" set is matched by score bands and may be partial.
