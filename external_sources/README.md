# External Sources — funding calls (EU and Portugal)

Extraction of **open and forthcoming funding calls** (EU and Portuguese) into a Postgres + pgvector store,
read by the chatbot through the `RAG_CALLS` retrieval service (`projects/rag_calls/`), the same
way CISUC's own data is read through `RAG_CISUC` from ChromaDB. Nothing here runs on the request
path: the loader (`calls_ingest`) runs once per deployment.

```
GUI ─► Orchestrator ─┬─► RAG_CISUC (/query) ─► chromadb               CISUC knowledge base
     (SLM source tag └─► RAG_CALLS (/query) ─► calls_db (Postgres + pgvector, read-only login)
      [CISUC] [CALLS] [AMBOS])                     ▲
                        calls_ingest (one-shot): store run --all + store embed --records-only
```

## Layout

```
external_sources/
  core/                     usable by any plugin, whatever its domain
    base.py                 plugin contract: SourcePlugin, Failure, FetchOutcome
    http_cache.py           cached GET, robots.txt, public-address URL guard
    resilience.py           retries, backoff, per-host circuit breaker
    documents/              PDF/DOCX/HTML -> Markdown (convert.py), storage by content hash (store.py)
  projects/                 the projects plugin: funding calls
    common/                 shared by every project source
      registry.py           discovers the sources (the source.yaml of every folder below)
      record.py             NormalizedRecord: one call or project in a common shape
      source.py             SpecSource: base of the sources mapped by one field spec per payload shape
      normalization/        field-spec engine (raw payload -> NormalizedRecord)
      documents/            call documents: link discovery, roles, programme profiles, fetch policy
      extraction/           fields read from call documents (budgets, deadlines; families in YAML)
      enrich.py             documents -> extraction -> provenance -> gaps
      verification.py       cross-layer checks, value ranges
      sources.py            numbered citable sources
      context.py            the text block the chatbot reads per call
      quality.py            required fields, coverage gates, alerts
      store/                Postgres + pgvector: migrations, runner, loader, read API
      yamlfile.py           YAML reader shared by every config loader (duplicate keys are errors)
      config/               store_policy.yaml, context_blocks.yaml, source_defaults.yaml (policies a source omits)
    rag_calls/              the RAG_CALLS service: retrieval API, its image, the one-shot loader (ingest.sh)
    eu_funding_tenders/     one source package: the EU Funding & Tenders Portal
      source.yaml           its sources (ft_portal, ft_cascade, ft_europeaid), field specs, programmes,
                            document rules, quality, verification
      client.py             search-API access shared by its pipelines
      topics.py, cascade.py, external_action.py   one pipeline per call type
      detail.py             per-call detail endpoint
      transforms.py         field transforms of its payload
    fct/                    FCT open and scheduled calls (listing + call pages) + announced ones (annual calendar PDF)
    portugal2030/           Portugal 2030 avisos: open/scheduled + planned, research objectives only (`scope`)
    eea_grants/             EEA and Norway Grants calls in Portugal (eeagrants.org call pages)
    era_learn/              ERA-NET / partnership joint calls open to research organisations (era-learn.eu)
    pt_funders/             funders' own call pages (`sites`): MIT, CMU, UT Austin Portugal; FLAD
```

Portuguese sources set `details.language = "pt"`: their records are full-text indexed with the
Portuguese configuration (migration 0004) and every text query is matched in English and Portuguese.

`core/` never imports `projects/`, the shared code in `projects/common/` never imports a source
package, and no source package imports another (`tests/unit/test_plugin_layout.py`).
Every source folder is code plus one `source.yaml`, with no `__init__.py` or config folder of its own.
`rag_calls/` is a service folder (no `source.yaml`), not a source: the registry ignores it.

## Three layers per call

| Layer | What | Where |
|---|---|---|
| 1. Search API | one pipeline per call type; a declarative field spec maps every raw key | source package, `source.yaml` `specs` |
| 2. Detail endpoint | richer per-item JSON, only fills what layer 1 left empty | source package (`detail.py` for the portal) |
| 3. Linked documents | call fiches, work programmes (PDF/DOCX/HTML -> Markdown); fields read by declarative extraction families chosen per programme | `core/documents/` (conversion), `projects/common/documents/`, `projects/common/extraction/`, the source's `programme_profiles`, `document_fields` |

Values from all layers are cross-checked (`projects/common/verification.py`): agreeing values are
corroborated, disagreeing numbers and dates are kept as ranges with every value and its source,
never a silently picked one. Every record carries numbered citable sources (`projects/common/sources.py`).

Every pipeline isolates failures per page and per record (`collect()` returns records, failures with
their raw payloads, and partial reasons) and records unknown raw keys as `schema_drift` gaps.

**Per-programme formats are configuration, not code.** A programme profile
(`programme_profiles` of the source) says which documents of its calls matter (classify rules
by URL, host and link text), which hosts are never fetched, and which extraction families read each
document role. A family (`document_fields`) is a set of section headings / anchors and field
rules (`text`, `eur`, dates, tables). A programme using a known call-fiche template needs one
profile line; a new document format needs a new family.

The sources and their specifics: `projects/eu_funding_tenders/README.md`.

## Layer 1: field specs (search API -> NormalizedRecord)

Each pipeline's raw payload is normalized by a declarative **field spec**: one
entry per pipeline under `specs:` in its source's `source.yaml` (e.g. `specs.topics`),
loaded with `projects.common.normalization.load_spec` and set on the plugin as `field_spec`.

Spec format:

- `source` — the source name.
- `fields` — every raw key the source sends must be **mapped or ignored with a
  reason** (`{ignore: "why"}`). Nothing is dropped silently, and the untouched
  payload always stays in `record.raw`.
- A mapping is a list of rules: `to` (target field), `parse` (a list of
  transform steps, e.g. `first`, `strip`, `html_to_text`, `iso_datetime`) and
  optionally `applies_to` (record types the rule applies to) and
  `may_be_empty: true` (the source can legitimately say "nothing here", e.g.
  HTML that is only `&nbsp;` or a budget of 0: an emptied value is then
  `n/a:source_empty` instead of `gap:empty`). One raw key may feed several
  targets.
- `not_applicable` — `{field: [record_types]}` for fields that no raw key can
  feed for a record type (e.g. a field only awarded projects carry).
- `finalizers` — named post-processing steps that run once all rules have been
  applied (e.g. `derive_status`).
- `transform_modules` — dotted module paths imported by `load_spec` before it
  validates the steps, so a spec brings its own source-specific transforms
  (the F&T spec lists `external_sources.projects.eu_funding_tenders.transforms`). A
  missing module or a non-list is a `SpecError`.

Transforms are registered with `@transform("name")`; pass
`produces_date=True` for one whose output is ISO-8601 UTC date(s) (like
`iso_datetime` and `ft_all_dates`). Date targets (`start_date`,
`deadline_date`) must include such a step (`load_spec` rejects the spec
otherwise).

Targets are the normalized top-level fields plus `details.<name>`. `details`
is a free-form dict for prepared extras (call identifier, keywords, budget
breakdown, links, ...) that do not deserve a top-level column. Output
conventions: dates are ISO-8601 UTC, `description` is cleaned text (no markup
or entities), and `status` is derived (an "open" call whose deadline has
passed becomes `closed`; the source's own label is kept in
`details.source_status`).

## Layer 3: documents (conversion details)

- PDFs: `pdftotext -layout`, then per-page clean-up — running headers/footers (a line repeated at
  the top/bottom of >= 40% of pages, and of >= 3), bare page numbers, and page-tail footnotes,
  which become `[^n]: text` lines (kept in the stored document, dropped from extracted prose).
  `<!-- page N -->` markers stay, so every extracted value carries the PDF page it was read on
  (`evidence[field].page`).
- Word (.docx): read with the standard library (zip + XML, entities not resolved, 50 MB cap):
  headings, paragraphs, table rows. Other zip archives are `unsupported_type`.
- europa.eu document landing pages ("Download (996 KB - PDF)"): for call-specific and
  programme-level roles the download link is followed once, same host only
  (`document_policy: follow_download_text_patterns`); stored metadata keeps `resolved_url`.
- Families can be anchored on the topic id (`anchored`), on a heading (`anchor.by_heading`, e.g.
  the EIC work programme: one rule per EIC call type) or on the CALL id (`call_anchored`, `{CALL}`
  in the pattern: Horizon WP call rows `HORIZON-MSCA-2026-DN-01 628.03` and call blocks
  `Opening: ... Deadline(s): ...`). `pattern` may be a list (first match wins); `eur_breakdown`
  keeps labelled call-TYPE budgets (EIC Accelerator Open / Challenges) apart from topic budgets.

## Verification, value ranges and sources

Every enriched record carries (see the source's `verification_policy`,
`projects/common/verification.py`, `projects/common/sources.py`):

- `details.verification[field]` for title, description, funding_amount, topic/call budgets,
  deadline_date, start_date, programme and eligibility: `status` (confirmed | single_source |
  conflicting | resolved | absent), the value per layer, how many independent layers agree (API
  and detail endpoint count as one), the source URLs/pages and `checked_at`. Agreeing document
  values are kept in `details.corroboration`. A topic budget equal to
  the call budget stated by the call document is labelled `level: call_total`.
- **Ranges, never a picked value**: when sources disagree on a number or a date, the verdict and
  `details.value_range[field]` hold `{min, max, primary, settled, status, values: [{value, layer,
  source, page?}]}`. The status stays `conflicting` unless an official source settles it: an
  official topic-page update notice newer than the document (`update_notices`), or a checked entry
  in the source's verdicts file (each with source URLs, quotes and `checked_at`). Settled
  ranges keep the settled value as `primary` and still list the others.
- `details.sources`: numbered citable sources — the record's own page (`SourceInfo.source_page`)
  first, then every stored document that supplied, corroborated or contradicted a
  value (`kind` call_document | work_programme | programme_document, `fields`, `pages`,
  `retrieved_at`, `last_modified`, `content_sha256`, `doc_id`, `download_url`, `disagrees_on`).
- `projects/common/context.py` packs a `[Sources]` block right after the card in every answering intent, shows
  value ranges with each value's source in the budget/deadline blocks, labels call totals as such,
  and adds every cited URL to `pack.citations`.

## The store (Postgres + pgvector)

```
 per source (every entry of a `sources` list) — one failing source never stops the rest
 collect ──► fetched.json ──► enrich (detail, documents, verification) ──► enriched.jsonl
                     └──► batch.json (spool) ──► loader ──► Postgres
 Postgres  extsrc.*  (writer)                                current.*  (read-only chatbot role)
   snapshot ── staging ─validate─► published (pointer swap)   records / calls (effective status)
   external_record + payload (raw, by hash)                   resolved_values (value, status, min..max)
   field_value  (provenance: every value of every layer)      field_values, record_documents
   resolved_value (status + range + contributing + sources)   document_chunks (+ embeddings)
   document / document_version / document_chunk (FTS, vector) source_freshness (stale, age, partial)
   record_tracking / record_change (new/changed/.../expired)  programmes, record_embeddings
   run / source_run / dead_letter / source_state
```

A load writes a new snapshot; after the validation gates (record-count drop, required-field
coverage collapse, empty batch) it is published by moving one pointer, so a failed or rejected load
never empties anything and the previous snapshot is one pointer move away. A call missing from a
complete run is carried over for `tracking.grace_runs` runs; a partial run never counts as an
absence; calls whose deadlines have all passed are served as `closed` at once.

### Running it

In the application stack (`./scripts/run-application.sh up-build`) four services do everything:

- `calls_db` — pgvector image; `projects/common/store/init/01-reader-role.sh` creates the read-only login (with
  `EXTSRC_DB_READER_STATEMENT_TIMEOUT_MS`) on the first start of an empty volume.
- `calls_migrate` — one-shot `store migrate`; `rag_calls` and `calls_ingest` start only after it succeeds.
- `calls_ingest` — one-shot load on every `up` (`projects/rag_calls/ingest.sh`): `store run --all`,
  `store embed --records-only`, `store status`, then it exits.
- `rag_calls` — the retrieval API (same image).

Configuration is in `config/chatbot.env`; the two passwords (`EXTSRC_DB_PASSWORD`,
`EXTSRC_DB_READER_PASSWORD`) in `secrets/chatbot.env` locally and in GitHub secrets in CI. Every
setting is required (no defaults in code). The first load of a new stack downloads every document
(about 15 minutes); until it is published `rag_calls` returns no calls. Manual commands run in a
fresh loader container:

```bash
docker compose -p <project> run --rm calls_ingest python -m external_sources.projects.common.store status
docker compose -p <project> run --rm calls_ingest python -m external_sources.projects.common.store coverage
docker compose -p <project> run --rm calls_ingest python -m external_sources.projects.common.store dead-letters
docker compose -p <project> run --rm calls_ingest python -m external_sources.projects.common.store run --source ft_cascade --fresh
```

Exit codes of `store run`: **0** all sources published complete · **1** degraded (a source partial,
rejected or failed — the last good data stays served, flagged) · **2** configuration error ·
**3** database unreachable (batches spooled, loaded by the next run) · **4** another run in progress
· **75** interrupted (resumed by the next run). Alerts go to `<work>/alerts.log`. PDF conversion needs `pdftotext` (poppler-utils, in the
image). Document fetches honour robots.txt and only reach http(s) hosts with public addresses
(every redirect re-checked: no access to the stack's services or the lab network); challenge
pages are dead letters, never bypassed.

### What the chatbot reads

Retrieval follows the same technique and values as `RAG_CISUC`, so both sources go through the
same process:

- The Orchestrator queries `RAG_CALLS` with the **full question and each SLM keyword**, interleaves
  the result lists (the full question gets half of the slots) and answers **HTTP 502** if a RAG call
  fails (`Orchestrator/rag_client.py`); retrieval runs before the answer stream starts.
- `RAG_CALLS` (`POST /query {query, top_k}` -> `{results: [{text, metadata}]}`): Postgres full-text
  search (any-term match, like BM25) and pgvector search, 20 candidates each, weighted RRF 0.6 / 0.4,
  a pool of max(2 x top_k, 20) rescored by the cross-encoder `unicamp-dl/mMiniLM-L6-v2-mmarco-v2`,
  LRU cache (512) of complete results, HTTP 500 on failure, `/health` 503 until warm. Settings:
  `CALLS_*` in `config/chatbot.env`, same values as the `RAG_*` of `RAG_CISUC`.
- Calls-specific: a call/topic identifier in the query is looked up exactly and goes first.
- Each call is one cited text block from `projects/common/context.py` (card, numbered sources, description, budget
  with ranges, deadlines): the first `CALLS_DETAILED` calls in full, the rest compact.

The read API is `projects/common/store/queries.py`: read-only login, 5 s statement timeout, parameterised SQL;
`/query` input is capped at 1,000 characters.

### Recovery runbook

| Failure | What happens automatically | What to do |
|---|---|---|
| Source API down / 5xx / timeouts | retries with backoff, circuit breaker; source marked `failed`, last snapshot kept and flagged `stale` (`current.source_freshness`), exit 1 | nothing; check `status`; next run refreshes |
| Some pages/programmes fail | snapshot published as `partial` with reasons; absent calls carried, absence not counted | nothing; `dead-letters` shows the pages |
| Malformed JSON / empty response | retried; then the page is a dead letter (with query) | nothing; the next run retries it |
| API schema drift | unknown keys → `schema_drift` gaps (raw kept), records without id → dead letters with payload | update the field spec; the next run re-normalizes |
| Document 404/403/corrupt/too large/unsupported | record loaded without it; document dead letter; robots-blocked is a policy outcome | nothing; the next run retries it |
| Validation rejects a snapshot (count drop, coverage collapse) | last good snapshot stays published, source `stale`, critical alert | inspect `extsrc.snapshot.validation`; if the drop is real: `run --source X --force-publish` |
| Database down at load | batch spooled (`runs/<id>/<source>/batch.json`), exit 3 | start the DB; the next `run` loads spooled batches first |
| Connection lost mid-load | transaction rolled back (nothing half-loaded), batch spooled, exit 3 | same as above |
| Process killed (kill -9, OOM, reboot) | lock released by the OS; checkpoints on disk | run again: it resumes the same run (fetch and enriched records are not redone) |
| SIGTERM (systemd stop, deploy) | current record finished, checkpoints flushed, exit 75 | run again to resume |
| Disk full | checkpointing disabled for the run (reported), data still loaded from memory, exit 1 | free space |
| Two runs at once | second exits 4 | nothing |
| Bad deploy / wrong data published | previous snapshot kept (`source_state.previous_snapshot_id`) | `UPDATE extsrc.source_state SET published_snapshot_id = previous_snapshot_id WHERE source = '...'` |

Retention runs at the end of each run (`common/config/store_policy.yaml: retention`). A dead letter is resolved
automatically when a later run loads or fetches the item.

## How to add a source

1. Check the licence/terms first (no scraping behind challenges, robots.txt honoured).
2. A funder with only web pages of calls needs no package: add it to `sites` in `pt_funders/source.yaml`.
   Otherwise create a folder `projects/<source>/` with:
   - the plugin (`SourcePlugin` in `core/base.py`, or `SpecSource` in `projects/common/source.py`
     for pages or JSON mapped by a field spec): fill `self.failures` / `self.partial_reasons`
     instead of raising, check `self.stop_requested()` between pages; leave nothing out silently:
     `self.skip(reason)` for an item dropped on a field (closed, duplicate), `self.keep(rule, ok)` for
     a rule on its content (counts go to the run's `stats.skipped`; a content rule that rejects all
     of 5+ items makes the run partial, so an outdated rule never expires stored records);
   - `source.yaml` (format in `projects/common/registry.py`): `sources` (name, plugin class,
     record kind, description, licence, attribution, base_url and, when it has them, `source_page`
     and `programme_id`), `specs` (its field specs; source-specific transforms under
     `transform_modules`), and only the policies it changes: `programmes`, `programme_profiles`,
     `document_fields`, `document_policy`, `verification_policy`, `verification_verdicts` and
     `quality_policy` default to `projects/common/config/source_defaults.yaml`.
     Nothing outside the folder changes: `store run --all` discovers it.
3. Tests: `tests/unit/test_<source>_plugin.py` with a recorded fixture, then
   `store run --source <name> --limit 5` in a dev stack.

## Tests

```bash
python3 -m pytest tests/unit -q          # no database, no network
python3 -m pytest tests/integration      # throwaway pgvector container (docker); skipped without docker, psycopg or the image
```
