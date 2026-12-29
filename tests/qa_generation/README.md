# QA Ground Truth Generation

Generates and validates the ground-truth question/answer pairs used as the
reference dataset by the RAG evaluation pipeline in `tests/rag_ravluator.py`.

This directory covers question generation and ground-truth validation. The
evaluation pipeline that consumes the output — running the questions against
the RAG/orchestrator stack and scoring with Ragas (`rag_ravluator.py`
Phases 2 and 3) — is separate work and is not part of this directory.

## Pipeline

```
ChromaDB (local)  ─┐
                   ├─→ extract_corpus.py ──→ corpus/corpus.json
news_combined.md  ─┘                              │
                                                  ▼
                                     generate_ground_truth.py
                                                  │
                                                  ▼
                                    output/ragas_ground_truth.json
                                                  │
                                                  ▼
                                     validate_ground_truth.py
                                                  │
                          ┌───────────────────────┴──────────────────────┐
                          ▼                                              ▼
    output/ragas_ground_truth_validacao.json   output/ragas_ground_truth_sinalizados.json
```

### Layout

```
tests/qa_generation/
├── README.md
├── extract_corpus.py
├── generate_ground_truth.py
├── validate_ground_truth.py
├── corpus/     # extracted corpus        (generated, gitignored)
└── output/     # ground truth + verdicts (generated, gitignored)
```

Only the four source files are versioned. `corpus/` and `output/` hold
generated data and are gitignored; both are recreated by running the
pipeline. The ground-truth files are small enough (~470KB total) to share
directly with whoever needs them.

All three scripts are run through `./scripts/run-evaluation.sh` from the
repository root, which loads their configuration (see "Environment
variables" below). `extract_corpus.py` is free; the other two make billed
model calls (Gemini on Vertex AI or OpenAI, chosen by `QA_LLM_PROVIDER`).

```bash
./scripts/run-evaluation.sh extract                 # one stage
./scripts/run-evaluation.sh extract generate        # several, in the given order
./scripts/run-evaluation.sh extract -- --output <path>   # arguments for a single stage
```

Stages: `extract` (`extract_corpus.py`), `generate`
(`generate_ground_truth.py`), `validate` (`validate_ground_truth.py`) and
`evaluate` (`tests/rag_ravluator.py`, which asks interactively which of its
phases to run).

## Prerequisites

- A local ChromaDB running and reachable at `CHROMA_ANALYSIS_URL`,
  containing the collection named by `CHROMA_COLLECTION`.
  See "Providing the ChromaDB" below.
- `.local/raw/news/markdown/news_combined.md`, produced by
  `./scripts/run-ingestion.sh` (the Articles category reads it directly).
- `secrets/evaluation.env` defining the variables marked as coming from it
  in "Environment variables" below.
- Python dependencies: `pip install -r tests/qa_generation/requirements.txt`
  (`requests`, plus `google-genai` for Vertex AI).
- For Vertex AI: Application Default Credentials
  (`gcloud auth application-default login`) for an account with the Vertex
  AI User role on `GOOGLE_CLOUD_PROJECT`, with the Vertex AI API enabled.

### Providing the ChromaDB

Either build it from scratch, or run an image that was already published by
the preprocessing CI workflow.

**Build it from scratch** — requires `CISUC_TOKEN` (scraping), an OpenAI key
(enrichment), and access to the lab Ollama instance, which the embedding step
runs through:

```bash
export HOST_UID=$(id -u) HOST_GID=$(id -g)
./scripts/build-preprocessing.sh    # build image, start containers
./scripts/run-ingestion.sh          # scrape  -> .local/raw
./scripts/run-enhancement.sh        # enrich  -> .local/enriched  (billed OpenAI)
./scripts/run-embeddings.sh         # embed   -> populates Chroma (needs Ollama)
./scripts/finish-preprocessing.sh   # commit  -> cisuc-chromadb:local
```

**Serve it on a host port.** The `chromadb` service in
`preprocessing/docker-compose.yaml` publishes no host port — it is only
reachable from inside the compose network — so `extract_corpus.py` cannot
reach it directly. Run the committed image instead:

```bash
docker run -d --name chroma-local -p 8000:8000 cisuc-chromadb:local
```

The same applies to a published image, which is useful for reproducing an
older corpus (the tag is the commit SHA):

```bash
docker run -d --name chroma-pinned -p 8001:8000 \
  ghcr.io/<owner>/cisuc-chromadb:<commit-sha>
CHROMA_ANALYSIS_URL=http://localhost:8001 \
  ./scripts/run-evaluation.sh extract -- --output corpus/corpus-pinned.json
```

Note that a corpus is only fully reproducible from a pinned image for
People, Projects, Groups and Institutional. Articles are read from
`news_combined.md`, which reflects whenever ingestion last ran and is not
pinned by the image.

### Environment variables

The scripts load no files themselves: like the other `scripts/run-*.sh`,
`run-evaluation.sh` exports the files below and the Python code only reads
`os.environ`. All variables are required and have no defaults in code: a
missing one stops the script with a `KeyError` (or, for the model
variables, an explicit error naming them) before any work is done. Only the
model variables of the selected provider are required.

| Variable | Defined in | Used by |
|---|---|---|
| `CHROMA_ANALYSIS_URL` | `config/evaluation.env` (versioned) | `extract_corpus.py` |
| `CHROMA_COLLECTION` | `config/chatbot-common.env` (versioned; do not redefine) | `extract_corpus.py` |
| `QA_LLM_PROVIDER` | `config/evaluation.env` | generation, validation: `vertex` or `openai` |
| `QA_VERTEX_MODEL_GENERATE` | `config/evaluation.env` | generation (vertex) |
| `QA_VERTEX_MODEL_VALIDATE` | `config/evaluation.env` | validation (vertex) |
| `GOOGLE_CLOUD_LOCATION` | `config/evaluation.env` | generation, validation (vertex) |
| `GOOGLE_CLOUD_PROJECT` | `secrets/evaluation.env` | generation, validation (vertex) |
| `OPENAI_API_KEY` | `secrets/evaluation.env` | generation, validation (openai) |
| `OPENAI_MODEL_EVALUATOR` | `secrets/evaluation.env` | generation, validation (openai) |

Vertex AI uses no key: the `google-genai` client authenticates with the
Application Default Credentials of whoever runs the script.

Optional: `QA_PRICE_GENERATE_IN`, `QA_PRICE_GENERATE_OUT`,
`QA_PRICE_VALIDATE_IN` and `QA_PRICE_VALIDATE_OUT` (USD per million tokens,
in `config/evaluation.env`) turn the token counts printed after each run into
a cost estimate. Thinking tokens are counted as output, as Vertex bills them.
Without them only token counts are printed.

`config/` files are versioned; `secrets/evaluation.env` is gitignored, so
each person keeps their own copy (in CI, its variables would come from
secrets instead). A `CHROMA_ANALYSIS_URL` exported in the shell takes
precedence over `config/evaluation.env`, which is how the pinned-image example
above points at another database.

The news markdown is always read from `<repo>/.local`, the host directory
the preprocessing containers mount as their workspace.

---

## 1. `extract_corpus.py`

Builds one document per entity and writes `corpus/corpus.json`.

### Why the corpus needs building

`enhancement.py` writes *consolidated* Markdown files — every researcher in a
single `enriched_api-users.md`, every project in a single
`enriched_projects_full.md`. The generator treats each document as one
indivisible unit and truncates it at 3000 characters, so without a
re-splitting step an entire category's questions would be drawn from one or
two entities. This script performs that split.

It reads from ChromaDB rather than the Markdown files because ChromaDB is
what the RAG queries at runtime: a corpus extracted from it is guaranteed to
describe content the system can actually retrieve.

### Sources

| Category | Source | Grouped by |
|---|---|---|
| People | chunks with `type=researcher_profile` | `Entity_Name` metadata |
| Projects | chunks with `type=research_project` | `Entity_Name` metadata |
| Groups | chunks with `type=research_group` | `source_file` metadata |
| Institutional | chunks with `type=general_research_data` | `source_file` metadata |
| Articles | `.local/raw/news/markdown/news_combined.md` | `title:` block |

Articles are the one category not taken from ChromaDB. News chunks there all
share the same generic `source_file`/`Document_Title` from the consolidated
file, and the character-based splitter does not respect article boundaries,
so per-article grouping from chunk metadata is not reliable. The ingestion
Markdown has not been chunked and still carries one
`title:`/`date:`/`url:` block per article, allowing exact reconstruction.

### How it works

1. `get_collection_id()` resolves the `cisuc_rag` collection, then
   `fetch_all_chunks()` pages through the whole collection (500 chunks per
   request) collecting each chunk's text and metadata.
2. `build_corpus()` buckets every chunk by its `type` metadata and groups it
   into entities using the key from the table above.
3. `join_chunks()` reassembles each entity's text, dropping exact duplicate
   chunks and ordering them via `section_order()`: description first, then
   `Projects`, then `Publications`. Publication lists are far larger than the
   rest of a profile, so without this ordering the Projects section would
   fall outside the 3000 characters the generator reads from each document.
4. Per-person project links are collected from chunks carrying both
   `Section=Projects` and `Item_Name`. These populate each person's
   `projects` list and are what `generate_ground_truth.py` uses to build
   genuine person↔project pairs.
5. Per-person research groups are parsed from the profile's "Research Groups"
   list (the acronym in brackets, e.g. `(IS)`), and per-project members from
   the "Associated Members" section. There is no group↔project link in the
   data: the generator derives it from these two lists.
6. Text cleanup, for question generation only: the site navigation menu
   (scraped as one concatenated line) is stripped from group and
   institutional pages, and institutional pages that are unrendered Vue
   templates (`{{ ... }}` markers) are excluded and listed in
   `_meta.excluded_templates`. Their only content is interface text such as
   "There are no results for the desired criteria".
7. `parse_articles()` splits the news Markdown on its `title:` blocks.
8. A `_meta` block records the Chroma URL, collection, chunk count,
   extraction timestamp and git commit, so a corpus can be traced back to the
   database build it came from. Consumers read only the category keys and
   ignore `_meta`.

### Usage

```bash
./scripts/run-evaluation.sh extract
```

`--output <path>` writes elsewhere than the default `corpus/corpus.json`.

### Output shape

```json
{
  "people":        [{"name": "...", "text": "...", "projects": ["..."], "groups": ["is"]}],
  "projects":      [{"name": "...", "text": "...", "members": ["..."]}],
  "groups":        [{"id": "...", "text": "..."}],
  "institutional": [{"id": "...", "text": "..."}],
  "articles":      [{"title": "...", "text": "..."}],
  "_meta":         {"chroma_url": "...", "collection": "...", "excluded_templates": ["..."],
                    "chunks": 0, "extracted_at": "...", "git_commit": "..."}
}
```

---

## 2. `generate_ground_truth.py`

Reads `corpus/corpus.json` and writes `output/ragas_ground_truth.json`.

Calls the model once per batch (more if pairs are rejected; see "Checks"),
asking for a fixed number of questions per batch until each category's
target is met. All provider-specific code is in `invocar_llm(system_prompt,
human_prompt) -> dict`, which sends a JSON-mode request and returns the
parsed response.

### Sampling targets

`META_PERGUNTAS` sets how many questions each category contributes:

| Category | Target |
|---|---|
| Grupos | 18 |
| Pessoas | 140 |
| Projetos | 120 |
| Institucional | 40 |
| Artigos | 47 |
| Estrategico_PessoaProjeto | 100 |
| Estrategico_GrupoProjeto | 50 |
| **Total** | **511** |

The plan totals 511 because 7 questions could not be produced without
repeating facts: three Institucional batches (the institutional pages ran out
of distinct facts) and three Pessoa↔Projeto batches were closed with
`--fechar-lote` (see "Usage") 7 questions short, and Artigos (821 articles)
was raised from 40 to 47 to keep the dataset at 508. Raising Artigos only
appends batches: the first 40 sampled articles are unchanged.

### Batching

`construir_plano()` builds the batches (documents + number of questions to
ask) for each category without calling the model. Each category has its own
random generator, seeded from `--seed` and the category name, so generating
a subset of categories yields exactly the batches those categories would get
in a full run.

- **One question per document** (Pessoas, Projetos): `META_PERGUNTAS[topic]`
  documents are sampled and each batch of 6 asks for one question per document.
- **Shuffled** (Grupos, Institucional, Artigos): all documents are shuffled
  and split into batches; the target is spread over the batches, with the
  remainder going one each to the first batches.
- **Pessoa↔Projeto**: people with at least one project in the corpus are
  sampled, each paired with one of their projects; two pairs per batch.
- **Grupo↔Projeto**: the group pages do not list projects, so the link is
  derived from members. Each batch holds the group page and 3 projects with at
  least one member of that group (3 batches per group).

Every document has a unique id (`grupo:sse`, `pessoa:<name>`,
`projeto:<name>`, `institucional:<file>`, `artigo:<position>`; news titles
repeat, so articles use their position). Project and group documents start
with their complete member list, so the list survives truncation and the
model can tell whether a "which researcher" question has a single answer.

Run `--dry-run` to print the plan, including every Grupo↔Projeto batch,
without calling the model.

### Prompting

Each document is truncated to `LIMITE_CARACTERES` (3000) and introduced with
a `--- Doc: <name> ---` header. The system prompt combines a per-category
instruction (`INSTRUCOES`), the exact number of questions required, the
rules below (`REGRAS_PERGUNTAS`) and the JSON response shape. Prompts are
written in English.

The questions are later asked to a chatbot that searches the whole knowledge
base and never sees these excerpts, so the rules are:

1. Questions and reference answers are in English, even when the source
   documents are in Portuguese; proper names stay as written in the corpus.
2. Name the person, project, group or article explicitly; never refer to
   "the text", "the document" or "the provided text".
3. Ask only about facts the documents state; never write a reference
   answer saying something does not exist or is not mentioned. An excerpt
   is truncated and is one document among many, so "not in this excerpt"
   is not "not in the knowledge base".
4. In a "who / which researcher / which project" question, the clue must
   single out one answer among all listed members and projects, or the
   reference lists every match.
5. Never copy example placeholders (X, Y, "project Y") into a question.
6. No questions about menus, navigation, empty-page messages or scraping
   metadata.
7. The reference answer is one to three complete sentences answering exactly
   what was asked, with no unrequested details; at most two asks per
   question. `rag_ravluator.py` scores `context_recall` and
   `context_precision` against the reference, so every extra fact in it is a
   fact retrieval is penalised for missing.
8. Group leadership comes only from the "Official group leader" line that
   starts each group document (parsed from the group's official page by
   `lideres_grupos()`). Some LLM-enriched profiles contradict it (one
   profile says Jorge Henriques leads AC; the official AC page says César
   Teixeira).

`topico` is overwritten with the batch's real topic, and `dificuldade` is
forced to `dificil` for strategic questions.

### Checks

`verificar_par()` rejects pairs that break rules 1, 2, 3 or 5.
`verificar_lideranca()` rejects a pair whose answer, or whose question when it
asserts a leader by name ("group leader X", "X, the leader of ..."), names a
group leader other than the official one. A pair is rejected as
`pergunta_repetida` when its question shares at least 75% of its content
words (Jaccard, `LIMIAR_SEMELHANCA`) with any other question in the ground
truth, or its answer shares at least 45% (`LIMIAR_SEMELHANCA_RESPOSTA`) with
another answer, including previously rejected ones. The answer check catches the same fact asked
twice from different documents (a researcher's bio appears both on the group
page and in the profile). Reworded duplicates below these thresholds still
need manual review: distinct questions about two people with the same
position reach the same similarity. Rules 2, 3 and 5 are checked with regular expressions
in Portuguese and English. Rule 1 counts Portuguese and English function
words (`parece_portugues()`), ignoring quoted titles. It judges the question
and answer together, and each one alone only when it has enough function
words to be a sentence, so a short answer that is a Portuguese proper name is
not rejected. On the previous dataset it flagged 507/508 Portuguese pairs and
1/508 English pairs (an answer that is a long Portuguese project name). When a
batch falls short, it is asked again for the missing questions, with the
rejected questions quoted back, up to `MAX_TENTATIVAS` (2) more times.
Rejected pairs are written to `<output>_rejeitados.json` with their reasons.
A batch that still falls short is reported at the end of the run.

Rule 4 cannot be decided in code. `avisos_unicidade()` adds an `avisos` field
to any "who / which researcher" question about a project whose reference
names only some of its members, listing the others, for manual review. The
validator also checks this rule.

### Usage

```bash
./scripts/run-evaluation.sh generate
./scripts/run-evaluation.sh generate -- --dry-run
./scripts/run-evaluation.sh generate -- \
    --categorias Estrategico_PessoaProjeto Estrategico_GrupoProjeto \
    --output tests/qa_generation/output/estrategico.json
```

`--output` is required when `--categorias` is a subset, so a partial run
never overwrites the full ground truth. `--corpus` reads another corpus file.

Generation is resumable: the file is written after every batch, and a run
only fills batches that have fewer questions than the plan asks for.
`--por-execucao N` stops once about N new questions were generated, so a
large run can be done in chunks, each validated and reviewed before the next:

```bash
GT=tests/qa_generation/output/ragas_ground_truth.json
./scripts/run-evaluation.sh generate -- --output $GT --por-execucao 20
./scripts/run-evaluation.sh validate -- --input $GT
# review; then reject pairs by index, with the reason shown to the model on refill
./scripts/run-evaluation.sh generate -- --output $GT --rejeitar 5 10 --motivo "near-duplicate of ..."
./scripts/run-evaluation.sh generate -- --output $GT --por-execucao 20   # refills, then continues
```

`--rejeitar` removes the pairs (no model call) and records them in
`<output>_rejeitados.json` as `revisao_manual: <motivo>`; the next run
regenerates them. `--fechar-lote LOTE...` marks batches whose source has no
new facts left as complete with what they have, so later runs stop trying to
refill them; closed batches are stored in `<output>_rejeitados.json`
(`lotes_fechados`).

Every model call's token counts are appended to `<output>_uso.json` (and
`<output>_uso_validacao.json` for validation), and a usage and cost summary
is printed after each run, totalled across runs.

### Output shape

```json
{
  "_meta": {"gerado_em": "...", "seed": 42, "categorias": ["..."],
            "limite_caracteres": 3000, "corpus_extraido_em": "...", "corpus_git_commit": "..."},
  "qa_pairs": [
    {
      "dificuldade": "facil" | "medio" | "dificil",
      "topico": "Grupos" | "Pessoas" | "Projetos" | "Institucional" | "Artigos" | "Estrategico",
      "question": "...",
      "ground_truth": "...",
      "categoria": "Estrategico_GrupoProjeto",
      "lote": "Estrategico_GrupoProjeto#4",
      "fontes": ["grupo:bai", "projeto:..."],
      "avisos": ["..."]
    }
  ]
}
```

`avisos` is present only when non-empty. This is the shape `tests/rag_ravluator.py` expects as input to its Phase 2
and Phase 3. Note that `dificuldade` is only ever prompted as `facil` or
`dificil`; the model occasionally returns `medio` on its own for borderline
questions, which matters if downstream analysis filters strictly on the two
prompted values.

---

## 3. `validate_ground_truth.py`

Fact-checks every generated pair against the source text it came from, and
writes `output/ragas_ground_truth_validacao.json` and
`output/ragas_ground_truth_sinalizados.json`.

Generation produces plausible questions and answers, but nothing in that step
verifies that a `ground_truth` is actually correct according to the text it
was written from. This script re-sends each batch's source text to the same
model, this time as a fact-checker rather than a generator, and records a
verdict per question:

| Verdict | Meaning |
|---|---|
| `suportado` | Fully and correctly grounded in the source text. |
| `parcialmente_suportado` | Partially correct, incomplete, or imprecise. |
| `nao_suportado` | Not grounded in the text — invented, wrong, or unrelated. |
| `erro_validacao` | No parseable verdict returned; treated as needing review, never as passing. |

For anything other than `suportado`, the model proposes a fix in
`sugestao_correcao`. Corrections are **never applied automatically** — the
output is a review list, not a corrected dataset. The script only ever opens
`ragas_ground_truth.json` in read mode.

This validates the ground truth against its own source text. It does not
query the RAG API, the orchestrator, or ChromaDB at validation time, and it
is not a retrieval-quality measurement — that is what `rag_ravluator.py`
Phases 2 and 3 do, using this ground truth as their reference.

### Recovering each question's source text

Each pair carries its batch (`lote`) and source document ids (`fontes`).
The validator groups pairs by batch and rebuilds the context from those ids
with the generator's own `texto_para_prompt()`, so it sees exactly what the
generator saw. It stops before any API call if a pair has no provenance
(a file from an older generator), if a source id is missing from the
current `corpus.json`, or if `_meta.corpus_extraido_em` differs from the
corpus's `extracted_at`: validating against a different corpus would give
meaningless verdicts.

Besides grounding, the fact-checker is told to mark as
`parcialmente_suportado` a reference that leaves out another person or
project that also answers the question, and as `nao_suportado` one that
refers to "the text", claims something is absent, or is not in English.
Suggested corrections are written in English.

### Resuming

Progress is written to `output/ragas_ground_truth_validacao.json` after every
batch. Verdicts are keyed by `(lote, question)`, so a re-run validates only
pairs without a verdict: after an interruption, or after generation added or
replaced pairs. Verdicts of pairs no longer in the ground truth are dropped.

### Usage

```bash
./scripts/run-evaluation.sh validate
./scripts/run-evaluation.sh validate -- --input tests/qa_generation/output/estrategico.json
```

Results are written next to the input, as `<input>_validacao.json` and
`<input>_sinalizados.json`.

### Outputs

- `output/ragas_ground_truth_validacao.json` — every verdict.
- `output/ragas_ground_truth_sinalizados.json` — only the
  `parcialmente_suportado` / `nao_suportado` / `erro_validacao` entries, for
  manual review.

---

## Output files

Generated files live in `corpus/` and `output/` and are gitignored, following
the same convention as `.local/raw` and `.local/enriched`. Only the source
files in this directory are versioned.

Both `generate_ground_truth.py` and `validate_ground_truth.py` make real,
billed model calls and run for several minutes. The full 508-question set
has 143 batches: validation makes one request per batch, generation one to
three (more when pairs are rejected). Run them directly in a
terminal you can interrupt.

`generate_ground_truth.py` overwrites `output/ragas_ground_truth.json` on
every run. Redirect the output path before running any test or debug
variant, and keep a backup of a generation run you are happy with before
running further experiments against it.
