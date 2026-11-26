#!/usr/bin/env bash
set -euo pipefail

set -a
source config/chatbot-common.env
source config/preprocessing.env
set +a

# if local, source envs; otherwise they come from CI
if [[ -f secrets/preprocessing.env ]]; then
  set -a
  source secrets/chatbot-common.env
  source secrets/preprocessing.env
  set +a
fi

docker compose \
    -f preprocessing/docker-compose.yaml \
    exec \
    -e LLM_PROVIDER \
    -e OLLAMA_URL \
    -e OPENAI_API_KEY \
    -e ENHANCEMENT_MODEL \
    -e ENHANCEMENT_MAX_WORKERS \
    preprocessing \
    python -m preprocessing.enhancement.enhancement "$@"

# Structured entity index (ids, relations, years) read by the embeddings stage and the orchestrator.
docker compose \
    -f preprocessing/docker-compose.yaml \
    exec \
    preprocessing \
    python -m preprocessing.structured.entity_index \
    --raw /workspace/raw \
    --out /workspace/enriched/entity_index.json
