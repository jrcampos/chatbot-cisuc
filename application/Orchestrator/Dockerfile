# Dockerfile for the CISUC Orchestrator FastAPI application

FROM python:3.12-slim

WORKDIR /app

# Unbuffered stdout so [DEBUG] lines show up in `docker logs` immediately.
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Query-understanding package (repo-root query_understanding/, the named build context "qu" in
# docker-compose). Runtime code and config only; the entity linker and the entity index are
# loaded at start-up from the RAG service.
COPY --from=qu *.py /app/query_understanding/
COPY --from=qu config/ /app/query_understanding/config/

EXPOSE 8002

CMD ["uvicorn", "orchestrator:app", "--host", "0.0.0.0", "--port", "8002"]