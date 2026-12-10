# QA Squad Triage

Triage a new GitHub bug in seconds. 

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- Docker (runs the Qdrant vector database)
- A GitHub token — a fine-grained token with no permissions is enough for public repos
- An OpenAI-compatible LLM endpoint with three chat models and one embeddings model

## Setup

```bash
uv sync
docker compose up -d          # Qdrant on localhost:6333 (dashboard: /dashboard)
```

Create `.env`:

```
OPENAI_API_KEY=...
OPENAI_BASE_URL=...                       # your OpenAI-compatible endpoint
OPENAI_MODEL_NORMALIZE=gemini/gemini-2.5-flash
OPENAI_MODEL_CLASSIFY=gpt-4o-mini
OPENAI_MODEL_JUDGE=gemini/gemini-2.5-flash
OPENAI_EMBEDDINGS_MODEL=text-embedding-3-small
GITHUB_TOKEN=...                          
QDRANT_URL=http://localhost:6333
```

Set the repository in `qa-squad.yaml`:

```yaml
repo: owner/name
data:
  bug_filter:
    type: Bug              
  since: "2023-01-01"      
```

## Run

```bash
uv run qa-squad init          # once per repo: downloads bugs + bug form, builds the search index
uv run qa-squad serve         # web UI at http://127.0.0.1:8000
```

Or from the terminal:

```bash
uv run qa-squad triage --issue 12345   
```
