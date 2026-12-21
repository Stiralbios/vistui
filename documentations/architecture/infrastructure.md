# Vistui Infrastructure Specification

## Purpose

This document describes the infrastructure required to run Vistui as a self-hosted application. It is designed for individuals, not enterprises, and prioritizes simplicity and low operational overhead.

## Scope

- Single-instance deployment.
- Postgres database with `pgvector` and BM25 support.
- FastAPI application process with embedded batch worker.
- Development environment managed via `uv`, `devbox`, `direnv`, `docker`, and `justfile`.

## Architecture overview

```mermaid
flowchart LR
    subgraph External
        FE[Chatbot frontend / extension]
    end

    subgraph Vistui
        APP[Vistui FastAPI app]
        BS[APScheduler worker]
    end

    subgraph Storage
        PG[(Postgres + pgvector + pg_search)]
    end

    subgraph Providers
        LLM[OpenAI-compatible LLM API]
        EMB[OpenAI-compatible embedding API]
    end

    FE -->|save message / retrieve memory| APP
    APP -->|read/write| PG
    BS -->|read/write| PG
    APP -->|embeddings| EMB
    APP -->|completions| LLM
    BS -->|completions| LLM
    BS -->|embeddings| EMB
```

Vistui runs as a single Python process. APScheduler is embedded in the same process and uses Postgres as its job store. The database is the only stateful component.

## Components

| Component | Technology | Purpose | Notes |
|-----------|------------|---------|-------|
| Application | Python 3.14, FastAPI, Pydantic, SQLAlchemy | REST API and business logic | Includes embedded APScheduler worker. |
| Batch worker | APScheduler with SQLAlchemyJobStore | Runs embedding, salience, and consolidation jobs | Single worker, graceful stop. |
| Database | Postgres 18 with `pgvector` and `pg_search` | Persistence, vector search, BM25 | ParadeDB image recommended. |
| ORM | SQLAlchemy + Alembic | Schema management and migrations | |
| Testing | pytest, polyfactory, mutmut | Unit, integration, mutation testing | |
| LLM adapter | LangChain or thin OpenAI SDK wrapper | Embeddings and completions | TBD in implementation. |
| Dev environment | uv, devbox, direnv, docker, justfile | Reproducible local setup | |

## Networking

- The FastAPI app listens on a configurable host/port (default `0.0.0.0:8000`).
- Postgres is accessed via a standard `postgresql://` connection string from environment variable `VISTUI_DATABASE_URL`.
- LLM, decisions models and embedding providers are accessed over HTTP/HTTPS using URLs defined in `settings.yaml`.
- No ingress, load balancer, or service mesh is required for single-instance deployment.

## Identity & security

- No built-in authentication in the first version. The API is assumed to run on a trusted local network or behind the user's own reverse proxy / SSO.
- Provider API keys are stored in environment variables, not in the database.
- The configurable ranking formula is evaluated with `asteval` to limit unsafe operations.
- Postgres credentials are passed via the `VISTUI_DATABASE_URL` environment variable.

## Data & storage

### Postgres extensions

| Extension | Purpose |
|-----------|---------|
| `pgvector` | Vector storage and similarity search. |
| `pg_search` (ParadeDB) | BM25 full-text search. |

### Database objects

- Tables for `users`, `chatgroups`, `chats`, `messages`, `events`, `topics`, `facts`, and join tables.
- `tsvector` columns for BM25 search on memory objects.
- `vector` columns for embedding search.
- Indexes:
  - GIN on `search_vector` columns.
  - IVFFlat or HNSW on `embedding` columns.
  - B-tree on foreign keys and processing state fields.

### Backups

- Self-hoster is responsible for Postgres backups.
- Documented recommendation: daily `pg_dump` or continuous WAL archiving.

## Observability

- Application logs to stdout/stderr in structured JSON format.
- Health check endpoint: `GET /health`.
- Batch status endpoint: `GET /admin/batch/status`.
- No metrics server or tracing in the first version; can be added later.

## Operational concerns

### Scaling

- Horizontal scaling is not a goal for the first version.
- Vertical scaling: increase CPU/memory for the API container and provision a larger Postgres instance.
- If future versions need horizontal scaling, replace embedded APScheduler with a standalone worker queue (e.g., Celery, RQ, arq) backed by Redis or Postgres.

### Failover

- Single-instance deployment; no automatic failover.
- Database backups are the primary recovery mechanism.

### Disaster recovery

- Restore from Postgres backup.
- Recompute missing embeddings if necessary (loss of only the most recent in-flight work is expected).

### Cost controls

- Serial batch worker limits concurrent LLM spend.
- Configurable processing timeout prevents runaway jobs.
- Retrieval only calls the LLM for memory-ratio generation when requested.

## Deployment

### Docker Compose (recommended for self-hosters)

`deployments/docker-compose.prod.yml` runs the API next to ParadeDB (PostgreSQL with
`pg_search` and `pgvector`). The supporting files:

- `deployments/Dockerfile` builds the image from `uv.lock` (`uv sync --frozen`), ships
  only runtime dependencies, and runs as a non-root user.
- `deployments/docker-entrypoint.sh` applies Alembic migrations, then serves
  `uvicorn backend.main:app` on port 8000.
- `deployments/.env.example` lists the secrets (`POSTGRES_PASSWORD`, `JWT_SECRET_KEY`,
  `DEFAULT_EMAIL`, `DEFAULT_PASSWORD`) and the provider API keys referenced by
  `settings.yaml`; `docker compose` reads the copied file automatically.
- `settings.yaml` is mounted read-only at `/config/settings.yaml`. Without it the app
  falls back to the legacy `VISTUI_LLM_*` environment variables.

The database URL uses the async driver: `postgresql+psycopg_async://…`.

```sh
cp deployments/.env.example deployments/.env    # fill in the secrets
docker compose -f deployments/docker-compose.prod.yml up -d --build
```

### Migrations

- Managed with Alembic.
- The container entrypoint runs `alembic upgrade head` on every start, so a restart
  only applies pending revisions.

## Development environment

| Tool | Purpose |
|------|---------|
| `uv` | Python dependency management and virtual environment. |
| `devbox` | Declarative development shell (Nix-based). |
| `direnv` | Auto-activate dev environment on entering the project. |
| `docker` | Local Postgres and full-stack testing. |
| `justfile` | Common tasks: `just test`, `just run`, `just migrate`, `just lint`. |

## Risks & dependencies

| Dependency | Risk | Mitigation |
|------------|------|------------|
| ParadeDB `pg_search` | Adds operational complexity compared to plain Postgres. | Provide a pre-built Docker Compose file using the ParadeDB image. |
| APScheduler in-process | Blocks horizontal scaling. | Acceptable for v1; worker abstraction can be swapped later. |
| OpenAI-compatible providers | Provider-specific quirks (timeouts, JSON modes). | Provider adapter handles retries and normalization. |
| Single-instance deployment | No high availability. | Documented as a self-hosted limitation. |

## Rollout plan

1. **Local development:** Docker Compose with ParadeDB image and seed data.
2. **CI pipeline:** pytest + mutmut in GitHub Actions or similar.
3. **Packaging:** Docker image published to a registry.
4. **Documentation:** self-hosting guide with `settings.yaml` template and environment variable reference.

## Open questions

- Should we provide a pure-Postgres fallback without `pg_search` for users who cannot install extensions?
- Should the application support running the API and batch worker as separate processes for heavier deployments?

## Changelog

- 2026-07-11: Initial infrastructure specification derived from `startingpoint.md` and discussion.
- 2026-07-11: Applied feedback: frontend terminology, batch worker now includes embedding/salience jobs.
- 2026-12-21: Production Docker image and compose example (`deployments/Dockerfile`,
  `deployments/docker-compose.prod.yml`); migrations run from the container entrypoint.
