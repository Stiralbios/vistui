# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.11.28 AS uv

FROM python:3.14-slim AS builder

COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies come from the lockfile only, before the source tree is copied, so
# source edits reuse this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

FROM python:3.14-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/sources \
    PATH=/app/.venv/bin:$PATH \
    HOME=/tmp \
    VISTUI_SETTINGS_FILE=/config/settings.yaml

WORKDIR /app

RUN groupadd --gid 10001 vistui \
    && useradd --uid 10001 --gid vistui --no-create-home --home-dir /tmp --shell /usr/sbin/nologin vistui

COPY --from=builder --chown=vistui:vistui /app/.venv /app/.venv
COPY --chown=vistui:vistui sources ./sources
COPY --chown=vistui:vistui alembic.ini ./
COPY --chown=vistui:vistui migrations ./migrations
COPY --chown=vistui:vistui deployments/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN chmod +x /usr/local/bin/docker-entrypoint.sh

USER vistui

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
