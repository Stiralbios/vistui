#!/bin/sh
set -eu

# Apply pending Alembic migrations before the API starts serving.
alembic upgrade head

exec uvicorn backend.main:app --host 0.0.0.0 --port "${VISTUI_PORT:-8000}"
