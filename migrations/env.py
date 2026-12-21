import asyncio
from logging.config import fileConfig

from alembic import context
from backend.auth import models as auth_models  # noqa: F401
from backend.chat import models as chat_models  # noqa: F401
from backend.chatgroup import models as chatgroup_models  # noqa: F401
from backend.database import Base
from backend.event import models as event_models  # noqa: F401
from backend.fact import models as fact_models  # noqa: F401
from backend.message import models as message_models  # noqa: F401
from backend.settings import AppSettings
from backend.topic import models as topic_models  # noqa: F401
from backend.user import models as user_models  # noqa: F401
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import create_async_engine

# Importing the model modules registers every table on the metadata; without them the
# comparison would see an empty schema and propose dropping every table.

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# add your model's MetaData object here for 'autogenerate' support
target_metadata = Base.metadata


def include_name(name, type_, parent_names) -> bool:
    """Skip the tables the application does not manage (batch scheduler, PostGIS):
    they are not part of the schema and must never be dropped by a migration."""
    if type_ == "table":
        return name in target_metadata.tables
    if type_ == "index" and parent_names.get("table_name") not in target_metadata.tables:
        return False
    return True


def get_url():
    return AppSettings().VISTUI_DATABASE_URL.get_secret_value()


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_name=include_name,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    connectable = create_async_engine(
        get_url(),
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def do_run_migrations(connection):
    context.configure(connection=connection, target_metadata=target_metadata, include_name=include_name)

    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
