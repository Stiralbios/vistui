"""Add the stale marker to events, topics and facts

A memory object is stale when one of the messages it was derived from is deleted: its
text still mentions the removed message, so the batch regeneration stage rebuilds it
from the messages that remain (or removes the object when none remain). Stale objects
are hidden from search, candidate pools and salience until then.

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-21

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011"
down_revision: Union[str, Sequence[str], None] = "0010"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLES = ("event", "topic", "fact")


def upgrade() -> None:
    """Upgrade schema."""
    for table in TABLES:
        op.add_column(table, sa.Column("stale_at", sa.DateTime(timezone=True), nullable=True))
        op.create_index(
            f"{table}_stale_at_idx",
            table,
            ["stale_at"],
            postgresql_where=sa.text("stale_at IS NOT NULL"),
        )


def downgrade() -> None:
    """Downgrade schema."""
    for table in TABLES:
        op.drop_index(f"{table}_stale_at_idx", table_name=table)
        op.drop_column(table, "stale_at")
