"""Topic consolidation flags and soft delete

The topic consolidation job (plan: Phase 8) re-examines overgrown topics: `consolidated`
records that the job finished a complete pass on the topic (an update hook resets it to
false when the topic grows past the thresholds again), `consolidated_at` when that pass
finished. `deleted_at` is the soft-delete marker: split originals and merge sources are
archived, never hard-deleted.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-22

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0008"
down_revision: Union[str, Sequence[str], None] = "0007"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "topic",
        sa.Column("consolidated", sa.Boolean(), nullable=False, server_default=sa.text("false")),
    )
    op.add_column("topic", sa.Column("consolidated_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("topic", sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("topic", "deleted_at")
    op.drop_column("topic", "consolidated_at")
    op.drop_column("topic", "consolidated")
