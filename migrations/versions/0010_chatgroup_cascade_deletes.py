"""Cascade chatgroup deletion through chats, messages, memory and links

Deleting a ChatGroup removes everything it owns at the database level: its Chats,
their Messages, the ChatGroup's Events, Topics and Facts, and every link row that
joins memory to messages. The application issues a single DELETE on the ChatGroup and
PostgreSQL cascades the rest.

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-21

"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0010"
down_revision: Union[str, Sequence[str], None] = "0009"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# (table, constraint, local columns, referenced table, referenced columns)
FOREIGN_KEYS = (
    ("chat", "chat_chatgroup_id_fkey", ["chatgroup_id"], "chatgroup", ["id"]),
    ("message", "message_chat_id_fkey", ["chat_id"], "chat", ["id"]),
    ("event", "event_chat_id_fkey", ["chat_id"], "chat", ["id"]),
    ("topic", "topic_chatgroup_id_fkey", ["chatgroup_id"], "chatgroup", ["id"]),
    ("fact", "fact_chatgroup_id_fkey", ["chatgroup_id"], "chatgroup", ["id"]),
    (
        "event_message_links",
        "event_message_links_event_id_fkey",
        ["event_id"],
        "event",
        ["id"],
    ),
    (
        "event_message_links",
        "event_message_links_message_id_fkey",
        ["message_id"],
        "message",
        ["id"],
    ),
    (
        "topic_message_links",
        "topic_message_links_topic_id_fkey",
        ["topic_id"],
        "topic",
        ["id"],
    ),
    (
        "topic_message_links",
        "topic_message_links_message_id_fkey",
        ["message_id"],
        "message",
        ["id"],
    ),
    (
        "fact_message_links",
        "fact_message_links_fact_id_fkey",
        ["fact_id"],
        "fact",
        ["id"],
    ),
    (
        "fact_message_links",
        "fact_message_links_message_id_fkey",
        ["message_id"],
        "message",
        ["id"],
    ),
)


def _recreate_foreign_keys(ondelete: str | None) -> None:
    for table, constraint, local_columns, referent_table, referent_columns in FOREIGN_KEYS:
        op.drop_constraint(constraint, table, type_="foreignkey")
        op.create_foreign_key(
            constraint,
            table,
            referent_table,
            local_columns,
            referent_columns,
            ondelete=ondelete,
        )


def upgrade() -> None:
    """Upgrade schema."""
    _recreate_foreign_keys("CASCADE")


def downgrade() -> None:
    """Downgrade schema."""
    _recreate_foreign_keys(None)
