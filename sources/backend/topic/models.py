import datetime as dt
import uuid

from backend.database import Base
from paradedb.sqlalchemy.indexing import ParadeDBField
from paradedb.sqlalchemy.vector import Vector
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Text, false, func
from sqlalchemy.orm import Mapped, mapped_column


class TopicDO(Base):
    __tablename__ = "topic"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    chatgroup_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("chatgroup.id", ondelete="CASCADE"), nullable=False)
    full_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(768), nullable=True)
    start_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    edited_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    salience_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # The consolidation job finished a complete pass on this topic; an update hook
    # resets it to false when the topic grows past the thresholds again.
    consolidated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())
    consolidated_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Soft-delete marker: split originals and merge sources are archived, never removed.
    deleted_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    # Set when a source message was deleted: the batch regeneration stage rebuilds
    # the text from the remaining messages, or removes the object when none remain.
    stale_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), onupdate=func.now())


# BM25 full-text index over the raw text (ParadeDB pg_search). It is appended after the
# class because ParadeDBField needs the mapped Table columns, not the class attributes.
# The key_field value is embedded in quotes because sqlalchemy-paradedb re-renders WITH
# options verbatim.
TopicDO.__table__.append_constraint(
    Index(
        "topic_bm25_idx",
        ParadeDBField(TopicDO.__table__.c.id),
        ParadeDBField(TopicDO.__table__.c.full_text),
        ParadeDBField(TopicDO.__table__.c.chatgroup_id),
        postgresql_using="bm25",
        postgresql_with={"key_field": "'id'"},
    )
)


class TopicMessageLinkDO(Base):
    __tablename__ = "topic_message_links"

    topic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("topic.id", ondelete="CASCADE"), primary_key=True)
    message_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("message.id", ondelete="CASCADE"), primary_key=True)
