"""Stale markers for memory derived from messages.

Deleting a message invalidates every event, topic and fact it supported: their text
was built from the message, so it may mention content that no longer exists. The
deletion transaction marks those objects stale; the batch regeneration stage rebuilds
them from the remaining messages and clears the marker. Stale objects are excluded
from search, candidate pools and salience until then.
"""

import datetime as dt
import uuid
from typing import Any

from backend.event.models import EventDO, EventMessageLinkDO
from backend.fact.models import FactDO, FactMessageLinkDO
from backend.topic.models import TopicDO, TopicMessageLinkDO
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

# (memory model, link model, link column naming the memory object)
_LINKS: tuple[tuple[Any, Any, str], ...] = (
    (EventDO, EventMessageLinkDO, "event_id"),
    (TopicDO, TopicMessageLinkDO, "topic_id"),
    (FactDO, FactMessageLinkDO, "fact_id"),
)


async def mark_linked_memory_stale(session: AsyncSession, message_id: uuid.UUID) -> bool:
    """Mark every memory object linked to the message as stale.

    Must run before the message is deleted: the link rows disappear with it in the
    same transaction. An object already stale keeps its first marker, so the oldest
    staleness keeps its place in the regeneration queue. Returns whether the message
    had any linked memory at all.
    """
    now = dt.datetime.now(dt.timezone.utc)
    linked = False
    for model, link_model, link_column in _LINKS:
        linked_count = await session.scalar(
            select(func.count()).select_from(link_model).where(link_model.message_id == message_id)
        )
        if linked_count:
            linked = True
        links = select(getattr(link_model, link_column)).where(link_model.message_id == message_id)
        await session.execute(
            update(model).where(model.id.in_(links)).where(model.stale_at.is_(None)).values(stale_at=now)
        )
    return linked
