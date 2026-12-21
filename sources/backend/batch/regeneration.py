"""Rebuild memory that lost a source message.

Deleting a message marks every event, topic and fact it supported stale (see
backend.batch.staleness). This stage rebuilds each stale object from the messages that
remain: an event and a topic from all their remaining linked messages, a fact from its
most recent ones — a fact states the current truth, so the latest evidence is what
matters. An object whose last supporting message is gone is removed. The rebuild runs
in the object's own transaction: a failure keeps the stale marker and later rounds
retry it for free.
"""

import datetime as dt
import uuid

from backend.batch.participants import participant_names, speaker_label
from backend.batch.pipelines import EventPipeline, _chat_json_plain
from backend.batch.queries import BatchQueries
from backend.chat.models import ChatDO
from backend.chatgroup.models import ChatGroupDO
from backend.chatgroup.schemas import ChatGroupPrompts
from backend.database import get_async_sessionmaker
from backend.event.models import EventDO
from backend.fact.models import FactDO
from backend.llm import Provider
from backend.message.models import MessageDO
from backend.topic.models import TopicDO
from backend.utils.embeddings import embed_object
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

# A fact is rebuilt from its most recent supporting messages: the current state only.
FACT_MESSAGE_LIMIT = 3


class MemoryRegenerationPipeline:
    """Rebuild the stale events, topics and facts left behind by message deletions."""

    @classmethod
    async def run_round(cls, provider: Provider | None = None, limit: int = 5) -> int:
        """Rebuild up to `limit` stale objects of each kind: events, then topics, then
        facts. Each object is handled in its own transaction; a failure is logged and
        the object stays stale for the next round. Returns the number of objects
        rebuilt or removed."""
        provider = provider or Provider()
        handled = 0
        for model, rebuild in (
            (EventDO, cls._rebuild_event),
            (TopicDO, cls._rebuild_topic),
            (FactDO, cls._rebuild_fact),
        ):
            async with get_async_sessionmaker()() as session, session.begin():
                object_ids = await BatchQueries.get_stale_memory_ids(session, model, limit)
            for object_id in object_ids:
                try:
                    handled += await rebuild(provider, object_id)
                except Exception as exc:
                    logger.exception(f"Regeneration failed for {model.__tablename__} {object_id}: {exc}")
        if handled:
            logger.info(f"Memory regeneration rebuilt or removed {handled} object(s)")
        return handled

    @classmethod
    async def _rebuild_event(cls, provider: Provider, event_id: uuid.UUID) -> int:
        """Rebuild an event summary from all its remaining messages, or remove the
        event when its last supporting message is gone."""
        async with get_async_sessionmaker()() as session, session.begin():
            event = await session.get(EventDO, event_id)
            if event is None or event.stale_at is None:
                return 0
            members = await BatchQueries.get_event_messages(session, event_id)
            if not members:
                await session.delete(event)
                return 1
            chatgroup = await _chatgroup_for_chat(session, event.chat_id)
            await EventPipeline._rewrite_event(session, provider, chatgroup, event, members)
            event.stale_at = None
            return 1

    @classmethod
    async def _rebuild_topic(cls, provider: Provider, topic_id: uuid.UUID) -> int:
        """Rebuild a topic from all its remaining linked messages, or remove it when
        its last supporting message is gone (or nothing in the topic remains
        supported)."""
        async with get_async_sessionmaker()() as session, session.begin():
            topic = await session.get(TopicDO, topic_id)
            if topic is None or topic.stale_at is None or topic.deleted_at is not None:
                return 0
            members = await BatchQueries.get_topic_messages(session, topic_id)
            if not members:
                await session.delete(topic)
                return 1
            chatgroup = await session.get(ChatGroupDO, topic.chatgroup_id)
            assert chatgroup is not None
            text = await cls._rebuild_topic_text(provider, chatgroup, topic, members)
            if not text:
                await session.delete(topic)
                return 1
            topic.full_text = text
            topic.edited_at = dt.datetime.now(dt.timezone.utc)
            await embed_object(topic, provider)
            topic.salience_score = None
            topic.stale_at = None
            return 1

    @classmethod
    async def _rebuild_fact(cls, provider: Provider, fact_id: uuid.UUID) -> int:
        """Rebuild a fact from its most recent remaining messages; the model may drop
        the fact when the remaining messages no longer support it."""
        async with get_async_sessionmaker()() as session, session.begin():
            fact = await session.get(FactDO, fact_id)
            if fact is None or fact.stale_at is None:
                return 0
            members = await BatchQueries.get_recent_fact_messages(session, fact_id, FACT_MESSAGE_LIMIT)
            if not members:
                await session.delete(fact)
                return 1
            chatgroup = await session.get(ChatGroupDO, fact.chatgroup_id)
            assert chatgroup is not None
            text = await cls._rebuild_fact_text(provider, chatgroup, fact, members)
            if not text:
                await session.delete(fact)
                return 1
            fact.full_text = text
            fact.edited_at = dt.datetime.now(dt.timezone.utc)
            await embed_object(fact, provider)
            fact.salience_score = None
            fact.stale_at = None
            return 1

    @staticmethod
    async def _rebuild_topic_text(
        provider: Provider,
        chatgroup: ChatGroupDO,
        topic: TopicDO,
        members: list[MessageDO],
    ) -> str:
        """Ask the chat model for the topic text supported by the remaining messages;
        an empty answer drops the topic."""
        template = chatgroup.prompts.get("topic_rebuild") or ChatGroupPrompts().topic_rebuild
        user_name, assistant_name = participant_names(chatgroup)
        response = await _chat_json_plain(
            provider,
            [
                {
                    "role": "user",
                    "content": template.format(
                        topic=topic.full_text,
                        messages=_format_messages(members, user_name, assistant_name),
                        user_name=user_name,
                        assistant_name=assistant_name,
                    ),
                }
            ],
            task="topic_rebuild",
        )
        return _summary_text(response, "topic_rebuild")

    @staticmethod
    async def _rebuild_fact_text(
        provider: Provider,
        chatgroup: ChatGroupDO,
        fact: FactDO,
        members: list[MessageDO],
    ) -> str:
        """Ask the chat model for the fact text supported by the most recent remaining
        messages; a delete action (or an empty summary) drops the fact."""
        template = chatgroup.prompts.get("fact_rebuild") or ChatGroupPrompts().fact_rebuild
        user_name, assistant_name = participant_names(chatgroup)
        response = await _chat_json_plain(
            provider,
            [
                {
                    "role": "user",
                    "content": template.format(
                        fact=fact.full_text,
                        messages=_format_messages(members, user_name, assistant_name),
                        user_name=user_name,
                        assistant_name=assistant_name,
                    ),
                }
            ],
            task="fact_rebuild",
        )
        if not isinstance(response, dict):
            raise ValueError(f"fact_rebuild response is not an object: {response}")
        action = str(response.get("action", "")).lower()
        if action == "delete":
            return ""
        if action != "update":
            raise ValueError(f"fact_rebuild response has an unknown action: {response}")
        return _summary_text(response, "fact_rebuild")


def _summary_text(response: object, task: str) -> str:
    """Extract the summary string from a rebuild response; a missing summary is a
    failure, an empty one means the object is dropped."""
    summary = response.get("summary") if isinstance(response, dict) else None
    if not isinstance(summary, str):
        raise ValueError(f"{task} response has no summary: {response}")
    return summary.strip()


def _format_messages(messages: list[MessageDO], user_name: str, assistant_name: str) -> str:
    """Render messages as speaker-attributed lines, in the given order."""
    return "\n".join(
        f"- {speaker_label(message, user_name, assistant_name)}: {message.full_text}" for message in messages
    )


async def _chatgroup_for_chat(session: AsyncSession, chat_id: uuid.UUID) -> ChatGroupDO:
    """Load the chatgroup owning a chat (its prompts drive the rebuild)."""
    chat = await session.get(ChatDO, chat_id)
    assert chat is not None
    chatgroup = await session.get(ChatGroupDO, chat.chatgroup_id)
    assert chatgroup is not None
    return chatgroup
