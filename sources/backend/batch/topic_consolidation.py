"""Background job that keeps the topic corpus narrow.

The additive-only topic rule lets recurring themes grow indefinitely; this job
re-examines overgrown topics (linked-message count and body line count both strictly
above their thresholds) and trims, splits or leaves them alone. A dedicated
APScheduler job runs it independently of the main batch round so the slow split/trim
prompts never delay message consolidation. `merge_topics` is a repair tool for
explicit merge requests, outside the automatic pipeline.
"""

import dataclasses
import datetime as dt
import json
import uuid

from backend.batch.salience import score_text
from backend.batch.status import batch_status
from backend.chatgroup.models import ChatGroupDO
from backend.chatgroup.schemas import ChatGroupPrompts
from backend.database import get_async_sessionmaker
from backend.exceptions import TopicNotAllowedProblem, TopicNotFoundProblem
from backend.llm.json_content import parse_model_json
from backend.llm.prompts import DEFAULT_TOPIC_SPLIT_CHECK_CRITERIA
from backend.llm.provider import ChatError, ChoiceQuestion, Provider
from backend.message.constants import MessageRole
from backend.message.models import MessageDO
from backend.settings import AppSettings
from backend.topic.models import TopicDO, TopicMessageLinkDO
from backend.utils.embeddings import embed_text
from loguru import logger
from paradedb.sqlalchemy.vector import cosine_distance
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

# Keep the decision model loaded between the per-topic calls of a round.
KEEP_ALIVE = "10m"

# How many nearest existing topics the split check offers as candidates.
SPLIT_CHECK_CANDIDATES = 5


def body_line_count(full_text: str) -> int:
    """Number of body lines of a topic: its newline-separated lines minus the title
    line (the first one)."""
    return max(len(full_text.rstrip("\n").split("\n")) - 1, 0)


# The decision model only judges shape and coherence: it reads a head sample of the
# topic, while the exact sizes travel as numbers. A small-context decision model
# must never receive the full body.
DECISION_PREVIEW_LINES = 10


def _decision_preview(text: str) -> str:
    """Head sample of a topic for the decision model: the first DECISION_PREVIEW_LINES
    lines plus a count of the omitted ones (short texts pass through unchanged)."""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) <= DECISION_PREVIEW_LINES:
        return text
    shown = lines[:DECISION_PREVIEW_LINES]
    hidden = len(lines) - DECISION_PREVIEW_LINES
    return "\n".join(shown) + f"\n... ({hidden} more lines)"


def _thresholds() -> tuple[int, int]:
    settings = AppSettings()
    return settings.VISTUI_TOPIC_TRIM_LINK_THRESHOLD, settings.VISTUI_TOPIC_TRIM_LINE_THRESHOLD


def _eligible_topics_stmt(limit: int):
    """Select the oldest `limit` topics waiting for a consolidation pass: live, not
    yet consolidated, and with both thresholds strictly exceeded. The SQL counts
    mirror `body_line_count` and the link count of the Python side."""
    link_threshold, line_threshold = _thresholds()
    linked_count = (
        select(func.count())
        .select_from(TopicMessageLinkDO)
        .where(TopicMessageLinkDO.topic_id == TopicDO.id)
        .correlate(TopicDO)
        .scalar_subquery()
    )
    body_lines = (
        func.array_length(func.string_to_array(func.btrim(TopicDO.full_text, func.chr(10)), func.chr(10)), 1) - 1
    )
    return (
        select(TopicDO.id)
        .where(TopicDO.consolidated.is_(False))
        .where(TopicDO.deleted_at.is_(None))
        .where(linked_count > link_threshold)
        .where(body_lines > line_threshold)
        .order_by(TopicDO.created_at.asc(), TopicDO.id.asc())
        .limit(limit)
    )


async def requeue_if_overgrown(session: AsyncSession, topic: TopicDO) -> bool:
    """Update hook for the message pipelines and the topic API: a consolidated topic
    whose text update or new link made it cross the thresholds again re-enters the
    consolidation queue. Returns whether the flag was reset."""
    if topic.deleted_at is not None or not topic.consolidated:
        return False
    link_threshold, line_threshold = _thresholds()
    linked_count = await session.scalar(
        select(func.count()).select_from(TopicMessageLinkDO).where(TopicMessageLinkDO.topic_id == topic.id)
    )
    if (linked_count or 0) > link_threshold and body_line_count(topic.full_text) > line_threshold:
        logger.info(f"Topic {topic.id} grew past the consolidation thresholds again: requeued")
        topic.consolidated = False
        return True
    return False


class _SummaryResponse(BaseModel):
    """Schema of the trim and merge chat answers."""

    summary: str


class _SplitProposal(BaseModel):
    """One proposed topic of the split answer."""

    summary: str
    message_ids: list[str] = Field(default_factory=list)


async def _chat_json(provider: Provider, content: str, task: str) -> object:
    """Call the chat model without API-level JSON mode and parse the response (same
    rationale as the consolidation pipelines: some proxies echo the JSON schema back
    when json_object mode is used)."""
    raw = await provider.chat([{"role": "user", "content": content}], task=task, json_mode=False)
    try:
        return parse_model_json(raw if isinstance(raw, str) else str(raw))
    except json.JSONDecodeError as exc:
        raise ChatError(f"Invalid JSON from chat model: {exc}") from exc


def _require_summary(response: object) -> str:
    """Validate a {summary} chat answer into a non-empty summary string."""
    try:
        validated = _SummaryResponse.model_validate(response)
    except ValidationError as exc:
        raise ChatError(f"LLM summary response does not match the expected schema: {exc}") from exc
    summary = validated.summary.strip()
    if not summary:
        raise ChatError(f"LLM summary response is empty: {response}")
    return summary


def _split_proposals(response: object) -> list[_SplitProposal]:
    """Validate the split answer into a list of proposals (a bare list of topics or
    the {"topics": [...]} wrapper)."""
    if isinstance(response, dict):
        response = response.get("topics")
    if not isinstance(response, list):
        raise ChatError(f"LLM split response has no topics list: {response!r}")
    proposals = []
    for item in response:
        try:
            proposal = _SplitProposal.model_validate(item)
        except ValidationError as exc:
            raise ChatError(f"LLM split proposal does not match the expected schema: {exc}") from exc
        if not proposal.summary.strip():
            raise ChatError(f"LLM split proposal has an empty summary: {item!r}")
        proposals.append(proposal)
    return proposals


def _participant_names(chatgroup: ChatGroupDO) -> tuple[str, str]:
    """Display names of the two participants (the speaker-attribution prompt of
    Phase 6)."""
    user_name = chatgroup.config.get("user_name") or "the user"
    assistant_name = chatgroup.config.get("assistant_name") or "the assistant"
    return user_name, assistant_name


def _participant_genders(chatgroup: ChatGroupDO) -> tuple[str, str]:
    """Resolve the genders of the two participants from the chatgroup config; unset
    genders fall back to 'unspecified'."""
    user_gender = chatgroup.config.get("user_gender") or "unspecified"
    assistant_gender = chatgroup.config.get("assistant_gender") or "unspecified"
    return user_gender, assistant_gender


def _speaker_name(message: MessageDO, user_name: str, assistant_name: str) -> str:
    """Display name of the participant who sent the message."""
    return assistant_name if message.role == MessageRole.ASSISTANT else user_name


async def _link_message(session: AsyncSession, topic_id: uuid.UUID, message_id: uuid.UUID) -> None:
    """Idempotently link a message to a topic."""
    await session.execute(
        insert(TopicMessageLinkDO).values(topic_id=topic_id, message_id=message_id).on_conflict_do_nothing()
    )


class TopicConsolidationPipeline:
    """One pass over one eligible topic: decide (decision model) between split, trim
    and skip, then run the corresponding prompts. Skip marks the pass complete; trim
    rewrites the body (the only place a topic body shrinks); split creates the
    narrower topics (each checked against the nearest existing ones first), moves the
    message links to them and archives the original."""

    DECISION_TASK = "topic_consolidation_decision"
    TRIM_TASK = "topic_trim"
    SPLIT_TASK = "topic_split"
    SPLIT_CHECK_TASK = "topic_split_check"
    MERGE_TASK = "topic_merge"
    DECISION_QUESTION = "decision"
    SPLIT_CHECK_QUESTION = "match"

    @classmethod
    async def run_round(cls, provider: Provider | None = None, limit: int | None = None) -> int:
        """Process up to `limit` oldest eligible topics (default: the
        VISTUI_TOPIC_CONSOLIDATION_LIMIT setting), one topic per transaction; a failed
        topic keeps its flag and is retried by a later round. Returns the number of
        topics handled."""
        provider = provider or Provider()
        if limit is None:
            limit = AppSettings().VISTUI_TOPIC_CONSOLIDATION_LIMIT
        async with get_async_sessionmaker()() as session, session.begin():
            topic_ids = list((await session.execute(_eligible_topics_stmt(limit))).scalars().all())
        if not topic_ids:
            return 0

        handled = 0
        for topic_id in topic_ids:
            try:
                async with get_async_sessionmaker()() as session, session.begin():
                    topic = await session.get(TopicDO, topic_id)
                    if topic is None or topic.consolidated or topic.deleted_at is not None:
                        continue  # a concurrent pass already handled it
                    await cls._process_topic(session, provider, topic)
                    handled += 1
            except Exception as exc:
                batch_status.recent_failures += 1
                logger.exception(f"Topic consolidation failed for topic {topic_id}: {exc}")
        if handled:
            logger.info(f"Topic consolidation processed {handled} topic(s)")
        return handled

    @classmethod
    async def _process_topic(cls, session: AsyncSession, provider: Provider, topic: TopicDO) -> None:
        chatgroup = await session.get(ChatGroupDO, topic.chatgroup_id)
        if chatgroup is None:
            raise ValueError(f"Topic {topic.id} has no chatgroup")
        linked_messages = await cls._linked_messages(session, topic.id)
        action = await cls._decide_action(provider, chatgroup, topic, len(linked_messages))

        if action == "skip":
            cls._mark_consolidated(topic)
        elif action == "trim":
            await cls._trim_topic(provider, chatgroup, topic)
            cls._mark_consolidated(topic)
        elif action == "split":
            await cls._split_topic(session, provider, chatgroup, topic, linked_messages)
        else:
            raise ValueError(f"Unknown consolidation action: {action}")

    @classmethod
    async def _decide_action(cls, provider: Provider, chatgroup: ChatGroupDO, topic: TopicDO, linked_count: int) -> str:
        """Ask the decision model what to do with the overgrown topic: argmax of the
        probabilities, ties resolved to the conservative skip."""
        defaults = ChatGroupPrompts()
        question = ChoiceQuestion(
            instructions=chatgroup.prompts.get("topic_consolidation_decision", defaults.topic_consolidation_decision),
            criteria=chatgroup.prompts.get(
                "topic_consolidation_decision_criteria", defaults.topic_consolidation_decision_criteria
            ),
        )
        state = {
            "topic": _decision_preview(topic.full_text),
            "linked_message_count": linked_count,
            "body_line_count": body_line_count(topic.full_text),
        }
        answers = await provider.decide(
            state,
            {cls.DECISION_QUESTION: question},
            task=cls.DECISION_TASK,
            keep_alive=KEEP_ALIVE,
        )
        answer = answers[cls.DECISION_QUESTION]
        probabilities = answer.probabilities
        if not probabilities:
            raise ValueError(f"Consolidation decision answer has no probabilities: {answer}")
        best = max(probabilities.values())
        winners = [key for key, probability in probabilities.items() if probability == best]
        if len(winners) > 1:
            return "skip"  # ties are conservative
        return winners[0]

    @staticmethod
    async def _linked_messages(session: AsyncSession, topic_id: uuid.UUID) -> list[MessageDO]:
        """The topic's linked messages, oldest first."""
        stmt = (
            select(MessageDO)
            .join(TopicMessageLinkDO, TopicMessageLinkDO.message_id == MessageDO.id)
            .where(TopicMessageLinkDO.topic_id == topic_id)
            .order_by(MessageDO.created_at.asc(), MessageDO.id.asc())
        )
        res = await session.execute(stmt)
        return list(res.scalars().all())

    @classmethod
    async def _trim_topic(cls, provider: Provider, chatgroup: ChatGroupDO, topic: TopicDO) -> None:
        """Rewrite the overgrown topic with only its high-signal lines: the body
        shrinks, the derived data is recomputed synchronously, the links stay
        untouched."""
        template = chatgroup.prompts.get("topic_trim") or ChatGroupPrompts().topic_trim
        response = await _chat_json(provider, template.format(topic=topic.full_text), task=cls.TRIM_TASK)
        summary = _require_summary(response)
        topic.full_text = summary
        topic.edited_at = dt.datetime.now(dt.timezone.utc)
        topic.embedding = await embed_text(summary, provider)
        topic.salience_score = await score_text(provider, chatgroup, "topic", summary)

    @classmethod
    async def _split_topic(
        cls,
        session: AsyncSession,
        provider: Provider,
        chatgroup: ChatGroupDO,
        topic: TopicDO,
        linked_messages: list[MessageDO],
    ) -> None:
        """Split the overgrown topic into narrower topics: run the split prompt, then
        resolve each proposal against the nearest existing topics (the split check)
        before creating it or merging it into its match. Fewer than two proposals are
        a skip. Afterwards the original is archived: consolidated, soft-deleted, its
        derived data and links cleared."""
        user_name, assistant_name = _participant_names(chatgroup)
        user_gender, assistant_gender = _participant_genders(chatgroup)
        messages_text = "\n".join(
            f"- {message.id} - {_speaker_name(message, user_name, assistant_name)}: {message.full_text}"
            for message in linked_messages
        )
        template = chatgroup.prompts.get("topic_split") or ChatGroupPrompts().topic_split
        response = await _chat_json(
            provider,
            template.format(
                topic=topic.full_text,
                messages=messages_text,
                user_name=user_name,
                assistant_name=assistant_name,
                user_gender=user_gender,
                assistant_gender=assistant_gender,
            ),
            task=cls.SPLIT_TASK,
        )
        proposals = _split_proposals(response)
        if len(proposals) < 2:
            logger.info(f"Split of topic {topic.id} proposed {len(proposals)} topic(s): treated as a skip")
            cls._mark_consolidated(topic)
            return

        linked_ids = {message.id for message in linked_messages}
        messages_by_id = {message.id: message for message in linked_messages}
        assigned: set[uuid.UUID] = set()
        for proposal in proposals:
            valid_ids = cls._valid_message_ids(proposal, linked_ids)
            assigned |= set(valid_ids)
            await cls._resolve_proposal(
                session, provider, chatgroup, topic, proposal.summary, valid_ids, messages_by_id
            )
        unassigned = len(linked_ids) - len(assigned)
        if unassigned:
            logger.warning(f"Split of topic {topic.id} left {unassigned} linked message(s) unassigned")
        await cls._archive_topic(session, topic)

    @staticmethod
    def _valid_message_ids(proposal: _SplitProposal, linked_ids: set[uuid.UUID]) -> list[uuid.UUID]:
        """Filter the proposal's message ids down to existing messages linked to the
        original topic; invalid ids are dropped rather than failing the round."""
        valid: list[uuid.UUID] = []
        for raw in proposal.message_ids:
            try:
                message_id = uuid.UUID(raw)
            except (ValueError, AttributeError, TypeError):
                logger.warning(f"Split proposal dropped unparseable message id: {raw!r}")
                continue
            if message_id in linked_ids:
                valid.append(message_id)
            else:
                logger.warning(f"Split proposal dropped message id {raw}: not linked to the split topic")
        return list(dict.fromkeys(valid))  # dedupe, keep order

    @classmethod
    async def _resolve_proposal(
        cls,
        session: AsyncSession,
        provider: Provider,
        chatgroup: ChatGroupDO,
        original: TopicDO,
        summary: str,
        message_ids: list[uuid.UUID],
        messages_by_id: dict[uuid.UUID, MessageDO],
    ) -> None:
        """Resolve one split proposal: embed it, check it against the nearest existing
        topics (never the original itself), then create it as a new topic or merge it
        into the candidate the decision model picked."""
        embedding = await embed_text(summary, provider)
        candidates = await cls._nearest_topics(session, chatgroup.id, original.id, embedding)
        match = "distinct" if not candidates else await cls._check_match(provider, chatgroup, summary, candidates)

        if match == "distinct":
            start_at = min(
                (messages_by_id[message_id].created_at for message_id in message_ids),
                default=original.start_at,
            )
            new_topic = TopicDO(chatgroup_id=chatgroup.id, full_text=summary, start_at=start_at)
            new_topic.embedding = embedding
            session.add(new_topic)
            await session.flush()
            for message_id in message_ids:
                await _link_message(session, new_topic.id, message_id)
            return

        try:
            index = int(match.removeprefix("same_as_")) - 1
            candidate = candidates[index]
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Split check answer {match!r} does not match any candidate") from exc
        await cls._merge_lines_into(session, provider, candidate, summary, message_ids)

    @staticmethod
    async def _nearest_topics(
        session: AsyncSession,
        chatgroup_id: uuid.UUID,
        exclude_topic_id: uuid.UUID,
        embedding: list[float],
    ) -> list[TopicDO]:
        """The nearest live topics of the chatgroup by embedding similarity, ordered
        by distance (the split-check candidates)."""
        stmt = (
            select(TopicDO)
            .where(TopicDO.chatgroup_id == chatgroup_id)
            .where(TopicDO.deleted_at.is_(None))
            .where(TopicDO.id != exclude_topic_id)
            .where(TopicDO.embedding.isnot(None))
            .order_by(cosine_distance(TopicDO.embedding, embedding))
            .limit(SPLIT_CHECK_CANDIDATES)
        )
        res = await session.execute(stmt)
        return list(res.scalars().all())

    @classmethod
    async def _check_match(
        cls, provider: Provider, chatgroup: ChatGroupDO, summary: str, candidates: list[TopicDO]
    ) -> str:
        """Ask the decision model whether the proposed topic is the same theme as one
        of the candidates: argmax of the probabilities."""
        defaults = ChatGroupPrompts()
        template_criteria = chatgroup.prompts.get("topic_split_check_criteria", defaults.topic_split_check_criteria)
        criteria: dict[str, str] = {}
        for position in range(1, len(candidates) + 1):
            key = f"same_as_{position}"
            criteria[key] = template_criteria.get(key, DEFAULT_TOPIC_SPLIT_CHECK_CRITERIA[key])
        criteria["distinct"] = template_criteria.get("distinct", DEFAULT_TOPIC_SPLIT_CHECK_CRITERIA["distinct"])
        question = ChoiceQuestion(
            instructions=chatgroup.prompts.get("topic_split_check", defaults.topic_split_check),
            criteria=criteria,
        )
        state = {
            "proposed_topic": _decision_preview(summary),
            "candidate_topics": [_decision_preview(candidate.full_text) for candidate in candidates],
        }
        answers = await provider.decide(
            state,
            {cls.SPLIT_CHECK_QUESTION: question},
            task=cls.SPLIT_CHECK_TASK,
            keep_alive=KEEP_ALIVE,
        )
        answer = answers[cls.SPLIT_CHECK_QUESTION]
        probabilities = answer.probabilities
        if not probabilities:
            raise ValueError(f"Split check answer has no probabilities: {answer}")
        return max(probabilities, key=probabilities.get)

    @staticmethod
    async def _merge_lines_into(
        session: AsyncSession, provider: Provider, candidate: TopicDO, summary: str, message_ids: list[uuid.UUID]
    ) -> None:
        """Merge a matched proposal into the existing candidate topic: the new body
        lines are added additively (duplicates dropped, title kept), the links move to
        the candidate, and the rewrite refreshes the embedding (salience is left to
        the batch stage)."""
        existing_lines = [line for line in candidate.full_text.splitlines() if line.strip()]
        existing = {line.strip() for line in existing_lines}
        additions = [line for line in summary.splitlines()[1:] if line.strip() and line.strip() not in existing]
        if additions:
            candidate.full_text = candidate.full_text.rstrip("\n") + "\n" + "\n".join(additions)
            candidate.edited_at = dt.datetime.now(dt.timezone.utc)
            candidate.embedding = await embed_text(candidate.full_text, provider)
            candidate.salience_score = None
        for message_id in message_ids:
            await _link_message(session, candidate.id, message_id)

    @staticmethod
    def _mark_consolidated(topic: TopicDO) -> None:
        """Record a complete consolidation pass on the topic."""
        topic.consolidated = True
        topic.consolidated_at = dt.datetime.now(dt.timezone.utc)

    @classmethod
    async def _archive_topic(cls, session: AsyncSession, topic: TopicDO) -> None:
        """Retire a split original: keep the row (auditable history) but clear its
        derived data and its message links, and remove it from the live corpus."""
        cls._mark_consolidated(topic)
        topic.deleted_at = dt.datetime.now(dt.timezone.utc)
        topic.embedding = None
        topic.salience_score = None
        await session.execute(delete(TopicMessageLinkDO).where(TopicMessageLinkDO.topic_id == topic.id))


@dataclasses.dataclass
class MergedTopic:
    """Result of a merge: the merged topic's id, its text and how many distinct
    messages are linked to it."""

    merged_topic_id: uuid.UUID
    summary: str
    messages_linked: int


async def _live_topic(session: AsyncSession, topic_id: uuid.UUID) -> TopicDO:
    """Fetch a topic that is still part of the live corpus (soft-deleted topics are
    gone for every caller)."""
    topic = await session.get(TopicDO, topic_id)
    if topic is None or topic.deleted_at is not None:
        raise TopicNotFoundProblem(f"Topic {topic_id} not found")
    return topic


async def merge_topics(
    topic_a_id: uuid.UUID,
    topic_b_id: uuid.UUID,
    provider: Provider | None = None,
) -> MergedTopic:
    """Repair tool (outside the automatic pipeline): merge two topics of one chatgroup
    into a single new topic — best title, combined additive body, synchronous
    embedding, every link moved to it — then soft-delete both sources. Raises for
    unknown, soft-deleted, identical or cross-chatgroup pairs."""
    provider = provider or Provider()
    async with get_async_sessionmaker()() as session, session.begin():
        topic_a = await _live_topic(session, topic_a_id)
        topic_b = await _live_topic(session, topic_b_id)
        if topic_a.id == topic_b.id:
            raise TopicNotAllowedProblem(f"Cannot merge topic {topic_a_id} with itself")
        if topic_a.chatgroup_id != topic_b.chatgroup_id:
            raise TopicNotAllowedProblem(f"Topics {topic_a_id} and {topic_b_id} belong to different chatgroups")

        chatgroup = await session.get(ChatGroupDO, topic_a.chatgroup_id)
        if chatgroup is None:
            raise TopicNotFoundProblem(f"ChatGroup {topic_a.chatgroup_id} not found")

        template = chatgroup.prompts.get("topic_merge") or ChatGroupPrompts().topic_merge
        response = await _chat_json(
            provider,
            template.format(topic_a=topic_a.full_text, topic_b=topic_b.full_text),
            task=TopicConsolidationPipeline.MERGE_TASK,
        )
        summary = _require_summary(response)

        merged = TopicDO(
            chatgroup_id=topic_a.chatgroup_id,
            full_text=summary,
            start_at=min(topic_a.start_at, topic_b.start_at),
        )
        merged.embedding = await embed_text(summary, provider)
        session.add(merged)
        await session.flush()

        source_ids = (topic_a.id, topic_b.id)
        moved = list(
            (
                await session.execute(
                    select(TopicMessageLinkDO.message_id).where(TopicMessageLinkDO.topic_id.in_(source_ids))
                )
            )
            .scalars()
            .all()
        )
        for message_id in moved:
            await _link_message(session, merged.id, message_id)
        await session.execute(delete(TopicMessageLinkDO).where(TopicMessageLinkDO.topic_id.in_(source_ids)))

        now = dt.datetime.now(dt.timezone.utc)
        for source in (topic_a, topic_b):
            source.deleted_at = now
            source.embedding = None
            source.salience_score = None

        return MergedTopic(merged_topic_id=merged.id, summary=summary, messages_linked=len(set(moved)))
