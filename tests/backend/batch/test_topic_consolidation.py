"""Tests for the topic consolidation job: trim/split/skip decisions, the split check,
the merge repair tool, the requeue update hook, and the scheduler/status integration."""

import contextlib
import datetime as dt
import json
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from backend.batch import batch_status
from backend.batch.pipelines import TopicPipeline
from backend.batch.queries import BatchQueries
from backend.batch.scheduler import get_scheduler, start_scheduler, stop_scheduler
from backend.batch.topic_consolidation import TopicConsolidationPipeline, _decision_preview
from backend.chatgroup.models import ChatGroupDO
from backend.chatgroup.schemas import ChatGroupConfig, ChatGroupPrompts
from backend.database import get_async_sessionmaker
from backend.llm import Provider
from backend.llm import prompts as prompt_constants
from backend.llm.provider import ChoiceQuestion, DecisionAnswer
from backend.message.constants import MessageRole, ProcessingStatus
from backend.message.models import MessageDO
from backend.settings import AppSettings
from backend.topic.models import TopicDO, TopicMessageLinkDO
from backend.topic.stores import TopicStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from sqlalchemy import select


def _text_vector(text: str) -> list[float]:
    """Deterministic content-based vector: one-hot at a position derived from the text,
    so nearest-topic ordering is meaningful under the fake embeddings."""
    vector = [0.0] * 768
    vector[sum(text.encode()) % 768] = 1.0
    return vector


def _fake_embeddings():
    class FakeEmbeddings(OpenAIEmbeddings):
        def __init__(self, **kwargs):
            pass

        async def aembed_documents(
            self, texts: list[str], chunk_size: int | None = None, **kwargs: Any
        ) -> list[list[float]]:
            return [_text_vector(text) for text in texts]

        async def aembed_query(self, text: str, **kwargs: Any) -> list[float]:
            return _text_vector(text)

    return FakeEmbeddings


def _fake_chat_model(contents: list[str], calls: list[dict] | None = None):
    """Return a LangChain ChatOpenAI whose ainvoke answers pop the next content from
    `contents` (in call order), optionally recording each call."""

    class FakeChatModel(ChatOpenAI):
        def __init__(self, **kwargs):
            pass

        def bind(self, **kwargs):
            return self

        async def ainvoke(self, input: Any, config: Any = None, *, stop: Any = None, **kwargs: Any) -> Any:
            content = contents.pop(0) if contents else "{}"
            if calls is not None:
                prompt = " ".join(getattr(m, "content", str(m)) for m in input)
                calls.append({"prompt": prompt, "content": content})
            return SimpleNamespace(content=content)

    return FakeChatModel


def _fake_decide(choices_by_task: dict[str | None, str], calls: list[dict] | None = None):
    """Return an async Provider.decide replacement answering choice questions by task
    name (probability 1.0 on the chosen key) and score questions with rubric score 2,
    optionally recording each call's arguments."""

    async def decide(self, state, questions, task=None, keep_alive=None):
        if calls is not None:
            calls.append({"state": state, "questions": questions, "task": task, "keep_alive": keep_alive})
        answers = {}
        for name, question in questions.items():
            if isinstance(question, ChoiceQuestion):
                choice = choices_by_task.get(task)
                if choice is None or choice not in question.criteria:
                    raise AssertionError(f"unexpected choice question for task {task}: {list(question.criteria)}")
                probabilities = {key: 0.0 for key in question.criteria}
                probabilities[choice] = 1.0
                answers[name] = DecisionAnswer(type="choice", choice=choice, probabilities=probabilities)
            else:
                answers[name] = DecisionAnswer(type="score", score=2.0)
        return answers

    return decide


def _llm_patches(
    chat_contents: list[str],
    choices_by_task: dict[str | None, str],
    chat_calls: list[dict] | None = None,
    decide_calls: list[dict] | None = None,
):
    """Combined patcher for the fake provider: content-based embeddings, ordered chat
    answers, and task-routed decision answers."""
    stack = contextlib.ExitStack()
    stack.enter_context(patch("backend.llm.provider.OpenAIEmbeddings", _fake_embeddings()))
    stack.enter_context(patch("backend.llm.provider.ChatOpenAI", _fake_chat_model(chat_contents, calls=chat_calls)))
    stack.enter_context(patch.object(Provider, "decide", _fake_decide(choices_by_task, calls=decide_calls)))
    return stack


async def _make_test_chat(session, prompts: dict | None = None, config: dict | None = None):
    """Create a test chatgroup + chat (no protected window, salience on by default)."""
    from backend.chat.models import ChatDO
    from backend.user.models import UserDO

    user = await session.scalar(select(UserDO).where(UserDO.email == "test@example.com"))
    assert user is not None
    config_data = ChatGroupConfig().model_dump()
    config_data["protected_message_count"] = 0
    if config:
        config_data.update(config)
    prompts_data = ChatGroupPrompts().model_dump()
    if prompts:
        prompts_data.update(prompts)
    chatgroup = ChatGroupDO(
        id=uuid.uuid4(),
        user_id=user.id,
        name="Test ChatGroup",
        config=config_data,
        prompts=prompts_data,
        ranking_formula="default",
    )
    session.add(chatgroup)
    await session.flush()
    chat = ChatDO(id=uuid.uuid4(), chatgroup_id=chatgroup.id, name="Test Chat")
    session.add(chat)
    await session.flush()
    return chatgroup, chat


async def _done_state() -> dict:
    return {
        "event": ProcessingStatus.DONE,
        "topic": ProcessingStatus.DONE,
        "fact": ProcessingStatus.DONE,
        "last_failure_at": None,
        "retry_count": 0,
    }


async def _add_message(session, chat_id, full_text, created_at=None, state=None):
    """Insert one message outside every queue (done flags, salience already scored):
    test messages here only serve as topic links."""
    written_at = created_at or dt.datetime.now(dt.timezone.utc)
    message = MessageDO(
        id=uuid.uuid4(),
        chat_id=chat_id,
        full_text=full_text,
        role=MessageRole.USER,
        embedding=[0.0] * 768,
        salience_score=0.5,
        created_at=written_at,
        edited_at=written_at,
        processing_state=state or await _done_state(),
    )
    session.add(message)
    await session.flush()
    return message


async def _make_topic(
    session,
    chatgroup,
    chat,
    *,
    title="Overgrown topic",
    links=26,
    body_lines=26,
    consolidated=False,
    deleted=False,
    embedding=None,
    created_at=None,
    salience_score=0.5,
):
    """Insert one topic with `links` linked messages and a `body_lines`-line body.
    Defaults sit just above both eligibility thresholds (strictly greater than 20/25)."""
    now = created_at or dt.datetime.now(dt.timezone.utc)
    topic = TopicDO(
        id=uuid.uuid4(),
        chatgroup_id=chatgroup.id,
        full_text=f"{title}:\n" + "\n".join(f"- {title} body line {i}" for i in range(1, body_lines + 1)),
        start_at=now,
        edited_at=now,
        embedding=embedding if embedding is not None else [0.0] * 768,
        salience_score=salience_score,
        consolidated=consolidated,
        deleted_at=now if deleted else None,
        created_at=now,
    )
    session.add(topic)
    await session.flush()
    messages = []
    for i in range(links):
        message = await _add_message(session, chat.id, f"{title} source {i}", created_at=now + dt.timedelta(seconds=i))
        session.add(TopicMessageLinkDO(topic_id=topic.id, message_id=message.id))
        messages.append(message)
    await session.flush()
    return topic, messages


async def _linked_message_ids(session, topic_id) -> set[uuid.UUID]:
    links = list(
        (await session.execute(select(TopicMessageLinkDO).where(TopicMessageLinkDO.topic_id == topic_id)))
        .scalars()
        .all()
    )
    return {link.message_id for link in links}


def _split_content(proposals: list[dict]) -> str:
    return json.dumps({"topics": proposals})


def test_consolidation_settings_defaults():
    """The consolidation thresholds and scheduling knobs exist with the plan's defaults."""
    settings = AppSettings()
    assert settings.VISTUI_TOPIC_TRIM_LINK_THRESHOLD == 25
    assert settings.VISTUI_TOPIC_TRIM_LINE_THRESHOLD == 20
    assert settings.VISTUI_TOPIC_CONSOLIDATION_LIMIT == 5
    assert settings.VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS == 60


async def test_round_selects_oldest_eligible_topic(monkeypatch):
    """Eligibility needs both thresholds crossed (strictly greater), consolidated FALSE
    and no soft delete; the oldest eligible topic is processed first."""
    monkeypatch.setenv("VISTUI_TOPIC_CONSOLIDATION_LIMIT", "1")
    decide_calls: list[dict] = []
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        base = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        # Newer eligible topic: skipped this round (limit 1, oldest first).
        await _make_topic(session, chatgroup, chat, title="Newer eligible", created_at=base + dt.timedelta(hours=2))
        # Already consolidated: never eligible again until an update requeues it.
        await _make_topic(
            session, chatgroup, chat, title="Consolidated", consolidated=True, created_at=base + dt.timedelta(hours=1)
        )
        # Below the line threshold (exactly 20 body lines): not eligible.
        await _make_topic(session, chatgroup, chat, title="Too few lines", body_lines=20, links=26)
        # Below the link threshold (exactly 20 links): not eligible.
        await _make_topic(session, chatgroup, chat, title="Too few links", links=20)
        # Soft-deleted: not part of the corpus anymore.
        await _make_topic(session, chatgroup, chat, title="Deleted", deleted=True)
        oldest, _ = await _make_topic(session, chatgroup, chat, title="Oldest eligible", created_at=base)

    with (
        patch("backend.llm.provider.OpenAIEmbeddings", _fake_embeddings()),
        patch.object(Provider, "decide", _fake_decide({"topic_consolidation_decision": "skip"}, calls=decide_calls)),
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    assert len(decide_calls) == 1
    assert "Oldest eligible" in decide_calls[0]["state"]["topic"]

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, oldest.id)
        assert refreshed is not None
        assert refreshed.consolidated is True
        others = list(
            (await session.execute(select(TopicDO).where(TopicDO.id != oldest.id, TopicDO.deleted_at.is_(None))))
            .scalars()
            .all()
        )
        untouched = {
            topic.full_text.split("\n")[0]: topic.consolidated
            for topic in others
            if not topic.full_text.startswith("Consolidated")
        }
        assert set(untouched.values()) == {False}


async def test_decision_payload_and_skip_action():
    """The decision call carries the topic text, the linked-message count and the body
    line count as its state, and the chatgroup's instructions/criteria; skip marks the
    topic consolidated without touching anything else."""
    decide_calls: list[dict] = []
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(
            session,
            prompts={
                "topic_consolidation_decision": "Narrow the overgrown topic.",
                "topic_consolidation_decision_criteria": {
                    "split": "Two or more themes.",
                    "trim": "Filler only.",
                    "skip": "Fine.",
                },
            },
        )
        topic, _ = await _make_topic(session, chatgroup, chat, title="Payload topic")

    with (
        patch("backend.llm.provider.OpenAIEmbeddings", _fake_embeddings()),
        patch.object(Provider, "decide", _fake_decide({"topic_consolidation_decision": "skip"}, calls=decide_calls)),
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    assert len(decide_calls) == 1
    call = decide_calls[0]
    assert call["task"] == "topic_consolidation_decision"
    assert call["keep_alive"] == "10m"
    question = call["questions"]["decision"]
    assert isinstance(question, ChoiceQuestion)
    assert question.instructions == "Narrow the overgrown topic."
    assert question.criteria == {"split": "Two or more themes.", "trim": "Filler only.", "skip": "Fine."}
    assert call["state"]["topic"] == _decision_preview(topic.full_text)
    assert "... (17 more lines)" in call["state"]["topic"]
    assert call["state"]["linked_message_count"] == 26
    assert call["state"]["body_line_count"] == 26

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert refreshed.consolidated is True
        assert refreshed.consolidated_at is not None
        assert refreshed.full_text == topic.full_text
        assert refreshed.deleted_at is None
        assert len(await _linked_message_ids(session, topic.id)) == 26


async def test_decision_tie_resolves_to_skip():
    """A tie in the decision probabilities resolves to the conservative skip."""

    async def tied_decide(self, state, questions, task=None, keep_alive=None):
        return {
            name: DecisionAnswer(type="choice", choice="skip", probabilities={"split": 0.5, "trim": 0.5, "skip": 0.5})
            for name in questions
        }

    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, _ = await _make_topic(session, chatgroup, chat, title="Tied topic")

    chat_calls: list[dict] = []
    with (
        patch("backend.llm.provider.OpenAIEmbeddings", _fake_embeddings()),
        patch("backend.llm.provider.ChatOpenAI", _fake_chat_model([], calls=chat_calls)),
        patch.object(Provider, "decide", tied_decide),
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    assert chat_calls == []  # skip never reaches the chat model
    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert refreshed.consolidated is True


async def test_trim_rewrites_topic():
    """Trim replaces the body with the high-signal lines, bumps edited_at, recomputes
    the embedding and the salience synchronously, keeps every link and marks the topic
    consolidated."""
    chat_calls: list[dict] = []
    trimmed = "Trimmed topic:\n- only the essential line"
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(
            session,
            prompts={"topic_trim": "Trim this topic:\n{topic}"},
        )
        topic, _ = await _make_topic(session, chatgroup, chat, title="Bloated topic", salience_score=0.9)

    with _llm_patches(
        [json.dumps({"summary": trimmed})], {"topic_consolidation_decision": "trim"}, chat_calls=chat_calls
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    assert len(chat_calls) == 1
    assert chat_calls[0]["prompt"].startswith("Trim this topic:")
    assert "Bloated topic:" in chat_calls[0]["prompt"]

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert refreshed.full_text == trimmed
        assert refreshed.edited_at > topic.edited_at
        assert refreshed.embedding == _text_vector(trimmed)
        assert refreshed.salience_score == pytest.approx(0.5)  # rubric score 2 of 4 levels
        assert refreshed.consolidated is True
        assert refreshed.consolidated_at is not None
        assert refreshed.deleted_at is None
        assert len(await _linked_message_ids(session, topic.id)) == 26


async def test_trim_opted_out_chatgroup_keeps_null_salience():
    """A chatgroup opted out of salience keeps the NULL score: trim recomputes the
    embedding but fabricates no salience."""
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session, config={"use_salience": False})
        topic, _ = await _make_topic(session, chatgroup, chat, title="Opted out topic")

    with _llm_patches(
        [json.dumps({"summary": "Opted out trimmed:\n- line"})], {"topic_consolidation_decision": "trim"}
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert refreshed.salience_score is None
        assert refreshed.embedding is not None
        assert refreshed.full_text == "Opted out trimmed:\n- line"


async def test_trim_invalid_json_rolls_back():
    """An unparseable trim answer fails the topic's transaction: nothing is written, the
    topic keeps its consolidated flag and the next round retries it."""
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, _ = await _make_topic(session, chatgroup, chat, title="Retried topic")

    failures_before = batch_status.recent_failures
    with _llm_patches(["not json"], {"topic_consolidation_decision": "trim"}):
        assert await TopicConsolidationPipeline.run_round() == 0
    assert batch_status.recent_failures == failures_before + 1

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert refreshed.consolidated is False
        assert refreshed.full_text == topic.full_text


async def test_split_creates_topics_and_retires_original():
    """Split inserts one topic per proposed sub-theme (with embeddings and the valid
    message links), then retires the original: consolidated, soft-deleted, derived data
    cleared and links cleared. Message ids that are not linked to the original are
    dropped rather than failing the round."""
    chat_calls: list[dict] = []
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session, config={"user_name": "Aurélien", "assistant_name": "Glas"})
        topic, messages = await _make_topic(session, chatgroup, chat, title="Split me")
        # A message linked to a different topic: never a valid split target.
        other_topic, _ = await _make_topic(session, chatgroup, chat, title="Unrelated", links=1, body_lines=1)
        foreign_message = (
            (await session.execute(select(TopicMessageLinkDO).where(TopicMessageLinkDO.topic_id == other_topic.id)))
            .scalars()
            .first()
        )
        assert foreign_message is not None

    split_content = _split_content(
        [
            {
                "summary": "Sub-theme A:\n- Aurélien: first theme line",
                "message_ids": [
                    str(messages[0].id),
                    str(messages[1].id),
                    str(foreign_message.message_id),
                    "not-a-uuid",
                ],
            },
            {"summary": "Sub-theme B:\n- Aurélien: second theme line", "message_ids": [str(messages[2].id)]},
        ]
    )

    with _llm_patches(
        [split_content],
        {"topic_consolidation_decision": "split", "topic_split_check": "distinct"},
        chat_calls=chat_calls,
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    assert len(chat_calls) == 1
    prompt = " ".join(chat_calls[0]["prompt"].split())
    assert "Aurélien (the human)" in prompt
    assert "Glas (the AI/assistant)" in prompt
    assert "Split me:" in prompt
    assert "Use the participant's name instead of pronouns." in prompt
    assert f"- {messages[0].id} - Aurélien (user): Split me source 0" in prompt

    async with get_async_sessionmaker()() as session, session.begin():
        live = list(
            (
                await session.execute(
                    select(TopicDO).where(TopicDO.chatgroup_id == chatgroup.id, TopicDO.deleted_at.is_(None))
                )
            )
            .scalars()
            .all()
        )
        by_text = {t.full_text: t for t in live}
        assert set(by_text) == {
            "Sub-theme A:\n- Aurélien: first theme line",
            "Sub-theme B:\n- Aurélien: second theme line",
            "Unrelated:\n- Unrelated body line 1",
        }
        theme_a, theme_b = (
            by_text["Sub-theme A:\n- Aurélien: first theme line"],
            by_text["Sub-theme B:\n- Aurélien: second theme line"],
        )
        assert theme_a.embedding == _text_vector(theme_a.full_text)
        assert theme_b.embedding is not None
        assert theme_a.consolidated is False
        # Only the valid ids are linked; the foreign message and the garbage id dropped.
        assert await _linked_message_ids(session, theme_a.id) == {messages[0].id, messages[1].id}
        assert await _linked_message_ids(session, theme_b.id) == {messages[2].id}
        assert await _linked_message_ids(session, other_topic.id) == {foreign_message.message_id}
        assert theme_a.start_at == messages[0].created_at

        original = await session.get(TopicDO, topic.id)
        assert original is not None
        assert original.consolidated is True
        assert original.consolidated_at is not None
        assert original.deleted_at is not None
        assert original.embedding is None
        assert original.salience_score is None
        assert await _linked_message_ids(session, topic.id) == set()


async def test_split_with_single_proposal_treated_as_skip():
    """A split that proposes fewer than two topics is a skip: the original is marked
    consolidated and nothing else changes."""
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, messages = await _make_topic(session, chatgroup, chat, title="Solo split")

    with _llm_patches(
        [_split_content([{"summary": "Only theme:\n- line", "message_ids": [str(messages[0].id)]}])],
        {"topic_consolidation_decision": "split", "topic_split_check": "distinct"},
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert refreshed.consolidated is True
        assert refreshed.consolidated_at is not None
        assert refreshed.deleted_at is None
        assert refreshed.full_text == topic.full_text
        assert len(await _linked_message_ids(session, topic.id)) == 26
        live = list(
            (
                await session.execute(
                    select(TopicDO).where(TopicDO.chatgroup_id == chatgroup.id, TopicDO.deleted_at.is_(None))
                )
            )
            .scalars()
            .all()
        )
        assert len(live) == 1


async def test_split_check_same_as_merges_into_candidate():
    """The split check runs against the nearest existing topics: a same_as_N answer adds
    the proposed lines to candidate N additively (no duplicates, title kept) and moves
    the message links there instead of creating a new topic."""
    decide_calls: list[dict] = []
    proposal_a = "Sub-theme A:\n- brand new line\n- existing line"
    proposal_b = "Sub-theme B:\n- second line"
    candidate_text = "Candidate theme:\n- existing line"
    farther_text = "Farther theme:\n- other line"
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, messages = await _make_topic(session, chatgroup, chat, title="Overlapping split")
        # Each candidate embeds at one proposal's own position: each is nearest for
        # that proposal and second for the other.
        candidate = TopicDO(
            id=uuid.uuid4(),
            chatgroup_id=chatgroup.id,
            full_text=candidate_text,
            start_at=topic.created_at,
            edited_at=topic.edited_at,
            embedding=_text_vector(proposal_a),
            salience_score=0.5,
        )
        farther = TopicDO(
            id=uuid.uuid4(),
            chatgroup_id=chatgroup.id,
            full_text=farther_text,
            start_at=topic.created_at,
            edited_at=topic.edited_at,
            embedding=_text_vector(proposal_b),
            salience_score=0.5,
        )
        session.add_all([candidate, farther])
        await session.flush()

    with _llm_patches(
        [
            _split_content(
                [
                    {"summary": proposal_a, "message_ids": [str(messages[0].id)]},
                    {"summary": proposal_b, "message_ids": [str(messages[1].id)]},
                ]
            )
        ],
        {"topic_consolidation_decision": "split", "topic_split_check": "same_as_1"},
        decide_calls=decide_calls,
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    match_calls = [call for call in decide_calls if call["task"] == "topic_split_check"]
    assert len(match_calls) == 2
    call = match_calls[0]
    question = call["questions"]["match"]
    assert isinstance(question, ChoiceQuestion)
    assert list(question.criteria) == ["same_as_1", "same_as_2", "distinct"]
    assert question.instructions == prompt_constants.TOPIC_SPLIT_CHECK
    assert call["state"]["proposed_topic"] == proposal_a
    assert call["state"]["candidate_topics"] == [candidate_text, farther_text]
    assert match_calls[1]["state"]["candidate_topics"] == [farther_text, candidate_text + "\n- brand new line"]

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, candidate.id)
        assert refreshed is not None
        assert refreshed.full_text == candidate_text + "\n- brand new line"
        assert refreshed.edited_at > candidate.edited_at
        assert refreshed.embedding == _text_vector(refreshed.full_text)
        assert refreshed.salience_score is None
        assert await _linked_message_ids(session, candidate.id) == {messages[0].id}
        refreshed_farther = await session.get(TopicDO, farther.id)
        assert refreshed_farther is not None
        assert refreshed_farther.full_text == farther_text + "\n- second line"
        assert await _linked_message_ids(session, farther.id) == {messages[1].id}
        # No new topic was created.
        live = list(
            (
                await session.execute(
                    select(TopicDO).where(TopicDO.chatgroup_id == chatgroup.id, TopicDO.deleted_at.is_(None))
                )
            )
            .scalars()
            .all()
        )
        assert {t.full_text for t in live} == {
            candidate_text + "\n- brand new line",
            farther_text + "\n- second line",
        }
        original = await session.get(TopicDO, topic.id)
        assert original is not None
        assert original.deleted_at is not None


async def test_split_check_distinct_creates_topic():
    """A distinct answer creates the proposed topic and links its messages to it."""
    decide_calls: list[dict] = []
    proposal_summary = "Fresh theme:\n- fresh line"
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, messages = await _make_topic(session, chatgroup, chat, title="Distinct split")
        unrelated = TopicDO(
            id=uuid.uuid4(),
            chatgroup_id=chatgroup.id,
            full_text="Unrelated theme:\n- other line",
            start_at=topic.created_at,
            edited_at=topic.edited_at,
            embedding=_text_vector("totally-different-vector"),
            salience_score=0.5,
        )
        session.add(unrelated)
        await session.flush()

    with _llm_patches(
        [
            _split_content(
                [
                    {"summary": proposal_summary, "message_ids": [str(messages[0].id)]},
                    {"summary": "Fresh theme B:\n- fresh line b", "message_ids": [str(messages[1].id)]},
                ]
            )
        ],
        {"topic_consolidation_decision": "split", "topic_split_check": "distinct"},
        decide_calls=decide_calls,
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    assert any(call["task"] == "topic_split_check" for call in decide_calls)

    async with get_async_sessionmaker()() as session, session.begin():
        created = await session.scalar(
            select(TopicDO).where(TopicDO.chatgroup_id == chatgroup.id, TopicDO.full_text == proposal_summary)
        )
        assert created is not None
        assert created.deleted_at is None
        assert created.embedding == _text_vector(proposal_summary)
        assert created.consolidated is False
        assert await _linked_message_ids(session, created.id) == {messages[0].id}
        created_b = await session.scalar(
            select(TopicDO).where(
                TopicDO.chatgroup_id == chatgroup.id, TopicDO.full_text == "Fresh theme B:\n- fresh line b"
            )
        )
        assert created_b is not None
        assert await _linked_message_ids(session, created_b.id) == {messages[1].id}


async def test_split_check_without_candidates_skips_decision():
    """Without any existing candidate topic the first proposal is distinct by
    definition: no decision call is made for it. The second proposal is then checked
    against the topic the first one created."""
    decide_calls: list[dict] = []
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, messages = await _make_topic(session, chatgroup, chat, title="No candidates")

    with _llm_patches(
        [
            _split_content(
                [
                    {"summary": "Lone theme:\n- lone line", "message_ids": [str(messages[0].id)]},
                    {"summary": "Lone theme B:\n- lone line b", "message_ids": [str(messages[1].id)]},
                ]
            )
        ],
        {"topic_consolidation_decision": "split", "topic_split_check": "distinct"},
        decide_calls=decide_calls,
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    assert [call["task"] for call in decide_calls] == [
        "topic_consolidation_decision",
        "topic_split_check",
    ]
    # The single check was for the second proposal, against the first created topic.
    assert decide_calls[1]["state"]["candidate_topics"] == ["Lone theme:\n- lone line"]

    async with get_async_sessionmaker()() as session, session.begin():
        live = list(
            (
                await session.execute(
                    select(TopicDO).where(TopicDO.chatgroup_id == chatgroup.id, TopicDO.deleted_at.is_(None))
                )
            )
            .scalars()
            .all()
        )
        assert {t.full_text for t in live} == {"Lone theme:\n- lone line", "Lone theme B:\n- lone line b"}


async def test_merge_endpoint_merges_two_topics(client):
    """The admin merge tool creates a merged topic (best title, combined additive body,
    synchronous embedding), moves every link from both sources and soft-deletes the
    sources without hard-deleting them."""
    chat_calls: list[dict] = []
    merged_text = "Merged theme:\n- combined line"
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic_a, messages_a = await _make_topic(session, chatgroup, chat, title="Source A", links=2, body_lines=1)
        topic_b, _ = await _make_topic(session, chatgroup, chat, title="Source B", links=2, body_lines=1)
        # One message shared by both sources: the merged link set dedupes it.
        session.add(TopicMessageLinkDO(topic_id=topic_b.id, message_id=messages_a[0].id))
        await session.flush()
        messages_b = await _linked_message_ids(session, topic_b.id)

    with (
        patch("backend.llm.provider.OpenAIEmbeddings", _fake_embeddings()),
        patch(
            "backend.llm.provider.ChatOpenAI",
            _fake_chat_model([json.dumps({"summary": merged_text})], calls=chat_calls),
        ),
    ):
        response = await client.post(
            "/admin/topics/merge", json={"topic_a_id": str(topic_a.id), "topic_b_id": str(topic_b.id)}
        )

    assert response.status_code == 200
    data = response.json()
    assert data["summary"] == merged_text
    merged_id = data["merged_topic_id"]

    prompt = " ".join(chat_calls[0]["prompt"].split())
    assert "Source A:" in prompt
    assert "Source B:" in prompt

    async with get_async_sessionmaker()() as session, session.begin():
        merged = await session.get(TopicDO, merged_id)
        assert merged is not None
        assert merged.full_text == merged_text
        assert merged.chatgroup_id == chatgroup.id
        assert merged.embedding == _text_vector(merged_text)
        assert merged.consolidated is False
        assert merged.deleted_at is None
        assert await _linked_message_ids(session, merged.id) == {messages_a[0].id, messages_a[1].id} | messages_b
        assert merged.start_at == min(topic_a.start_at, topic_b.start_at)
        for source in (topic_a, topic_b):
            refreshed = await session.get(TopicDO, source.id)
            assert refreshed is not None  # soft-deleted, never hard-deleted
            assert refreshed.deleted_at is not None
            assert refreshed.embedding is None
            assert refreshed.salience_score is None
            assert await _linked_message_ids(session, source.id) == set()


async def test_merge_endpoint_rejects_bad_pairs(client):
    """Merging needs two distinct, live topics of the same chatgroup."""
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        other_group, other_chat = await _make_test_chat(session)
        topic_a, _ = await _make_topic(session, chatgroup, chat, title="Merge A", links=0, body_lines=1)
        topic_b, _ = await _make_topic(session, other_group, other_chat, title="Merge B", links=0, body_lines=1)
        deleted, _ = await _make_topic(
            session, chatgroup, chat, title="Merge deleted", links=0, body_lines=1, deleted=True
        )

    with patch("backend.llm.provider.OpenAIEmbeddings", _fake_embeddings()):
        # Unknown topic.
        response = await client.post(
            "/admin/topics/merge", json={"topic_a_id": str(uuid.uuid4()), "topic_b_id": str(topic_a.id)}
        )
        assert response.status_code == 404
        # Same topic twice.
        response = await client.post(
            "/admin/topics/merge", json={"topic_a_id": str(topic_a.id), "topic_b_id": str(topic_a.id)}
        )
        assert response.status_code == 403
        # Topics of different chatgroups.
        response = await client.post(
            "/admin/topics/merge", json={"topic_a_id": str(topic_a.id), "topic_b_id": str(topic_b.id)}
        )
        assert response.status_code == 403
        # Soft-deleted topic.
        response = await client.post(
            "/admin/topics/merge", json={"topic_a_id": str(topic_a.id), "topic_b_id": str(deleted.id)}
        )
        assert response.status_code == 404


async def test_merge_invalid_json_rolls_back():
    """An unparseable merge answer leaves both sources untouched."""
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic_a, _ = await _make_topic(session, chatgroup, chat, title="Rollback A", links=1, body_lines=1)
        topic_b, _ = await _make_topic(session, chatgroup, chat, title="Rollback B", links=1, body_lines=1)

    with (
        patch("backend.llm.provider.OpenAIEmbeddings", _fake_embeddings()),
        patch("backend.llm.provider.ChatOpenAI", _fake_chat_model(["not json"])),
        pytest.raises(Exception, match="JSON"),
    ):
        from backend.batch.topic_consolidation import merge_topics

        await merge_topics(topic_a.id, topic_b.id)

    async with get_async_sessionmaker()() as session, session.begin():
        for source in (topic_a, topic_b):
            refreshed = await session.get(TopicDO, source.id)
            assert refreshed is not None
            assert refreshed.deleted_at is None
            assert len(await _linked_message_ids(session, source.id)) == 1


async def test_topic_pipeline_update_requeues_overgrown_topic():
    """The update hook: a consolidated topic that the message pipeline grows past the
    thresholds again re-enters the queue (consolidated reset to FALSE)."""
    from backend.batch.pipelines import TopicPipeline

    long_update = "Updated title:\n" + "\n".join(f"- updated line {i}" for i in range(1, 22))
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, _ = await _make_topic(session, chatgroup, chat, title="Requeue me", consolidated=True)
        message = MessageDO(
            id=uuid.uuid4(),
            chat_id=chat.id,
            full_text="A new message",
            role=MessageRole.USER,
            embedding=[0.0] * 768,
            salience_score=0.5,
            created_at=dt.datetime.now(dt.timezone.utc),
            edited_at=dt.datetime.now(dt.timezone.utc),
            processing_state={**await _done_state(), "topic": ProcessingStatus.WAITING},
        )
        session.add(message)
        await session.flush()

    update_action = json.dumps({"action": "update", "topic_id": str(topic.id), "summary": long_update})
    with _llm_patches([update_action], {}):
        assert await TopicPipeline.run_round(limit=1) == 1

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert refreshed.consolidated is False  # re-queued: the link made it 27 links
        assert refreshed.full_text == long_update
        assert len(await _linked_message_ids(session, topic.id)) == 27


async def test_topic_pipeline_update_below_thresholds_stays_consolidated():
    """An update that leaves the topic under the thresholds does not requeue it."""
    from backend.batch.pipelines import TopicPipeline

    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, _ = await _make_topic(session, chatgroup, chat, title="Small update", consolidated=True)
        message = MessageDO(
            id=uuid.uuid4(),
            chat_id=chat.id,
            full_text="Another message",
            role=MessageRole.USER,
            embedding=[0.0] * 768,
            salience_score=0.5,
            created_at=dt.datetime.now(dt.timezone.utc),
            edited_at=dt.datetime.now(dt.timezone.utc),
            processing_state={**await _done_state(), "topic": ProcessingStatus.WAITING},
        )
        session.add(message)
        await session.flush()

    update_action = json.dumps({"action": "update", "topic_id": str(topic.id), "summary": "Short:\n- short"})
    with _llm_patches([update_action], {}):
        assert await TopicPipeline.run_round(limit=1) == 1

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert refreshed.consolidated is True


async def test_api_update_requeues_overgrown_topic(client):
    """A PATCH that keeps the topic over the thresholds resets the consolidated flag."""
    token_response = await client.post(
        "/api/v1/auth/jwt/login", data={"username": "test@example.com", "password": "devpassword123"}
    )
    assert token_response.status_code == 200
    token = token_response.json()["access_token"]

    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, _ = await _make_topic(session, chatgroup, chat, title="API requeue", consolidated=True)

    long_text = "Patched title:\n" + "\n".join(f"- patched line {i}" for i in range(1, 22))
    response = await client.patch(
        f"/api/v1/topics/{topic.id}",
        headers={"Authorization": f"Bearer {token}"},
        json={"full_text": long_text},
    )
    assert response.status_code == 200

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert refreshed.consolidated is False


async def test_api_link_message_requeues_overgrown_topic(client):
    """Linking a new message to a consolidated overgrown topic resets the flag."""
    token_response = await client.post(
        "/api/v1/auth/jwt/login", data={"username": "test@example.com", "password": "devpassword123"}
    )
    assert token_response.status_code == 200
    token = token_response.json()["access_token"]

    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        topic, _ = await _make_topic(session, chatgroup, chat, title="API link requeue", consolidated=True)
        # Keep exactly the threshold's links: one more link re-crosses it.
        links = list(
            (await session.execute(select(TopicMessageLinkDO).where(TopicMessageLinkDO.topic_id == topic.id)))
            .scalars()
            .all()
        )
        for link in links[25:]:
            await session.delete(link)
        await session.flush()

    async with get_async_sessionmaker()() as session, session.begin():
        extra = await _add_message(session, chat.id, "API link message")

    response = await client.post(
        f"/api/v1/topics/{topic.id}/messages/{extra.id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 204

    async with get_async_sessionmaker()() as session, session.begin():
        refreshed = await session.get(TopicDO, topic.id)
        assert refreshed is not None
        assert len(await _linked_message_ids(session, topic.id)) == 26
        assert refreshed.consolidated is False


async def test_status_reports_topic_counts(client):
    """The admin status endpoint exposes the live topic corpus with its consolidated
    share: soft-deleted topics do not count."""
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        await _make_topic(session, chatgroup, chat, title="Plain", links=0, body_lines=1)
        await _make_topic(session, chatgroup, chat, title="Consolidated one", links=0, body_lines=1, consolidated=True)
        await _make_topic(session, chatgroup, chat, title="Consolidated two", links=0, body_lines=1, consolidated=True)
        await _make_topic(session, chatgroup, chat, title="Archived", links=0, body_lines=1, deleted=True)

    response = await client.get("/admin/batch/status")
    assert response.status_code == 200
    assert response.json()["topics"] == "topics|3 (consolidated 2)"


async def test_scheduler_registers_consolidation_job(monkeypatch):
    """The consolidation job is scheduled independently of the batch round, with its own
    interval; an interval of 0 disables it and clears any persisted job."""
    monkeypatch.setenv("VISTUI_BATCH_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS", "600")
    start_scheduler()
    try:
        scheduler = get_scheduler()
        job = scheduler.get_job("topic_consolidation_round")
        assert job is not None
        assert job.trigger.interval == dt.timedelta(seconds=600)
        assert scheduler.get_job("batch_round") is None
    finally:
        stop_scheduler()

    monkeypatch.setenv("VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS", "0")
    start_scheduler()
    try:
        assert get_scheduler().get_job("topic_consolidation_round") is None
    finally:
        stop_scheduler()


async def test_retired_topics_leave_every_read_path():
    """A soft-deleted topic is gone for every caller: it never enters the pipeline
    candidate pool, the salience scoring selection, the store retrieve, or the
    chatgroup listing."""
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(session)
        live, _ = await _make_topic(
            session,
            chatgroup,
            chat,
            title="Live topic",
            links=1,
            body_lines=1,
            embedding=_text_vector("Live topic"),
            salience_score=None,
        )
        retired, _ = await _make_topic(
            session,
            chatgroup,
            chat,
            title="Retired topic",
            links=0,
            body_lines=1,
            embedding=_text_vector("Retired topic"),
            salience_score=None,
            deleted=True,
        )

    async with get_async_sessionmaker()() as session:
        pool = await TopicPipeline._find_similar_topics(session, chatgroup.id, _text_vector("Live topic"), k=5)
        assert {t.id for t in pool} == {live.id}

        selected = await BatchQueries.get_memory_objects_without_salience(session, TopicDO, 10)
        assert {t.id for t in selected} == {live.id}

        assert await TopicStore.retrieve(session, retired.id) is None
        assert (await TopicStore.retrieve(session, live.id)).id == live.id

        listed = await TopicStore.list_by_chatgroup(session, chatgroup.id, limit=10, cursor=None)
        assert {t.id for t in listed} == {live.id}


def test_decision_preview_caps_long_bodies():
    """The decision model reads a head sample only: short texts pass through unchanged,
    long ones keep their first lines plus an explicit count of the omitted ones."""
    short = "Short topic:\n- one\n- two"
    assert _decision_preview(short) == short

    body = "\n".join(f"- line {i}" for i in range(1, 31))
    long_text = "Long topic:\n" + body  # 31 lines total
    preview = _decision_preview(long_text)
    assert preview.startswith("Long topic:\n- line 1\n- line 2")
    assert preview.endswith("... (21 more lines)")
    assert "- line 9" in preview
    assert "- line 10" not in preview


async def test_split_prompt_asks_for_participant_names():
    """The split prompt asks the model to refer to participants by name instead of
    guessing pronouns."""
    chat_calls: list[dict] = []
    async with get_async_sessionmaker()() as session, session.begin():
        chatgroup, chat = await _make_test_chat(
            session,
            config={"user_gender": "male", "assistant_gender": "female"},
        )
        topic, messages = await _make_topic(session, chatgroup, chat, title="Split genders")

    split_content = _split_content(
        [
            {"summary": "Sub-theme A:\n- line", "message_ids": [str(messages[0].id)]},
            {"summary": "Sub-theme B:\n- line", "message_ids": [str(messages[1].id)]},
        ]
    )
    with _llm_patches(
        [split_content],
        {"topic_consolidation_decision": "split", "topic_split_check": "distinct"},
        chat_calls=chat_calls,
    ):
        assert await TopicConsolidationPipeline.run_round() == 1

    prompt = " ".join(chat_calls[0]["prompt"].split())
    assert "Use the participant's name instead of pronouns." in prompt
