import datetime as dt
import uuid

from backend.auth.schemas import Token
from backend.chat.models import ChatDO
from backend.chatgroup.models import ChatGroupDO
from backend.chatgroup.schemas import ChatGroupPrompts
from backend.database import get_async_sessionmaker
from backend.event.models import EventDO, EventMessageLinkDO
from backend.fact.models import FactDO, FactMessageLinkDO
from backend.llm.prompts import DEFAULT_EVENT_BOUNDARY_CRITERIA
from backend.message.models import MessageDO
from backend.topic.models import TopicDO, TopicMessageLinkDO
from httpx import AsyncClient
from sqlalchemy import select


async def login(client: AsyncClient, email: str, password: str) -> str:
    response = await client.post("/api/v1/auth/jwt/login", data={"username": email, "password": password})
    assert response.status_code == 200
    return Token(**response.json()).access_token


async def _create_chatgroup(client: AsyncClient, token: str) -> dict:
    response = await client.post(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Test Group", "description": "A test group"},
    )
    assert response.status_code == 201
    return response.json()


async def _create_other_user(client: AsyncClient, token: str) -> tuple[str, str]:
    email = f"other-{uuid.uuid4()}@example.com"
    response = await client.post(
        "/api/v1/users",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Other User", "email": email, "password": "securepassword123"},
    )
    assert response.status_code == 201
    return email, "securepassword123"


async def _create_chat(client: AsyncClient, token: str, chatgroup_id: uuid.UUID) -> dict:
    response = await client.post(
        "/api/v1/chats",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Test Chat", "description": "A chat", "chatgroup_id": str(chatgroup_id)},
    )
    assert response.status_code == 201
    return response.json()


async def _create_message(client: AsyncClient, token: str, chat_id: uuid.UUID, full_text: str) -> dict:
    response = await client.post(
        f"/api/v1/chats/{chat_id}/messages",
        headers={"Authorization": f"Bearer {token}"},
        json={"full_text": full_text, "role": "user"},
    )
    assert response.status_code == 201
    return response.json()


async def _create_memory(chatgroup_id: uuid.UUID, chat_id: uuid.UUID, message_id: uuid.UUID) -> dict[str, uuid.UUID]:
    """Insert one event, topic and fact linked to the message, with ids for cleanup checks."""
    now = dt.datetime.now(dt.timezone.utc)
    async with get_async_sessionmaker()() as session, session.begin():
        event = EventDO(
            chat_id=chat_id,
            full_text="Event",
            embedding=[0.0] * 768,
            start_at=now,
            end_at=now,
            salience_score=0.5,
        )
        topic = TopicDO(
            chatgroup_id=chatgroup_id,
            full_text="Topic",
            embedding=[0.0] * 768,
            start_at=now,
            salience_score=0.5,
        )
        fact = FactDO(
            chatgroup_id=chatgroup_id,
            full_text="Fact",
            embedding=[0.0] * 768,
            start_at=now,
            salience_score=0.5,
        )
        session.add_all([event, topic, fact])
        await session.flush()
        session.add_all(
            [
                EventMessageLinkDO(event_id=event.id, message_id=message_id),
                TopicMessageLinkDO(topic_id=topic.id, message_id=message_id),
                FactMessageLinkDO(fact_id=fact.id, message_id=message_id),
            ]
        )
        await session.flush()
        return {"event_id": event.id, "topic_id": topic.id, "fact_id": fact.id}


async def test_create_chatgroup(client: AsyncClient):
    token = await login(client, "test@example.com", "devpassword123")

    response = await client.post(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Test Group", "description": "A test group"},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["name"] == "Test Group"
    assert data["description"] == "A test group"
    assert "id" in data


async def test_retrieve_chatgroup(client: AsyncClient):
    token = await login(client, "test@example.com", "devpassword123")
    chatgroup_data = await _create_chatgroup(client, token)

    response = await client.get(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert response.json() == chatgroup_data


async def test_update_chatgroup(client: AsyncClient):
    token = await login(client, "test@example.com", "devpassword123")
    chatgroup_data = await _create_chatgroup(client, token)

    response = await client.patch(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Updated Group"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "Updated Group"
    assert data["id"] == chatgroup_data["id"]


async def test_delete_chatgroup(client: AsyncClient):
    token = await login(client, "test@example.com", "devpassword123")
    chatgroup_data = await _create_chatgroup(client, token)

    response = await client.delete(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 204

    response = await client.get(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 404


async def test_delete_chatgroup_cascades_owned_data(client: AsyncClient):
    """Deleting a ChatGroup removes everything it owns in cascade: its chats, their
    messages, the chatgroup's events, topics and facts, and every link between them.
    Other chatgroups are untouched."""
    token = await login(client, "test@example.com", "devpassword123")
    chatgroup_data = await _create_chatgroup(client, token)
    chat = await _create_chat(client, token, uuid.UUID(chatgroup_data["id"]))
    first = await _create_message(client, token, uuid.UUID(chat["id"]), "First message")
    second = await _create_message(client, token, uuid.UUID(chat["id"]), "Second message")
    memory_ids = await _create_memory(uuid.UUID(chatgroup_data["id"]), uuid.UUID(chat["id"]), uuid.UUID(first["id"]))

    other_group = await _create_chatgroup(client, token)
    other_chat = await _create_chat(client, token, uuid.UUID(other_group["id"]))
    other_message = await _create_message(client, token, uuid.UUID(other_chat["id"]), "Keep me")

    response = await client.delete(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 204

    async with get_async_sessionmaker()() as session:
        assert await session.get(ChatGroupDO, uuid.UUID(chatgroup_data["id"])) is None
        assert await session.get(ChatDO, uuid.UUID(chat["id"])) is None
        assert await session.get(MessageDO, uuid.UUID(first["id"])) is None
        assert await session.get(MessageDO, uuid.UUID(second["id"])) is None
        assert await session.get(EventDO, memory_ids["event_id"]) is None
        assert await session.get(TopicDO, memory_ids["topic_id"]) is None
        assert await session.get(FactDO, memory_ids["fact_id"]) is None

        event_links = await session.execute(
            select(EventMessageLinkDO).where(EventMessageLinkDO.event_id == memory_ids["event_id"])
        )
        topic_links = await session.execute(
            select(TopicMessageLinkDO).where(TopicMessageLinkDO.topic_id == memory_ids["topic_id"])
        )
        fact_links = await session.execute(
            select(FactMessageLinkDO).where(FactMessageLinkDO.fact_id == memory_ids["fact_id"])
        )
        assert event_links.scalars().all() == []
        assert topic_links.scalars().all() == []
        assert fact_links.scalars().all() == []

        # The other chatgroup keeps its chat and message.
        assert await session.get(ChatGroupDO, uuid.UUID(other_group["id"])) is not None
        assert await session.get(ChatDO, uuid.UUID(other_chat["id"])) is not None
        assert await session.get(MessageDO, uuid.UUID(other_message["id"])) is not None


async def test_list_chatgroups(client: AsyncClient):
    token = await login(client, "test@example.com", "devpassword123")

    response = await client.get(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    baseline = len(response.json()["items"])

    [await _create_chatgroup(client, token) for _ in range(3)]

    response = await client.get(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["items"]) == baseline + 3


async def test_chatgroup_not_owned(client: AsyncClient):
    token_a = await login(client, "test@example.com", "devpassword123")
    chatgroup_data = await _create_chatgroup(client, token_a)

    email_b, password_b = await _create_other_user(client, token_a)
    token_b = await login(client, email_b, password_b)

    response = await client.get(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token_b}"},
    )
    assert response.status_code == 404


async def test_create_chatgroup_validates_salience_rubric(client: AsyncClient):
    """The salience rubric drives a 2-10 level score question, so a chatgroup with a
    1-level or 11-level rubric is rejected."""
    token = await login(client, "test@example.com", "devpassword123")

    for rubric in (["Only one level."], [f"Level {i}." for i in range(11)]):
        response = await client.post(
            "/api/v1/chatgroups",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "Rubric Group", "prompts": {"salience_rubric": rubric}},
        )
        assert response.status_code == 422


async def test_create_chatgroup_validates_memory_ratio_criteria(client: AsyncClient):
    """The memory-ratio criteria drive a choice question over the four memory types:
    unknown keys are rejected, and at least two criteria must be offered (choice
    questions need two or more options)."""
    token = await login(client, "test@example.com", "devpassword123")

    for criteria in (
        {"gibberish": "Something.", "message": "A message."},
        {"message": "Only one type."},
    ):
        response = await client.post(
            "/api/v1/chatgroups",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "Criteria Group", "prompts": {"memory_ratio_criteria": criteria}},
        )
        assert response.status_code == 422

    # A valid subset of the memory types is accepted.
    response = await client.post(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "name": "Criteria Group",
            "prompts": {"memory_ratio_criteria": {"message": "Words.", "topic": "Themes."}},
        },
    )
    assert response.status_code == 201
    assert response.json()["prompts"]["memory_ratio_criteria"] == {"message": "Words.", "topic": "Themes."}


async def test_create_chatgroup_validates_event_boundary_criteria(client: AsyncClient):
    """The event-boundary criteria drive the extend/new/mixed choice question of the
    streaming event pipeline: unknown keys are rejected (the pipeline switches on the
    three actions), at least two options must be offered (choice questions), and
    subsets are accepted so a chatgroup can forbid an action."""
    token = await login(client, "test@example.com", "devpassword123")

    for criteria in (
        {"gibberish": "Something.", "extend": "It continues."},
        {"new": "Only one option."},
    ):
        response = await client.post(
            "/api/v1/chatgroups",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "Boundary Group", "prompts": {"event_boundary_criteria": criteria}},
        )
        assert response.status_code == 422

    response = await client.post(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "name": "Boundary Group",
            "prompts": {"event_boundary_criteria": {"extend": "It continues.", "new": "It starts."}},
        },
    )
    assert response.status_code == 201
    assert response.json()["prompts"]["event_boundary_criteria"] == {
        "extend": "It continues.",
        "new": "It starts.",
    }


async def test_create_chatgroup_validates_event_summary_placeholder(client: AsyncClient):
    """The event summary template is formatted with the event's message list: a
    template without the {messages} placeholder would summarize nothing, so it is
    rejected at write time."""
    token = await login(client, "test@example.com", "devpassword123")

    response = await client.post(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Summary Group", "prompts": {"event_summary": "Summarize."}},
    )
    assert response.status_code == 422

    response = await client.post(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Summary Group", "prompts": {"event_summary": "Summarize.\n{messages}"}},
    )
    assert response.status_code == 201
    assert response.json()["prompts"]["event_summary"] == "Summarize.\n{messages}"


async def test_create_chatgroup_rejects_unformattable_event_summary(client: AsyncClient):
    """A summary template with stray braces (a literal JSON example not escaped)
    would fail every event summary call at format time, so it is rejected up front."""
    token = await login(client, "test@example.com", "devpassword123")

    response = await client.post(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Summary Group", "prompts": {"event_summary": 'Shape: {"summary": "..."}\n{messages}'}},
    )
    assert response.status_code == 422


async def test_chatgroup_prompts_default_and_legacy_event_key():
    """Chatgroups stored before the streaming event pipeline keep their old `event`
    prompt row: ChatGroupPrompts ignores unknown keys, so stored rows parse and pick
    up the new event prompt defaults."""
    prompts = ChatGroupPrompts.model_validate({"event": "Old block grouping prompt."})
    assert "event" not in prompts.model_dump()

    defaults = ChatGroupPrompts()
    assert defaults.event_boundary
    assert defaults.event_boundary_criteria == DEFAULT_EVENT_BOUNDARY_CRITERIA
    assert set(DEFAULT_EVENT_BOUNDARY_CRITERIA) == {"extend", "new", "mixed"}
    assert "{messages}" in defaults.event_summary


async def test_update_chatgroup_custom_salience_prompt(client: AsyncClient):
    """A chatgroup owner can store a custom salience instruction template and rubric."""
    token = await login(client, "test@example.com", "devpassword123")
    chatgroup_data = await _create_chatgroup(client, token)

    response = await client.patch(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "prompts": {
                "salience": "Custom {kind} template.",
                "salience_rubric": ["Forgettable.", "Essential."],
            }
        },
    )
    assert response.status_code == 200
    prompts = response.json()["prompts"]
    assert prompts["salience"] == "Custom {kind} template."
    assert prompts["salience_rubric"] == ["Forgettable.", "Essential."]


async def test_update_chatgroup_ranking_formula(client: AsyncClient):
    """The ranking formula is switched by name: a settings-registered name is stored,
    an undefined one is rejected with 422."""
    token = await login(client, "test@example.com", "devpassword123")
    chatgroup_data = await _create_chatgroup(client, token)
    assert chatgroup_data["ranking_formula"] == "default"

    response = await client.patch(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token}"},
        json={"ranking_formula": "gone"},
    )
    assert response.status_code == 422

    response = await client.patch(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token}"},
        json={"ranking_formula": "default"},
    )
    assert response.status_code == 200
    assert response.json()["ranking_formula"] == "default"


async def test_chatgroup_use_salience_must_be_boolean(client: AsyncClient):
    """use_salience is a plain boolean: missing defaults to true, and JSON null is
    rejected."""
    token = await login(client, "test@example.com", "devpassword123")

    response = await client.post(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Null Salience", "config": {"use_salience": None}},
    )
    assert response.status_code == 422

    chatgroup_data = await _create_chatgroup(client, token)
    response = await client.patch(
        f"/api/v1/chatgroups/{chatgroup_data['id']}",
        headers={"Authorization": f"Bearer {token}"},
        json={"config": {"use_salience": None}},
    )
    assert response.status_code == 422


async def test_chatgroup_config_participant_genders(client: AsyncClient):
    """user_gender and assistant_gender live in the config: optional (None default),
    round-tripped on create and patch, capped at 100 characters."""
    token = await login(client, "test@example.com", "devpassword123")

    response = await client.post(
        "/api/v1/chatgroups",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Genders", "config": {"user_gender": "male", "assistant_gender": "female"}},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["config"]["user_gender"] == "male"
    assert data["config"]["assistant_gender"] == "female"

    response = await client.patch(
        f"/api/v1/chatgroups/{data['id']}",
        headers={"Authorization": f"Bearer {token}"},
        json={"config": {"user_gender": "x" * 101}},
    )
    assert response.status_code == 422

    response = await client.patch(
        f"/api/v1/chatgroups/{data['id']}",
        headers={"Authorization": f"Bearer {token}"},
        json={"config": {"user_gender": None, "assistant_gender": "nonbinary"}},
    )
    assert response.status_code == 200
    assert response.json()["config"]["user_gender"] is None
    assert response.json()["config"]["assistant_gender"] == "nonbinary"
