import datetime as dt
import uuid

import pytest
from backend.auth.models import ApiTokenDO
from backend.database import get_async_sessionmaker
from backend.utils.security import API_TOKEN_PREFIX, hash_api_token
from httpx import AsyncClient
from sqlalchemy import text

TEST_EMAIL = "test@example.com"
TEST_PASSWORD = "devpassword123"


@pytest.fixture(autouse=True)
async def clean_api_tokens():
    """Truncate the token table before each test: listings must not depend on the
    tokens created by earlier tests."""
    async with get_async_sessionmaker()() as session, session.begin():
        await session.execute(text("TRUNCATE TABLE api_token RESTART IDENTITY CASCADE"))


def _bearer(secret: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {secret}"}


async def login(client: AsyncClient, email: str = TEST_EMAIL, password: str = TEST_PASSWORD) -> str:
    response = await client.post("/api/v1/auth/jwt/login", data={"username": email, "password": password})
    assert response.status_code == 200
    return response.json()["access_token"]


async def create_token(client: AsyncClient, jwt: str, **overrides) -> dict:
    response = await client.post(
        "/api/v1/auth/tokens",
        headers=_bearer(jwt),
        json={"name": "sillytavern", **overrides},
    )
    assert response.status_code == 201
    return response.json()


async def list_tokens(client: AsyncClient, jwt: str) -> list[dict]:
    response = await client.get("/api/v1/auth/tokens", headers=_bearer(jwt))
    assert response.status_code == 200
    return response.json()


async def test_create_api_token(client: AsyncClient):
    """Creation returns the secret once, with the display prefix derived from it."""
    jwt = await login(client)
    created = await create_token(client, jwt)

    assert created["token"].startswith(API_TOKEN_PREFIX)
    assert len(created["token"]) >= 40
    assert created["name"] == "sillytavern"
    assert created["prefix"] == created["token"][: len(created["prefix"])]
    assert created["expires_at"] is None
    assert created["revoked_at"] is None
    assert "token_hash" not in created


async def test_create_api_token_with_expiry(client: AsyncClient):
    jwt = await login(client)
    created = await create_token(client, jwt, expires_in_days=30)

    expires_at = dt.datetime.fromisoformat(created["expires_at"])
    expected = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=30)
    assert abs(expires_at - expected) < dt.timedelta(minutes=1)


async def test_create_api_token_validation(client: AsyncClient):
    jwt = await login(client)
    for payload in (
        {},
        {"name": "x", "expires_in_days": 0},
        {"name": "x", "expires_in_days": 3651},
        {"name": "x", "extra": 1},
    ):
        response = await client.post("/api/v1/auth/tokens", headers=_bearer(jwt), json=payload)
        assert response.status_code == 422, payload


async def test_api_token_authenticates_on_protected_endpoints(client: AsyncClient):
    """A token goes where a JWT goes: same header, same user."""
    jwt = await login(client)
    token = (await create_token(client, jwt))["token"]

    me = await client.get("/api/v1/auth/me", headers=_bearer(token))
    assert me.status_code == 200
    assert me.json()["email"] == TEST_EMAIL

    chatgroups = await client.get("/api/v1/chatgroups", headers=_bearer(token))
    assert chatgroups.status_code == 200


async def test_jwt_still_accepted_alongside_api_tokens(client: AsyncClient):
    jwt = await login(client)
    await create_token(client, jwt)

    me = await client.get("/api/v1/auth/me", headers=_bearer(jwt))
    assert me.status_code == 200
    assert me.json()["email"] == TEST_EMAIL


async def test_listing_hides_the_secret_and_shows_last_use(client: AsyncClient):
    jwt = await login(client)
    token = (await create_token(client, jwt))["token"]
    assert (await list_tokens(client, jwt))[0]["last_used_at"] is None

    await client.get("/api/v1/auth/me", headers=_bearer(token))
    listed = await list_tokens(client, jwt)

    assert len(listed) == 1
    assert "token" not in listed[0]
    assert "token_hash" not in listed[0]
    assert listed[0]["prefix"] == token[: len(listed[0]["prefix"])]
    assert listed[0]["last_used_at"] is not None


async def test_unknown_api_token_is_rejected(client: AsyncClient):
    response = await client.get("/api/v1/auth/me", headers=_bearer(API_TOKEN_PREFIX + "x" * 43))
    assert response.status_code == 401


async def test_revoked_api_token_is_rejected(client: AsyncClient):
    jwt = await login(client)
    created = await create_token(client, jwt)

    response = await client.delete(f"/api/v1/auth/tokens/{created['id']}", headers=_bearer(jwt))
    assert response.status_code == 204

    assert (await client.get("/api/v1/auth/me", headers=_bearer(created["token"]))).status_code == 401

    # Revoked tokens stay listed, with the time of their revocation.
    entry = next(e for e in await list_tokens(client, jwt) if e["id"] == created["id"])
    assert entry["revoked_at"] is not None

    # Revoking again is a no-op; an unknown id is a 404.
    assert (await client.delete(f"/api/v1/auth/tokens/{created['id']}", headers=_bearer(jwt))).status_code == 204
    assert (await client.delete(f"/api/v1/auth/tokens/{uuid.uuid4()}", headers=_bearer(jwt))).status_code == 404


async def test_expired_api_token_is_rejected(client: AsyncClient):
    """The expiry check runs at lookup time: a row whose `expires_at` has passed
    authenticates nobody, however it was created."""
    jwt = await login(client)
    user_id = (await client.get("/api/v1/auth/me", headers=_bearer(jwt))).json()["id"]
    secret = API_TOKEN_PREFIX + "expired" + "x" * 32
    async with get_async_sessionmaker()() as session, session.begin():
        session.add(
            ApiTokenDO(
                id=uuid.uuid4(),
                user_id=user_id,
                name="expired",
                token_hash=hash_api_token(secret),
                prefix=secret[:8],
                expires_at=dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1),
            )
        )

    assert (await client.get("/api/v1/auth/me", headers=_bearer(secret))).status_code == 401


async def test_api_token_of_another_user_is_protected(client: AsyncClient):
    """Tokens are scoped to their owner: another user can neither revoke nor list them."""
    jwt = await login(client)
    created = await create_token(client, jwt)

    response = await client.post(
        "/api/v1/users",
        headers=_bearer(jwt),
        json={"name": "Bob", "email": "token-owner@example.com", "password": "securepassword"},
    )
    assert response.status_code == 201
    bob_jwt = await login(client, "token-owner@example.com", "securepassword")

    response = await client.delete(f"/api/v1/auth/tokens/{created['id']}", headers=_bearer(bob_jwt))
    assert response.status_code == 403
    assert await list_tokens(client, bob_jwt) == []
    assert (await client.get("/api/v1/auth/me", headers=_bearer(created["token"]))).status_code == 200


async def test_api_token_endpoints_require_authentication(client: AsyncClient):
    assert (await client.post("/api/v1/auth/tokens", json={"name": "x"})).status_code == 401
    assert (await client.get("/api/v1/auth/tokens")).status_code == 401
    assert (await client.delete(f"/api/v1/auth/tokens/{uuid.uuid4()}")).status_code == 401
