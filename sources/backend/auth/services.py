import uuid
from datetime import datetime, timedelta, timezone

import jwt
from backend.auth.schemas import ApiTokenCreate, ApiTokenCreated, ApiTokenCreateInternal, ApiTokenRead
from backend.auth.stores import ApiTokenStore
from backend.exceptions import TokenNotAllowedProblem, TokenNotFoundProblem
from backend.settings import AppSettings
from backend.user.schemas import UserInternal
from backend.user.stores import UserStore
from backend.utils.security import API_TOKEN_PREFIX_LENGTH, generate_api_token, hash_api_token


class AuthService:
    async def create_access_token(self, data: dict, expires_delta: timedelta | None = None):
        to_encode = data.copy()
        if expires_delta:
            expire = datetime.now(timezone.utc) + expires_delta
        else:
            expire = datetime.now(timezone.utc) + timedelta(minutes=15)
        to_encode.update({"exp": expire})
        encoded_jwt = jwt.encode(
            to_encode, AppSettings().JWT_SECRET_KEY.get_secret_value(), algorithm=AppSettings().JWT_ALGORITHM
        )
        return encoded_jwt


class ApiTokenService:
    """Long-lived API tokens: created by a logged-in user, used by machines in place of a JWT."""

    def __init__(self) -> None:
        self.store = ApiTokenStore

    async def create(self, user_id: uuid.UUID, api_token: ApiTokenCreate) -> ApiTokenCreated:
        secret = generate_api_token()
        expires_at = (
            None
            if api_token.expires_in_days is None
            else datetime.now(timezone.utc) + timedelta(days=api_token.expires_in_days)
        )
        created = await self.store.create(
            ApiTokenCreateInternal(
                user_id=user_id,
                name=api_token.name,
                token_hash=hash_api_token(secret),
                prefix=secret[:API_TOKEN_PREFIX_LENGTH],
                expires_at=expires_at,
            )
        )
        return ApiTokenCreated(**created.model_dump(), token=secret)

    async def list(self, user_id: uuid.UUID) -> list[ApiTokenRead]:
        return await self.store.list_by_user(user_id)

    async def revoke(self, user_id: uuid.UUID, api_token_id: uuid.UUID) -> None:
        existing = await self.store.retrieve(api_token_id)
        if existing is None:
            raise TokenNotFoundProblem(f"API token {api_token_id} not found")
        if existing.user_id != user_id:
            raise TokenNotAllowedProblem(f"User {user_id} is not allowed to access API token {api_token_id}")
        await self.store.revoke(api_token_id)

    async def authenticate(self, secret: str) -> UserInternal | None:
        """The active user owning a valid (not revoked, not expired) token secret."""
        api_token = await self.store.retrieve_valid_by_hash(hash_api_token(secret))
        if api_token is None:
            return None
        user = await UserStore.retrieve(api_token.user_id)
        if user is None or not user.is_active:
            return None
        await self.store.touch(api_token.id)
        return user
