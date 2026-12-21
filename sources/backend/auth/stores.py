import datetime as dt
import uuid

from backend.auth.models import ApiTokenDO
from backend.auth.schemas import ApiTokenCreateInternal, ApiTokenInternal
from backend.database import with_async_session
from backend.exceptions import TokenNotFoundProblem
from pydantic import UUID4
from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession


class ApiTokenStore:
    @staticmethod
    @with_async_session
    async def create(session: AsyncSession, api_token: ApiTokenCreateInternal) -> ApiTokenInternal:
        orm_object = ApiTokenDO(**api_token.model_dump())
        session.add(orm_object)
        await session.flush()
        await session.refresh(orm_object)
        return ApiTokenInternal.model_validate(orm_object)

    @staticmethod
    @with_async_session
    async def retrieve(session: AsyncSession, api_token_id: UUID4) -> ApiTokenInternal | None:
        orm_object = await session.get(ApiTokenDO, api_token_id)
        return None if orm_object is None else ApiTokenInternal.model_validate(orm_object)

    @staticmethod
    @with_async_session
    async def retrieve_valid_by_hash(session: AsyncSession, token_hash: str) -> ApiTokenInternal | None:
        """The token matching a digest, when it is neither revoked nor expired."""
        stmt = select(ApiTokenDO).where(
            ApiTokenDO.token_hash == token_hash,
            ApiTokenDO.revoked_at.is_(None),
            or_(ApiTokenDO.expires_at.is_(None), ApiTokenDO.expires_at > func.now()),
        )
        result = await session.execute(stmt)
        orm_object = result.scalar_one_or_none()
        return None if orm_object is None else ApiTokenInternal.model_validate(orm_object)

    @staticmethod
    @with_async_session
    async def list_by_user(session: AsyncSession, user_id: uuid.UUID) -> list[ApiTokenInternal]:
        stmt = (
            select(ApiTokenDO)
            .where(ApiTokenDO.user_id == user_id)
            .order_by(ApiTokenDO.created_at.desc(), ApiTokenDO.id.desc())
        )
        result = await session.execute(stmt)
        return [ApiTokenInternal.model_validate(orm_object) for orm_object in result.scalars().all()]

    @staticmethod
    @with_async_session
    async def revoke(session: AsyncSession, api_token_id: UUID4) -> ApiTokenInternal:
        """Stamp the revocation time of a token; a revoked token stays revoked."""
        orm_object = await session.get(ApiTokenDO, api_token_id)
        if orm_object is None:
            raise TokenNotFoundProblem(f"API token {api_token_id} not found")
        if orm_object.revoked_at is None:
            orm_object.revoked_at = dt.datetime.now(dt.timezone.utc)
        await session.flush()
        await session.refresh(orm_object)
        return ApiTokenInternal.model_validate(orm_object)

    @staticmethod
    @with_async_session
    async def touch(session: AsyncSession, api_token_id: uuid.UUID) -> None:
        """Record the use of a token."""
        stmt = update(ApiTokenDO).where(ApiTokenDO.id == api_token_id).values(last_used_at=func.now())
        await session.execute(stmt)
