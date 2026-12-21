"""Pydantic schemas for authentication: the JWT login response and the API tokens."""

import datetime as dt
import uuid

from pydantic import BaseModel, ConfigDict, Field


class Token(BaseModel):
    access_token: str
    token_type: str


class ApiTokenCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=255, examples=["sillytavern"])
    # None means the token never expires.
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)


class ApiTokenRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    prefix: str
    created_at: dt.datetime
    last_used_at: dt.datetime | None
    expires_at: dt.datetime | None
    revoked_at: dt.datetime | None


class ApiTokenCreated(ApiTokenRead):
    # The secret, returned once at creation.
    token: str


class ApiTokenInternal(ApiTokenRead):
    user_id: uuid.UUID


class ApiTokenCreateInternal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: uuid.UUID
    name: str
    token_hash: str
    prefix: str
    expires_at: dt.datetime | None
