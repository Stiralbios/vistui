import uuid
from datetime import timedelta
from typing import Annotated

from backend.auth.dependencies import get_current_active_user
from backend.auth.schemas import ApiTokenCreate, ApiTokenCreated, ApiTokenRead, Token
from backend.auth.services import ApiTokenService, AuthService
from backend.settings import AppSettings
from backend.user.schemas import UserInternal, UserRead
from backend.user.services import UserService
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import SecretStr

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.post("/jwt/login")
async def login_for_access_token(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
) -> Token:
    secret_password = SecretStr(form_data.password)
    user = await UserService().authenticate(form_data.username, secret_password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token_expires = timedelta(minutes=AppSettings().JWT_ACCESS_TOKEN_EXPIRATION_MINUTES)
    access_token = await AuthService().create_access_token(data={"sub": user.email}, expires_delta=access_token_expires)
    return Token(access_token=access_token, token_type="bearer")


@router.get("/me", response_model=UserRead)
async def retrieve_current_user(
    current_user: Annotated[UserInternal, Depends(get_current_active_user)],
):
    return current_user


@router.post("/tokens", response_model=ApiTokenCreated, status_code=status.HTTP_201_CREATED)
async def create_api_token(
    api_token: ApiTokenCreate,
    current_user: Annotated[UserInternal, Depends(get_current_active_user)],
) -> ApiTokenCreated:
    """Create a long-lived API token for the current user. The secret is in the
    response only: it is not stored and cannot be retrieved later."""
    return await ApiTokenService().create(current_user.id, api_token)


@router.get("/tokens", response_model=list[ApiTokenRead])
async def list_api_tokens(
    current_user: Annotated[UserInternal, Depends(get_current_active_user)],
) -> list[ApiTokenRead]:
    return await ApiTokenService().list(current_user.id)


@router.delete("/tokens/{api_token_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_api_token(
    api_token_id: uuid.UUID,
    current_user: Annotated[UserInternal, Depends(get_current_active_user)],
) -> None:
    """Revoke an API token of the current user: it authenticates nobody from then on."""
    await ApiTokenService().revoke(current_user.id, api_token_id)
