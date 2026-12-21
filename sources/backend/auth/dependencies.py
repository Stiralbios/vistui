from typing import Annotated

import jwt
from backend.auth.services import ApiTokenService
from backend.settings import AppSettings
from backend.user.schemas import UserInternal
from backend.user.stores import UserStore
from backend.utils.security import API_TOKEN_PREFIX
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from starlette import status

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/jwt/login", scheme_name="JWT or API token")


async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> UserInternal:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    # API token secrets carry their prefix; any other credential is a JWT.
    if token.startswith(API_TOKEN_PREFIX):
        user = await ApiTokenService().authenticate(token)
        if user is None:
            raise credentials_exception
        return user

    try:
        payload = jwt.decode(
            token, AppSettings().JWT_SECRET_KEY.get_secret_value(), algorithms=[AppSettings().JWT_ALGORITHM]
        )
        username = payload.get("sub")
        if username is None:
            raise credentials_exception
    except jwt.InvalidTokenError:
        raise credentials_exception

    user = await UserStore.retrieve_by_email(username)
    if user is None:
        raise credentials_exception
    return user


async def get_current_active_user(current_user: Annotated[UserInternal, Depends(get_current_user)]):
    if not current_user.is_active:
        raise HTTPException(status_code=400, detail="Inactive user")
    return current_user
