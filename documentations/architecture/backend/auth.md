# Vistui Authentication

Authentication and access control for the Vistui backend.

## Overview

Every operation besides login requires a valid credential in the `Authorization: Bearer <credential>`
header. Two kinds of credential are accepted by the same header:

- **JWT access tokens**, short-lived, obtained from the login endpoint with an email and a password.
  They are meant for interactive clients.
- **API tokens**, long-lived secrets created by a logged-in user and handed to a machine client
  (an integration such as SillyTavern) in place of a login. They never expire unless asked to and
  can be revoked at any time.

There is no public user registration: the first user is created automatically from the
`DEFAULT_EMAIL` and `DEFAULT_PASSWORD` environment variables at application startup, and further
users are created by an already authenticated user. All users share the same rights; access control
is the ownership of resources.

- **Protocol**: OAuth2 Password Flow for the login, bearer tokens for every request.
- **Password Hashing**: Argon2id via `argon2-cffi`.
- **JWT Lifespan**: configured via `JWT_ACCESS_TOKEN_EXPIRATION_MINUTES` (default: 60 min).
- **API Token Secret**: `vst_` prefix followed by 32 random bytes in URL-safe base64, generated with
  `secrets.token_urlsafe`; only its SHA-256 hex digest is stored.

## Authentication Flow

1. Client sends credentials to `/api/v1/auth/jwt/login`.
2. Server validates credentials (email + password).
3. Server returns JWT access token.
4. Client sends token in `Authorization: Bearer <token>` header.
5. Server validates token on protected endpoints.

A machine client replaces steps 1 to 4 by a one-time setup: its owner logs in, creates an API token
with `POST /api/v1/auth/tokens`, stores the returned secret in the client's configuration (an
environment variable, never a file shipped with the client) and sends it as the bearer credential of
every request.

## Endpoints

### POST `/api/v1/auth/jwt/login`

OAuth2 password login. Accepts `application/x-www-form-urlencoded`:

```
username=<email>
password=<password>
```

Response:

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer"
}
```

### POST `/api/v1/users` / user creation

Creates a user. Requires an authenticated caller (JWT or API token); the request carries the name,
email and plain password of the new user. Returns the created user without any credential.

### GET `/api/v1/auth/me`

Returns the authenticated user.

### API tokens

All three endpoints require an authenticated user and only ever act on the caller's own tokens.

#### POST `/api/v1/auth/tokens`

Creates a token for the caller. Request body:

```json
{
  "name": "sillytavern",
  "expires_in_days": null
}
```

- `name` (required, 1 to 255 characters): a label shown in the token list.
- `expires_in_days` (optional, 1 to 3650): when omitted or `null` the token never expires.

Response `201`, the token as listed by `GET /api/v1/auth/tokens` plus the secret, which is only
returned on creation and cannot be recovered afterwards:

```json
{
  "id": "8f1e2a04-5a1e-4d3b-9a67-0c2f6f3b9d01",
  "name": "sillytavern",
  "prefix": "vst_1f03",
  "created_at": "2026-12-21T09:26:20.327212Z",
  "last_used_at": null,
  "expires_at": null,
  "revoked_at": null,
  "token": "vst_1f03…"
}
```

#### GET `/api/v1/auth/tokens`

Lists the caller's tokens, newest first, without the secrets. `prefix` is the first 8 characters of
the secret (enough to recognise a token in a client's configuration), `last_used_at` the time of its
last successful use, `expires_at` and `revoked_at` are `null` when the token neither expires nor is
revoked.

#### DELETE `/api/v1/auth/tokens/{api_token_id}`

Revokes a token of the caller: it stops authenticating immediately, yet stays in the list with its
`revoked_at` time. Revoking again is accepted (`204`); an unknown id is a `404` problem.

## Dependencies

### `get_current_user`

Extracts the credential from the `Authorization: Bearer <credential>` header and returns the user
it belongs to.

```python
async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> UserInternal
```

- A credential starting with the API token prefix (`vst_`) is hashed and looked up in the token
  table; a token that is revoked, expired or unknown does not authenticate.
- Any other credential is decoded as a JWT using `JWT_SECRET_KEY`; its `sub` claim (the email)
  is looked up in the user table.
- Raises 401 if the credential is missing, invalid or expired.

### `get_current_active_user`

Extends `get_current_user` to also check `is_active` flag.

```python
async def get_current_active_user(
    current_user: Annotated[UserInternal, Depends(get_current_user)]
)
```

Raises 400 "Inactive user" if the user is deactivated.

Usage in endpoints:

```python
@router.get("/me")
async def me(user: UserInternal = Depends(get_current_active_user)):
    return user
```

## Token Generation

JWTs are handled by `AuthService.create_access_token()`:

```python
async def create_access_token(self, data: dict, expires_delta: timedelta | None = None):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + expires_delta
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return encoded_jwt
```

API token secrets and their digests come from `backend/utils/security.py`:

```python
API_TOKEN_PREFIX = "vst_"

def generate_api_token() -> str:
    return API_TOKEN_PREFIX + secrets.token_urlsafe(32)

def hash_api_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
```

`ApiTokenService` turns them into tokens:

- `create(user_id, api_token)` generates the secret, hashes it, stores the digest with the first 8
  characters of the secret as `prefix`, the owner and the optional expiry, and returns the secret
  once.
- `authenticate(secret)` looks the digest up among the tokens that are neither revoked nor expired,
  returns their active owner, and stamps `last_used_at`.
- `list(user_id)` and `revoke(user_id, api_token_id)` only act on the caller's tokens.

The `api_token` table (migration `0009`) holds the digest, never the secret: a leaked database does
not expose usable credentials.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `JWT_ALGORITHM` | `HS256` | Token signing algorithm. |
| `JWT_SECRET_KEY` | required | HS256 secret key. |
| `JWT_ACCESS_TOKEN_EXPIRATION_MINUTES` | `60` | Token validity duration. |

API tokens need no configuration: their prefix and length are constants of `backend/utils/security.py`.

## Password Security

- Passwords are hashed with Argon2id using `argon2-cffi`.
- `hash_password()` accepts `SecretStr` or `str`.
- `verify_password()` validates against stored hash.
- `SecretStr` is unwrapped with `.get_secret_value()` before hashing.

## Access Control Notes

- There are no roles: every authenticated user has the same rights.
- Every resource belongs to one user, directly (ChatGroup, ApiToken) or through its ChatGroup
  (Chat, Message, Topic, Fact, Event). A request on somebody else's resource is rejected with a
  `403 not_allowed` or `404 not_found` problem.

## Files

- `sources/backend/auth/apis.py` — login, `/me` and API token endpoints.
- `sources/backend/auth/dependencies.py` — credential validation (JWT or API token).
- `sources/backend/auth/services.py` — JWT creation, password hashing, API token logic.
- `sources/backend/auth/stores.py` — API token database access.
- `sources/backend/auth/models.py` — API token database model.
- `sources/backend/auth/schemas.py` — JWT and API token schemas.
- `sources/backend/utils/security.py` — password and API token helpers.
