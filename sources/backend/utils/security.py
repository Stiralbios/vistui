import hashlib
import secrets

from argon2 import PasswordHasher
from pydantic import SecretStr

_password_hasher = PasswordHasher()


def hash_password(password: SecretStr | str) -> str:
    if isinstance(password, SecretStr):
        password = password.get_secret_value()
    return _password_hasher.hash(password)


def verify_password(password: SecretStr | str, hashed_password: str) -> bool:
    if isinstance(password, SecretStr):
        password = password.get_secret_value()
    try:
        return _password_hasher.verify(hashed_password, password)
    except Exception:
        return False


# Long-lived API tokens: a fixed prefix (they share the Authorization header with JWTs,
# so the prefix tells them apart) followed by a random secret. The length of the
# prefix kept in the database to recognise a token in listings.
API_TOKEN_PREFIX = "vst_"
API_TOKEN_PREFIX_LENGTH = 8


def generate_api_token() -> str:
    """Return a new API token secret. Only its SHA-256 digest is ever stored."""
    return API_TOKEN_PREFIX + secrets.token_urlsafe(32)


def hash_api_token(token: str) -> str:
    """SHA-256 hex digest of a token secret: the digest is unique-indexed for lookup."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
