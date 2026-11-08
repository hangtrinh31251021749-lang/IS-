"""Password hashes and revocable, expiring bearer sessions; not SSO/MFA."""
import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timezone

ITERATIONS = 400_000

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")

def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))

def hash_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("Password must be at least 12 characters")
    salt = secrets.token_bytes(16)
    hashed = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${_b64(salt)}${_b64(hashed)}"

def verify_password(password: str, encoded: str) -> bool:
    try:
        kind, iterations, salt, expected = encoded.split("$")
        if kind != "pbkdf2_sha256":
            return False
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), _unb64(salt), int(iterations))
        return hmac.compare_digest(actual, _unb64(expected))
    except (ValueError, TypeError):
        return False

def issue_token() -> tuple[str, str]:
    token = secrets.token_urlsafe(40)
    return token, token_digest(token)

def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()

def is_expired(dt: datetime) -> bool:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt <= datetime.now(timezone.utc)
