"""Модуль безопасного хэширования и проверки паролей (PBKDF2-HMAC-SHA256)."""

import hashlib
import hmac
import secrets

ALGORITHM = "pbkdf2_sha256"
ITERATIONS = 260_000
SALT_BYTES = 16


def hash_password(password: str) -> str:
    """Возвращает солёный хэш пароля в формате pbkdf2_sha256$iterations$salt$hash."""
    if not password:
        raise ValueError("Пароль не может быть пустым.")
    salt = secrets.token_hex(SALT_BYTES)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        ITERATIONS,
    )
    return f"{ALGORITHM}${ITERATIONS}${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Проверяет соответствие пароля сохранённому хэшу в постоянное время."""
    if not password or not stored_hash:
        return False
    try:
        alg, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if alg != ALGORITHM:
            return False
        iterations = int(iter_str)
    except ValueError:
        return False

    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    )
    return hmac.compare_digest(dk.hex(), expected_hex)
