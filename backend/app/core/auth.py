"""
FastAPI Server-Side Authentication & Authorization Module (Phase 64 Production Hardening)
Provides HS256 JWT token generation, signature verification, user identity derivation,
and role-based authorization dependencies using Python standard library cryptography.
"""
import time
import base64
import hmac
import hashlib
import json
import logging
from typing import Dict, Any, List, Optional
from fastapi import Depends, HTTPException, status, Header, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from backend.app.core.config import settings

logger = logging.getLogger("auth")

security_bearer = HTTPBearer(auto_error=False)


class User(BaseModel):
    user_id: str
    username: str
    full_name: str
    role: str  # PHARMACIST, ADMIN, CLINICIAN
    reviewer_id: str
    disabled: bool = False


# In-Memory & Persistent User Store
USERS_DB: Dict[str, Dict[str, Any]] = {
    "pharmacist1": {
        "user_id": "usr_pharm_001",
        "username": "pharmacist1",
        "password_hash": hashlib.sha256("password123".encode()).hexdigest(),
        "full_name": "Licensed Pharmacist Alpha",
        "role": "PHARMACIST",
        "reviewer_id": "PHARMACIST_001",
        "disabled": False
    },
    "clinician1": {
        "user_id": "usr_clin_001",
        "username": "clinician1",
        "password_hash": hashlib.sha256("password123".encode()).hexdigest(),
        "full_name": "Dr. Smith",
        "role": "CLINICIAN",
        "reviewer_id": "CLINICIAN_001",
        "disabled": False
    },
    "admin1": {
        "user_id": "usr_admin_001",
        "username": "admin1",
        "password_hash": hashlib.sha256("admin123".encode()).hexdigest(),
        "full_name": "System Administrator",
        "role": "ADMIN",
        "reviewer_id": "ADMIN_001",
        "disabled": False
    }
}


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode('utf-8').rstrip('=')


def _b64url_decode(data: str) -> bytes:
    padding = '=' * (4 - (len(data) % 4))
    return base64.urlsafe_b64decode(data + padding)


def create_access_token(data: dict, expires_in_seconds: int = 86400) -> str:
    """
    Creates a cryptographically signed HS256 JWT token.
    """
    header = {"alg": "HS256", "typ": "JWT"}
    now = int(time.time())
    payload = data.copy()
    payload["iat"] = now
    payload["exp"] = now + expires_in_seconds

    header_b64 = _b64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(',', ':')).encode('utf-8'))

    signature_input = f"{header_b64}.{payload_b64}".encode('utf-8')
    signature = hmac.new(settings.JWT_SECRET_KEY.encode('utf-8'), signature_input, hashlib.sha256).digest()
    signature_b64 = _b64url_encode(signature)

    return f"{header_b64}.{payload_b64}.{signature_b64}"


def decode_access_token(token: str) -> dict:
    """
    Decodes and verifies an HS256 JWT token against the secret key.
    """
    try:
        parts = token.strip().split('.')
        if len(parts) != 3:
            raise ValueError("Invalid token format")

        header_b64, payload_b64, signature_b64 = parts
        signature_input = f"{header_b64}.{payload_b64}".encode('utf-8')
        expected_sig = hmac.new(settings.JWT_SECRET_KEY.encode('utf-8'), signature_input, hashlib.sha256).digest()

        actual_sig = _b64url_decode(signature_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise ValueError("Token signature verification failed")

        payload_bytes = _b64url_decode(payload_b64)
        payload = json.loads(payload_bytes.decode('utf-8'))

        exp = payload.get("exp")
        if exp and time.time() > exp:
            raise ValueError("Token has expired")

        return payload
    except Exception as e:
        raise ValueError(f"Token decoding failed: {e}")


def authenticate_user(username: str, password_raw: str) -> Optional[User]:
    """
    Validates username and password hash against user store.
    """
    user_rec = USERS_DB.get(username.strip())
    if not user_rec or user_rec.get("disabled"):
        return None

    pwd_hash = hashlib.sha256(password_raw.encode()).hexdigest()
    if hmac.compare_digest(user_rec["password_hash"], pwd_hash):
        return User(
            user_id=user_rec["user_id"],
            username=user_rec["username"],
            full_name=user_rec["full_name"],
            role=user_rec["role"],
            reviewer_id=user_rec["reviewer_id"],
            disabled=user_rec["disabled"]
        )
    return None


def get_current_user_optional(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_bearer),
    authorization: Optional[str] = Header(None)
) -> Optional[User]:
    """
    Optional dependency returning User if a valid Bearer token is provided, or None if absent.
    """
    token = None
    if credentials and credentials.credentials:
        token = credentials.credentials
    elif authorization and authorization.startswith("Bearer "):
        token = authorization[7:].strip()

    if not token:
        return None

    try:
        payload = decode_access_token(token)
        username = payload.get("sub")
        user_rec = USERS_DB.get(username) if username else None
        if not user_rec:
            return None

        return User(
            user_id=payload.get("user_id", user_rec["user_id"]),
            username=user_rec["username"],
            full_name=payload.get("full_name", user_rec["full_name"]),
            role=payload.get("role", user_rec["role"]),
            reviewer_id=payload.get("reviewer_id", user_rec["reviewer_id"]),
            disabled=user_rec.get("disabled", False)
        )
    except ValueError:
        return None


def get_current_user(
    current_user: Optional[User] = Depends(get_current_user_optional)
) -> User:
    """
    FastAPI dependency enforcing valid Bearer token.
    """
    if not current_user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Missing or invalid Bearer authorization token.",
            headers={"WWW-Authenticate": "Bearer"}
        )
    return current_user


class RequireRole:
    def __init__(self, allowed_roles: List[str]):
        self.allowed_roles = allowed_roles

    def __call__(self, current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in self.allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Operation not permitted for role '{current_user.role}'. Required: {self.allowed_roles}"
            )
        return current_user
