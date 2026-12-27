"""
FastAPI Authentication Router (Phase 64 Production Hardening)
Provides endpoints for login credential verification, token issuance, and user profile retrieval.
"""
from fastapi import APIRouter, HTTPException, Depends, status
from pydantic import BaseModel

from backend.app.core.auth import authenticate_user, create_access_token, get_current_user, User

router = APIRouter()


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: User


@router.post("/login", response_model=LoginResponse)
def login(credentials: LoginRequest):
    """
    Authenticates pharmacist or administrator credentials and issues a signed JWT token.
    """
    user = authenticate_user(credentials.username, credentials.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password credentials."
        )

    token = create_access_token({
        "sub": user.username,
        "user_id": user.user_id,
        "role": user.role,
        "reviewer_id": user.reviewer_id,
        "full_name": user.full_name
    })

    return LoginResponse(
        access_token=token,
        token_type="bearer",
        user=user
    )


@router.get("/me", response_model=User)
def get_current_user_profile(current_user: User = Depends(get_current_user)):
    """
    Returns the authenticated user's profile and authorized reviewer identity.
    """
    return current_user
