"""
认证相关路由：注册、登录
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.auth_service import register_user, authenticate_user, create_token
from base import logger

router = APIRouter(prefix="/api/v1/auth", tags=["认证"])


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64, description="用户名")
    password: str = Field(..., min_length=6, max_length=128, description="密码")


class LoginRequest(BaseModel):
    username: str = Field(..., description="用户名")
    password: str = Field(..., description="密码")


class AuthResponse(BaseModel):
    ok: bool
    token: str = ""
    user_id: int = 0
    username: str = ""
    msg: str = ""


@router.post("/register", response_model=AuthResponse, summary="用户注册")
async def register(req: RegisterRequest):
    result = register_user(req.username, req.password)
    if not result["ok"]:
        return AuthResponse(ok=False, msg=result["msg"])
    token = create_token(result["user_id"], req.username)
    return AuthResponse(
        ok=True, token=token, user_id=result["user_id"], username=req.username
    )


@router.post("/login", response_model=AuthResponse, summary="用户登录")
async def login(req: LoginRequest):
    result = authenticate_user(req.username, req.password)
    if not result["ok"]:
        return AuthResponse(ok=False, msg=result["msg"])
    token = create_token(result["user_id"], result["username"])
    logger.info(f"用户登录: {req.username}")
    return AuthResponse(
        ok=True,
        token=token,
        user_id=result["user_id"],
        username=result["username"],
    )
