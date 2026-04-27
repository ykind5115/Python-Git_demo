"""
用户认证服务：注册、登录、JWT 令牌签发与验证。
"""
import hashlib
import os
import time
from typing import Optional

import pymysql

from base import logger, Config

JWT_SECRET = os.getenv("JWT_SECRET", "edurag_jwt_secret_2026")
JWT_EXPIRE_SECONDS = 86400 * 7


def _get_conn():
    conf = Config()
    return pymysql.connect(
        host=conf.MYSQL_HOST,
        port=conf.MYSQL_PORT,
        user=conf.MYSQL_USER,
        password=conf.MYSQL_PASSWORD,
        database=conf.MYSQL_DATABASE,
        autocommit=True,
        charset="utf8mb4",
    )


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def register_user(username: str, password: str) -> dict:
    if not username or not password:
        return {"ok": False, "msg": "用户名和密码不能为空"}
    if len(username) > 64:
        return {"ok": False, "msg": "用户名过长"}
    if len(password) < 6:
        return {"ok": False, "msg": "密码至少6位"}

    conn = _get_conn()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE username=%s", (username,))
        if cursor.fetchone():
            return {"ok": False, "msg": "用户名已存在"}
        pw_hash = _hash_password(password)
        cursor.execute(
            "INSERT INTO users (username, password) VALUES (%s, %s)",
            (username, pw_hash),
        )
        user_id = cursor.lastrowid
        cursor.close()
        logger.info(f"用户注册成功: {username} (id={user_id})")
        return {"ok": True, "user_id": user_id}
    except Exception as e:
        logger.error(f"注册失败: {e}")
        return {"ok": False, "msg": str(e)}
    finally:
        conn.close()


def authenticate_user(username: str, password: str) -> dict:
    if not username or not password:
        return {"ok": False, "msg": "用户名和密码不能为空"}

    conn = _get_conn()
    try:
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute(
            "SELECT id, username, password FROM users WHERE username=%s",
            (username,),
        )
        row = cursor.fetchone()
        cursor.close()
        if not row:
            return {"ok": False, "msg": "用户名不存在"}
        if row["password"] != _hash_password(password):
            return {"ok": False, "msg": "密码错误"}
        return {"ok": True, "user_id": row["id"], "username": row["username"]}
    finally:
        conn.close()


def create_token(user_id: int, username: str) -> str:
    import base64
    import json

    payload = {
        "user_id": user_id,
        "username": username,
        "exp": int(time.time()) + JWT_EXPIRE_SECONDS,
    }
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    sign = hashlib.sha256(f"{payload_b64}.{JWT_SECRET}".encode()).hexdigest()[:32]
    return f"{payload_b64}.{sign}"


def verify_token(token: str) -> Optional[dict]:
    import base64
    import json

    if not token:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    payload_b64, sign = parts
    expected_sign = hashlib.sha256(f"{payload_b64}.{JWT_SECRET}".encode()).hexdigest()[:32]
    if sign != expected_sign:
        return None
    try:
        payload = json.loads(base64.urlsafe_b64decode(payload_b64))
    except Exception:
        return None
    if payload.get("exp", 0) < time.time():
        return None
    return payload
