"""
对话管理服务：对话的增删查 + 消息的增查。
"""
import uuid
from typing import List, Optional

import pymysql

from base import logger, Config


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


def create_conversation(user_id: int, title: str = "新对话") -> dict:
    conv_id = str(uuid.uuid4())
    conn = _get_conn()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO conversations (id, user_id, title) VALUES (%s, %s, %s)",
            (conv_id, user_id, title),
        )
        cursor.close()
        return {"id": conv_id, "title": title}
    finally:
        conn.close()


def list_conversations(user_id: int) -> List[dict]:
    conn = _get_conn()
    try:
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE user_id=%s ORDER BY updated_at DESC",
            (user_id,),
        )
        rows = cursor.fetchall()
        cursor.close()
        return rows
    finally:
        conn.close()


def delete_conversation(conv_id: str, user_id: int) -> bool:
    conn = _get_conn()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM conversations WHERE id=%s AND user_id=%s",
            (conv_id, user_id),
        )
        affected = cursor.rowcount
        cursor.close()
        return affected > 0
    finally:
        conn.close()


def update_conversation_title(conv_id: str, user_id: int, title: str) -> bool:
    conn = _get_conn()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE conversations SET title=%s WHERE id=%s AND user_id=%s",
            (title, conv_id, user_id),
        )
        affected = cursor.rowcount
        cursor.close()
        return affected > 0
    finally:
        conn.close()


def add_message(conv_id: str, role: str, content: str) -> int:
    conn = _get_conn()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (%s, %s, %s)",
            (conv_id, role, content),
        )
        msg_id = cursor.lastrowid
        cursor.close()
        return msg_id
    finally:
        conn.close()


def get_messages(conv_id: str, limit: int = 50) -> List[dict]:
    conn = _get_conn()
    try:
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute(
            "SELECT id, role, content, created_at FROM messages "
            "WHERE conversation_id=%s ORDER BY id DESC LIMIT %s",
            (conv_id, limit),
        )
        rows = cursor.fetchall()
        cursor.close()
        rows.reverse()
        return rows
    finally:
        conn.close()


def get_recent_messages(conv_id: str, limit: int = 10) -> List[dict]:
    """获取最近 N 条消息，用于构建多轮对话上下文。"""
    return get_messages(conv_id, limit)


def build_chat_history(conv_id: str, max_rounds: int = 5) -> str:
    """将最近的消息格式化为 LLM 可用的对话历史文本。"""
    messages = get_recent_messages(conv_id, limit=max_rounds * 2)
    if not messages:
        return ""
    lines = []
    for msg in messages:
        role_label = "用户" if msg["role"] == "user" else "助手"
        lines.append(f"{role_label}: {msg['content']}")
    return "\n".join(lines)
