"""
对话管理路由：对话的增删查 + 消息查询 + 多轮对话查询
"""
import json
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from services.auth_service import verify_token
from services.conversation_service import (
    create_conversation,
    list_conversations,
    delete_conversation,
    update_conversation_title,
    add_message,
    get_messages,
    build_chat_history,
)
from api.dependencies import get_unified_service
from base import logger

router = APIRouter(prefix="/api/v1/conversations", tags=["对话"])


def _get_user(authorization: str = Header(default="")) -> dict:
    token = authorization.replace("Bearer ", "") if authorization else ""
    payload = verify_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="未登录或登录已过期")
    return payload


# ---------- 请求/响应模型 ----------

class CreateConvRequest(BaseModel):
    title: str = Field("新对话", max_length=255, description="对话标题")


class UpdateConvRequest(BaseModel):
    title: str = Field(..., max_length=255, description="新标题")


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="用户消息")
    conversation_id: Optional[str] = Field(None, description="对话ID，为空则创建新对话")
    source_filter: Optional[List[str]] = Field(None, description="学科过滤")
    system: Optional[str] = Field("auto", description="查询系统: auto/mysql/rag")


# ---------- 对话 CRUD ----------

@router.get("", summary="获取对话列表")
async def get_conv_list(user: dict = Depends(_get_user)):
    convs = list_conversations(user["user_id"])
    return {"ok": True, "conversations": convs}


@router.post("", summary="创建新对话")
async def create_conv(req: CreateConvRequest, user: dict = Depends(_get_user)):
    conv = create_conversation(user["user_id"], req.title)
    return {"ok": True, "conversation": conv}


@router.delete("/{conv_id}", summary="删除对话")
async def del_conv(conv_id: str, user: dict = Depends(_get_user)):
    ok = delete_conversation(conv_id, user["user_id"])
    if not ok:
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True}


@router.put("/{conv_id}", summary="更新对话标题")
async def update_conv(conv_id: str, req: UpdateConvRequest, user: dict = Depends(_get_user)):
    ok = update_conversation_title(conv_id, user["user_id"], req.title)
    if not ok:
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True}


# ---------- 消息 ----------

@router.get("/{conv_id}/messages", summary="获取对话消息")
async def get_conv_messages(conv_id: str, limit: int = 50, user: dict = Depends(_get_user)):
    msgs = get_messages(conv_id, limit)
    return {"ok": True, "messages": msgs}


# ---------- 多轮对话查询（核心） ----------

def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/chat", summary="多轮对话查询（流式SSE）")
async def chat_stream(req: ChatRequest, user: dict = Depends(_get_user)):
    user_id = user["user_id"]
    conv_id = req.conversation_id

    if not conv_id:
        conv = create_conversation(user_id, req.query[:50])
        conv_id = conv["id"]

    add_message(conv_id, "user", req.query)

    service = get_unified_service()

    def event_generator():
        full_answer_parts = []
        try:
            for event in service.query_stream(
                query=req.query,
                source_filter=req.source_filter,
                system=req.system or "auto",
            ):
                et = event.get("type")
                if et == "token":
                    full_answer_parts.append(event.get("text", ""))
                yield _sse_event(event)

            full_answer = "".join(full_answer_parts)
            add_message(conv_id, "assistant", full_answer)

            if len(full_answer_parts) == 0 or req.conversation_id is None:
                title = req.query[:50]
                update_conversation_title(conv_id, user_id, title)

            yield _sse_event({
                "type": "chat_meta",
                "conversation_id": conv_id,
            })
        except Exception as e:
            logger.error(f"多轮对话异常: {e}")
            yield _sse_event({"type": "error", "message": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/sync", summary="多轮对话查询（同步）")
async def chat_sync(req: ChatRequest, user: dict = Depends(_get_user)):
    user_id = user["user_id"]
    conv_id = req.conversation_id

    if not conv_id:
        conv = create_conversation(user_id, req.query[:50])
        conv_id = conv["id"]

    add_message(conv_id, "user", req.query)

    service = get_unified_service()
    result = await service.query(
        query=req.query,
        source_filter=req.source_filter,
        system=req.system or "auto",
    )

    answer = result.get("answer", "")
    add_message(conv_id, "assistant", answer)

    if req.conversation_id is None:
        update_conversation_title(conv_id, user_id, req.query[:50])

    return {
        "ok": True,
        "conversation_id": conv_id,
        "answer": answer,
        "system_used": result.get("system_used"),
        "processing_time": result.get("processing_time"),
    }
