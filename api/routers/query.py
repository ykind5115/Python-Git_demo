"""
查询相关路由
"""
import json
from datetime import datetime

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from api.dependencies import get_unified_service
from api.models import QueryRequest, QueryResponse
from base import logger
from base.monitor import monitor

router = APIRouter(prefix="/api/v1", tags=["查询"])


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/query", response_model=QueryResponse, summary="统一查询接口")
async def unified_query(request: QueryRequest):
    """
    统一查询接口，自动选择 MySQL 或 RAG 系统。

    - **query**: 用户查询问题
    - **source_filter**: 可选的学科过滤列表
    - **system**: 使用的系统（auto/mysql/rag）
    """
    try:
        logger.info(f"收到查询请求: {request.query}, 系统: {request.system}")

        service = get_unified_service()
        result = await service.query(
            query=request.query,
            source_filter=request.source_filter,
            system=request.system,
        )

        monitor.record_query(
            system=result["system_used"],
            processing_time=result["processing_time"],
            success=True,
        )

        return QueryResponse(
            answer=result["answer"],
            system_used=result["system_used"],
            processing_time=result["processing_time"],
            sources=result["sources"],
            timestamp=datetime.now(),
        )
    except Exception as e:
        logger.error(f"查询处理失败: {str(e)}")
        monitor.record_error(type(e).__name__, str(e))
        raise HTTPException(status_code=500, detail=f"查询处理失败: {str(e)}")


@router.post("/query/stream", summary="统一查询流式接口 (SSE)")
async def unified_query_stream(request: QueryRequest):
    """
    Server-Sent Events：事件类型为 JSON。

    - `meta`: 含 `system_used`, `sources`
    - `token`: 含 `text` 增量
    - `done`: 含 `processing_time`, `system_used`, `full_answer`
    - `error`: 含 `message`
    """
    service = get_unified_service()

    def event_generator():
        system_used = None
        try:
            for event in service.query_stream(
                query=request.query,
                source_filter=request.source_filter,
                system=request.system,
            ):
                et = event.get("type")
                if et == "done":
                    system_used = event.get("system_used")
                    monitor.record_query(
                        system=system_used or "unknown",
                        processing_time=event.get("processing_time", 0),
                        success=True,
                    )
                elif et == "error":
                    monitor.record_error("StreamQueryError", event.get("message", ""))
                yield _sse_event(event)
        except Exception as e:
            logger.error(f"流式查询异常: {str(e)}")
            monitor.record_error(type(e).__name__, str(e))
            yield _sse_event(
                {"type": "error", "message": str(e), "processing_time": None}
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/mysql/query", response_model=QueryResponse, summary="MySQL系统查询")
async def mysql_query(request: QueryRequest):
    """MySQL QA 系统查询接口。"""
    import time

    start_time = time.time()
    try:
        logger.info(f"MySQL查询请求: {request.query}")
        mysql_system = get_unified_service().mysql()
        answer = mysql_system.query(request.query)
        processing_time = time.time() - start_time

        return QueryResponse(
            answer=answer,
            system_used="mysql",
            processing_time=processing_time,
            sources=request.source_filter,
            timestamp=datetime.now(),
        )
    except Exception as e:
        logger.error(f"MySQL查询处理失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"MySQL查询处理失败: {str(e)}")


@router.post("/rag/query", response_model=QueryResponse, summary="RAG系统查询")
async def rag_query(request: QueryRequest):
    """RAG 系统查询接口。"""
    import time

    start_time = time.time()
    try:
        logger.info(
            f"RAG查询请求: {request.query}, 学科过滤: {request.source_filter}"
        )
        rag_system = get_unified_service().rag()
        answer = rag_system.generate_answer(
            query=request.query,
            source_filter=request.source_filter,
        )
        processing_time = time.time() - start_time

        return QueryResponse(
            answer=answer,
            system_used="rag",
            processing_time=processing_time,
            sources=request.source_filter,
            timestamp=datetime.now(),
        )
    except Exception as e:
        logger.error(f"RAG查询处理失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"RAG查询处理失败: {str(e)}")
