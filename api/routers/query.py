"""
查询相关路由
"""
from fastapi import APIRouter, HTTPException
from typing import Optional
from api.models import QueryRequest, QueryResponse
from base import logger
from datetime import datetime
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

router = APIRouter(prefix="/api/v1", tags=["查询"])

# 全局服务实例（延迟初始化）
_unified_service = None
_mysql_system = None
_rag_system = None


def get_unified_service():
    """获取统一服务实例（单例模式）"""
    global _unified_service
    if _unified_service is None:
        from services.unified_qa_service import UnifiedQAService
        _unified_service = UnifiedQAService()
    return _unified_service


def get_mysql_system():
    """获取MySQL系统实例（单例模式）"""
    global _mysql_system
    if _mysql_system is None:
        from mysql_qa.main import MySQLQASystem
        _mysql_system = MySQLQASystem()
    return _mysql_system


def get_rag_system():
    """获取RAG系统实例（单例模式）"""
    global _rag_system
    if _rag_system is None:
        from services.unified_qa_service import UnifiedQAService
        service = get_unified_service()
        _rag_system = service._get_rag_system()
    return _rag_system


@router.post("/query", response_model=QueryResponse, summary="统一查询接口")
async def unified_query(request: QueryRequest):
    """
    统一查询接口，自动选择MySQL或RAG系统
    
    - **query**: 用户查询问题
    - **source_filter**: 可选的学科过滤列表
    - **system**: 使用的系统（auto/mysql/rag）
    """
    try:
        logger.info(f"收到查询请求: {request.query}, 系统: {request.system}")
        
        from base.monitor import monitor
        
        service = get_unified_service()
        result = await service.query(
            query=request.query,
            source_filter=request.source_filter,
            system=request.system
        )
        
        # 记录统计信息
        monitor.record_query(
            system=result["system_used"],
            processing_time=result["processing_time"],
            success=True
        )
        
        return QueryResponse(
            answer=result["answer"],
            system_used=result["system_used"],
            processing_time=result["processing_time"],
            sources=result["sources"],
            timestamp=datetime.now()
        )
    except Exception as e:
        logger.error(f"查询处理失败: {str(e)}")
        from base.monitor import monitor
        monitor.record_error(type(e).__name__, str(e))
        raise HTTPException(status_code=500, detail=f"查询处理失败: {str(e)}")


@router.post("/mysql/query", response_model=QueryResponse, summary="MySQL系统查询")
async def mysql_query(request: QueryRequest):
    """
    MySQL QA系统查询接口
    """
    import time
    start_time = time.time()
    
    try:
        logger.info(f"MySQL查询请求: {request.query}")
        
        mysql_system = get_mysql_system()
        answer = mysql_system.query(request.query)
        processing_time = time.time() - start_time
        
        return QueryResponse(
            answer=answer,
            system_used="mysql",
            processing_time=processing_time,
            sources=request.source_filter,
            timestamp=datetime.now()
        )
    except Exception as e:
        logger.error(f"MySQL查询处理失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"MySQL查询处理失败: {str(e)}")


@router.post("/rag/query", response_model=QueryResponse, summary="RAG系统查询")
async def rag_query(request: QueryRequest):
    """
    RAG系统查询接口
    """
    import time
    start_time = time.time()
    
    try:
        logger.info(f"RAG查询请求: {request.query}, 学科过滤: {request.source_filter}")
        
        rag_system = get_rag_system()
        answer = rag_system.generate_answer(
            query=request.query,
            source_filter=request.source_filter
        )
        processing_time = time.time() - start_time
        
        return QueryResponse(
            answer=answer,
            system_used="rag",
            processing_time=processing_time,
            sources=request.source_filter,
            timestamp=datetime.now()
        )
    except Exception as e:
        logger.error(f"RAG查询处理失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"RAG查询处理失败: {str(e)}")

