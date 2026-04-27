"""
API 层依赖：统一单例获取，避免各路由重复 sys.path 与全局变量。
"""
from __future__ import annotations

from typing import Optional

from services.unified_qa_service import UnifiedQAService

_unified_service: Optional[UnifiedQAService] = None


def get_unified_service() -> UnifiedQAService:
    """统一问答服务单例（内含 MySQL / RAG 延迟初始化）。"""
    global _unified_service
    if _unified_service is None:
        _unified_service = UnifiedQAService()
    return _unified_service
