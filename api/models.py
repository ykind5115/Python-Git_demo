"""
API请求和响应模型定义
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from datetime import datetime


class QueryRequest(BaseModel):
    """查询请求模型"""
    query: str = Field(..., description="用户查询问题", min_length=1, max_length=1000)
    source_filter: Optional[List[str]] = Field(None, description="学科过滤列表，如['ai', 'java']")
    system: Optional[Literal["auto", "mysql", "rag"]] = Field("auto", description="使用的系统：auto自动选择，mysql使用MySQL系统，rag使用RAG系统")
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "AI学科的课程大纲是什么？",
                "source_filter": ["ai"],
                "system": "auto"
            }
        }


class QueryResponse(BaseModel):
    """查询响应模型"""
    answer: str = Field(..., description="回答内容")
    system_used: str = Field(..., description="使用的系统：mysql或rag")
    processing_time: float = Field(..., description="处理时间（秒）")
    sources: Optional[List[str]] = Field(None, description="检索来源")
    timestamp: datetime = Field(default_factory=datetime.now, description="响应时间戳")
    
    class Config:
        json_schema_extra = {
            "example": {
                "answer": "AI学科的课程大纲包括...",
                "system_used": "rag",
                "processing_time": 1.23,
                "sources": ["ai"],
                "timestamp": "2024-01-01T12:00:00"
            }
        }


class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str = Field(..., description="服务状态")
    timestamp: datetime = Field(default_factory=datetime.now, description="检查时间")
    services: dict = Field(..., description="各服务状态")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "timestamp": "2024-01-01T12:00:00",
                "services": {
                    "mysql": "ok",
                    "redis": "ok",
                    "milvus": "ok"
                }
            }
        }


class StatsResponse(BaseModel):
    """统计信息响应模型"""
    total_queries: int = Field(..., description="总查询数")
    mysql_queries: int = Field(..., description="MySQL系统查询数")
    rag_queries: int = Field(..., description="RAG系统查询数")
    avg_processing_time: float = Field(..., description="平均处理时间（秒）")
    error_rate: float = Field(..., description="错误率")
    timestamp: datetime = Field(default_factory=datetime.now, description="统计时间")
    
    class Config:
        json_schema_extra = {
            "example": {
                "total_queries": 1000,
                "mysql_queries": 600,
                "rag_queries": 400,
                "avg_processing_time": 1.5,
                "error_rate": 0.02,
                "timestamp": "2024-01-01T12:00:00"
            }
        }

