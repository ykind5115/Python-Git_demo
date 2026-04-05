"""
健康检查和统计路由
"""
from fastapi import APIRouter
from api.models import HealthResponse, StatsResponse
from base import logger
from datetime import datetime

router = APIRouter(prefix="/api/v1", tags=["系统"])


@router.get("/health", response_model=HealthResponse, summary="健康检查")
async def health_check():
    """
    检查系统健康状态，包括各个服务的连接状态
    """
    try:
        services = {}
        
        # 检查MySQL
        try:
            from mysql_qa.db.mysql_client import MySQLClient
            mysql_client = MySQLClient()
            mysql_client.close()
            services["mysql"] = "ok"
        except Exception as e:
            logger.warning(f"MySQL健康检查失败: {str(e)}")
            services["mysql"] = "error"
        
        # 检查Redis
        try:
            from mysql_qa.cache.redis_client import RedisClient
            redis_client = RedisClient()
            redis_client.client.ping()
            services["redis"] = "ok"
        except Exception as e:
            logger.warning(f"Redis健康检查失败: {str(e)}")
            services["redis"] = "error"
        
        # 检查Milvus
        try:
            from pymilvus import connections
            from base import Config
            config = Config()
            connections.connect(
                alias="health_check",
                host=config.MILVUS_HOST,
                port=config.MILVUS_PORT
            )
            connections.disconnect("health_check")
            services["milvus"] = "ok"
        except Exception as e:
            logger.warning(f"Milvus健康检查失败: {str(e)}")
            services["milvus"] = "error"
        
        # 判断整体状态
        status = "healthy" if all(v == "ok" for v in services.values()) else "degraded"
        
        return HealthResponse(
            status=status,
            timestamp=datetime.now(),
            services=services
        )
    except Exception as e:
        logger.error(f"健康检查失败: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.now(),
            services={"error": str(e)}
        )


@router.get("/stats", response_model=StatsResponse, summary="系统统计信息")
async def get_stats():
    """
    获取系统统计信息（查询数、平均处理时间等）
    """
    try:
        from base.monitor import monitor
        stats = monitor.get_stats()
        
        return StatsResponse(
            total_queries=stats["total_queries"],
            mysql_queries=stats["mysql_queries"],
            rag_queries=stats["rag_queries"],
            avg_processing_time=stats["avg_processing_time"],
            error_rate=stats["error_rate"],
            timestamp=datetime.now()
        )
    except Exception as e:
        logger.error(f"获取统计信息失败: {str(e)}")
        raise

