"""
API中间件：日志、错误处理等
"""
import time
import traceback
from fastapi import Request, status
from fastapi.responses import JSONResponse
from base import logger
from exceptions import RAGSystemError, MySQLQAError, VectorStoreError, LLMError, DatabaseConnectionError


async def logging_middleware(request: Request, call_next):
    """请求日志中间件"""
    start_time = time.time()
    
    # 记录请求信息
    logger.info(f"收到请求: {request.method} {request.url.path}")
    
    try:
        response = await call_next(request)
        process_time = time.time() - start_time
        
        # 记录响应信息
        logger.info(
            f"请求完成: {request.method} {request.url.path} - "
            f"状态码: {response.status_code} - 耗时: {process_time:.3f}s"
        )
        
        # 添加处理时间到响应头
        response.headers["X-Process-Time"] = str(process_time)
        return response
    except Exception as e:
        process_time = time.time() - start_time
        logger.error(
            f"请求失败: {request.method} {request.url.path} - "
            f"错误: {str(e)} - 耗时: {process_time:.3f}s"
        )
        raise


async def exception_handler(request: Request, exc: Exception):
    """全局异常处理"""
    error_type = type(exc).__name__
    error_message = str(exc)
    error_traceback = traceback.format_exc()
    
    # 记录详细错误信息
    logger.error(f"异常类型: {error_type}, 错误信息: {error_message}")
    logger.debug(f"错误堆栈:\n{error_traceback}")
    
    # 根据异常类型返回不同的状态码
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_detail = "内部服务器错误"
    
    if isinstance(exc, (RAGSystemError, MySQLQAError, VectorStoreError)):
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        error_detail = "服务暂时不可用"
    elif isinstance(exc, LLMError):
        status_code = status.HTTP_502_BAD_GATEWAY
        error_detail = "LLM服务错误"
    elif isinstance(exc, DatabaseConnectionError):
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        error_detail = "数据库连接错误"
    elif isinstance(exc, ValueError):
        status_code = status.HTTP_400_BAD_REQUEST
        error_detail = "请求参数错误"
    
    return JSONResponse(
        status_code=status_code,
        content={
            "error": error_type,
            "message": error_message,
            "detail": error_detail,
            "path": str(request.url.path)
        }
    )

