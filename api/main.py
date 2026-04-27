"""
FastAPI主应用
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from api.routers import query, health, auth, conversations
from api.middleware import logging_middleware, exception_handler
from base import logger, Config
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 创建FastAPI应用
app = FastAPI(
    title="RAG问答系统API",
    description="统一的RAG和MySQL问答系统API接口",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 添加中间件
app.middleware("http")(logging_middleware)

# 注册异常处理器
app.add_exception_handler(Exception, exception_handler)

# 注册路由
app.include_router(query.router)
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(conversations.router)


@app.get("/", summary="根路径")
async def root():
    """API根路径"""
    return {
        "message": "RAG问答系统API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health"
    }


@app.on_event("startup")
async def startup_event():
    """应用启动事件"""
    logger.info("RAG问答系统API启动")
    config = Config()
    logger.info(f"配置加载完成，Milvus: {config.MILVUS_HOST}:{config.MILVUS_PORT}")


@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭事件"""
    logger.info("RAG问答系统API关闭")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

