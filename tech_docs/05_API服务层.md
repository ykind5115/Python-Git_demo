# API 服务层

## 1. 模块概述

API 服务层基于 FastAPI 构建，提供 RESTful API 接口，支持同步查询、SSE 流式查询、用户认证、对话管理等功能。采用中间件模式实现日志记录和全局异常处理，通过依赖注入管理服务实例。

**源码位置**：`api/`

**核心文件**：

| 文件 | 职责 |
|------|------|
| `main.py` | FastAPI应用入口，CORS/中间件/路由注册 |
| `routers/query.py` | 查询路由（统一/MySQL/RAG + SSE流式） |
| `routers/health.py` | 健康检查 + 统计信息 |
| `routers/auth.py` | 用户注册/登录 |
| `routers/conversations.py` | 对话管理 + 多轮对话SSE |
| `middleware.py` | 日志中间件 + 全局异常处理 |
| `dependencies.py` | 依赖注入（UnifiedQAService单例） |
| `models.py` | Pydantic请求/响应模型 |

---

## 2. 应用入口（main.py）

### 2.1 FastAPI 应用配置

```python
app = FastAPI(title="RAG问答系统API", version="1.0.0")
```

### 2.2 配置项

| 配置 | 值 |
|------|------|
| CORS | `allow_origins=["*"]` |
| 中间件 | `logging_middleware` |
| 异常处理 | `exception_handler` |
| 路由 | query, health, auth, conversations |

### 2.3 启动事件

应用启动时记录配置信息到日志。

---

## 3. 查询路由（routers/query.py）

### 3.1 路由前缀

`/api/v1`

### 3.2 API 端点

| 端点 | 方法 | 功能 | 请求体 | 响应 |
|------|------|------|--------|------|
| `/query` | POST | 统一查询(同步) | `QueryRequest` | `QueryResponse` |
| `/query/stream` | POST | 统一查询(SSE流式) | `QueryRequest` | SSE事件流 |
| `/mysql/query` | POST | MySQL系统查询 | `QueryRequest` | `QueryResponse` |
| `/rag/query` | POST | RAG系统查询 | `QueryRequest` | `QueryResponse` |

### 3.3 SSE 流式输出实现

```python
@router.post("/query/stream")
async def query_stream(request: QueryRequest):
    service = get_unified_service()
    
    async def event_generator():
        for event in service.query_stream(
            query=request.query,
            source_filter=request.source_filter,
            system=request.system or "auto"
        ):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(event_generator(), media_type="text/event-stream")
```

### 3.4 SSE 事件格式

```json
data: {"type": "meta", "system_used": "mysql", "sources": []}

data: {"type": "token", "text": "深度学习是"}

data: {"type": "token", "text": "一种机器学习方法"}

data: {"type": "done", "processing_time": 1.23, "system_used": "rag", "full_answer": "深度学习是一种..."}

data: {"type": "error", "message": "服务暂时不可用"}
```

---

## 4. 健康检查路由（routers/health.py）

### 4.1 API 端点

| 端点 | 方法 | 功能 |
|------|------|------|
| `/api/v1/health` | GET | 健康检查(MySQL/Redis/Milvus) |
| `/api/v1/stats` | GET | 系统统计 |

### 4.2 健康检查内容

检查三个核心服务的连通性：
- MySQL：执行简单查询
- Redis：执行 PING 命令
- Milvus：检查集合是否存在

---

## 5. 认证路由（routers/auth.py）

### 5.1 API 端点

| 端点 | 方法 | 功能 |
|------|------|------|
| `/api/v1/auth/register` | POST | 用户注册 |
| `/api/v1/auth/login` | POST | 用户登录 |

---

## 6. 对话路由（routers/conversations.py）

### 6.1 路由前缀

`/api/v1/conversations`

### 6.2 API 端点

| 端点 | 方法 | 功能 | 认证 |
|------|------|------|------|
| `""` | GET | 获取对话列表 | JWT |
| `""` | POST | 创建新对话 | JWT |
| `/{conv_id}` | DELETE | 删除对话 | JWT |
| `/{conv_id}` | PUT | 更新对话标题 | JWT |
| `/{conv_id}/messages` | GET | 获取对话消息 | JWT |
| `/chat` | POST | 多轮对话流式SSE | JWT |
| `/chat/sync` | POST | 多轮对话同步 | JWT |

### 6.3 多轮对话 SSE 流程

```
1. 从Authorization Header提取JWT，验证用户身份
2. 如果请求中无conversation_id，自动创建新对话
3. 保存用户消息到messages表
4. 构建对话历史(build_chat_history)
5. 流式调用UnifiedQAService.query_stream
6. 保存助手回复到messages表
7. 返回chat_meta事件(含conversation_id)
```

### 6.4 认证机制

通过 `_get_user` 函数从 `Authorization: Bearer <token>` Header 提取 JWT 并验证。

---

## 7. 中间件（middleware.py）

### 7.1 日志中间件

```python
async def logging_middleware(request, call_next)
```

- 记录每个请求的方法、路径、状态码、耗时
- 在响应头添加 `X-Process-Time`

### 7.2 全局异常处理

```python
async def exception_handler(request, exc)
```

| 异常类型 | HTTP状态码 |
|----------|-----------|
| `RAGSystemError` / `MySQLQAError` / `VectorStoreError` | 503 |
| `LLMError` | 502 |
| `DatabaseConnectionError` | 503 |
| `ValueError` | 400 |
| 其他异常 | 500 |

---

## 8. 依赖注入（dependencies.py）

### 8.1 单例模式

```python
_unified_service = None

def get_unified_service() -> UnifiedQAService:
    global _unified_service
    if _unified_service is None:
        _unified_service = UnifiedQAService()
    return _unified_service
```

全局单例模式，确保 `UnifiedQAService` 只初始化一次，避免重复加载模型。

---

## 9. 数据模型（models.py）

### 9.1 Pydantic 模型

#### QueryRequest

```python
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    source_filter: Optional[List[str]] = None
    system: Optional[Literal["auto", "mysql", "rag"]] = None
```

#### QueryResponse

```python
class QueryResponse(BaseModel):
    answer: str
    system_used: str
    processing_time: float
    sources: Optional[List[str]] = None
    timestamp: datetime
```

#### HealthResponse

```python
class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    services: dict
```

#### StatsResponse

```python
class StatsResponse(BaseModel):
    total_queries: int
    mysql_queries: int
    rag_queries: int
    avg_processing_time: float
    error_rate: float
    timestamp: datetime
```

---

## 10. API 完整端点汇总

| 端点 | 方法 | 功能 |
|------|------|------|
| `/api/v1/query` | POST | 统一查询(同步) |
| `/api/v1/query/stream` | POST | 统一查询(SSE流式) |
| `/api/v1/mysql/query` | POST | MySQL系统查询 |
| `/api/v1/rag/query` | POST | RAG系统查询 |
| `/api/v1/health` | GET | 健康检查 |
| `/api/v1/stats` | GET | 系统统计 |
| `/api/v1/auth/register` | POST | 用户注册 |
| `/api/v1/auth/login` | POST | 用户登录 |
| `/api/v1/conversations` | GET | 获取对话列表 |
| `/api/v1/conversations` | POST | 创建新对话 |
| `/api/v1/conversations/{conv_id}` | DELETE | 删除对话 |
| `/api/v1/conversations/{conv_id}` | PUT | 更新对话标题 |
| `/api/v1/conversations/{conv_id}/messages` | GET | 获取对话消息 |
| `/api/v1/conversations/chat` | POST | 多轮对话SSE流式 |
| `/api/v1/conversations/chat/sync` | POST | 多轮对话同步 |
