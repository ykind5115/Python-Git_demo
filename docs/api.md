# API文档

## 基础信息

- **Base URL**: `http://localhost:8000`
- **API版本**: v1
- **文档地址**: http://localhost:8000/docs

## 认证

当前版本无需认证，生产环境建议添加API密钥认证。

## 端点列表

### 1. 统一查询

**POST** `/api/v1/query`

统一查询接口，自动选择MySQL或RAG系统。

**请求体**:
```json
{
  "query": "AI学科的课程大纲是什么？",
  "source_filter": ["ai"],
  "system": "auto"
}
```

**参数说明**:
- `query` (string, 必需): 用户查询问题
- `source_filter` (array, 可选): 学科过滤列表
- `system` (string, 可选): 使用的系统，可选值: "auto", "mysql", "rag"，默认"auto"

**响应**:
```json
{
  "answer": "AI学科的课程大纲包括...",
  "system_used": "rag",
  "processing_time": 1.23,
  "sources": ["ai"],
  "timestamp": "2024-01-01T12:00:00"
}
```

### 2. MySQL系统查询

**POST** `/api/v1/mysql/query`

直接使用MySQL QA系统查询。

**请求体**: 同统一查询

**响应**: 同统一查询

### 3. RAG系统查询

**POST** `/api/v1/rag/query`

直接使用RAG系统查询。

**请求体**: 同统一查询

**响应**: 同统一查询

### 4. 健康检查

**GET** `/api/v1/health`

检查系统健康状态。

**响应**:
```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00",
  "services": {
    "mysql": "ok",
    "redis": "ok",
    "milvus": "ok"
  }
}
```

### 5. 系统统计

**GET** `/api/v1/stats`

获取系统统计信息。

**响应**:
```json
{
  "total_queries": 1000,
  "mysql_queries": 600,
  "rag_queries": 400,
  "avg_processing_time": 1.5,
  "error_rate": 0.02,
  "timestamp": "2024-01-01T12:00:00"
}
```

## 错误处理

API使用标准HTTP状态码：

- `200`: 成功
- `400`: 请求参数错误
- `500`: 服务器内部错误
- `503`: 服务不可用

错误响应格式：
```json
{
  "error": "ErrorType",
  "message": "错误信息",
  "detail": "详细说明",
  "path": "/api/v1/query"
}
```

## 示例代码

### Python

```python
import requests

url = "http://localhost:8000/api/v1/query"
payload = {
    "query": "AI学科的课程大纲是什么？",
    "system": "auto"
}

response = requests.post(url, json=payload)
result = response.json()
print(result["answer"])
```

### cURL

```bash
curl -X POST "http://localhost:8000/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "AI学科的课程大纲是什么？",
    "system": "auto"
  }'
```

