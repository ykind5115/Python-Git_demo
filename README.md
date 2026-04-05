# RAG问答系统

一个基于检索增强生成（RAG）技术的智能问答系统，整合了MySQL QA系统和RAG系统，提供统一的API接口和Web界面。

## 项目简介

本项目包含两个独立的问答系统：
- **MySQL QA系统**: 基于MySQL+BM25检索，使用Redis缓存，适合快速查询常见问题
- **RAG QA系统**: 基于Milvus向量数据库，使用BGE-M3嵌入模型，支持多种检索策略，适合复杂查询

系统通过统一服务层实现智能路由，自动选择最优的问答系统。

## 技术栈

- **向量数据库**: Milvus
- **关系数据库**: MySQL
- **缓存**: Redis
- **嵌入模型**: BGE-M3
- **重排序**: BGE-Reranker
- **查询分类**: BERT
- **LLM**: DashScope API (通义千问)
- **文档处理**: Docling
- **API框架**: FastAPI
- **Web界面**: Streamlit

## 快速开始

### 1. 环境要求

- Python 3.8+
- Docker & Docker Compose (用于运行Milvus、MySQL、Redis)
- CUDA (可选，用于GPU加速)

### 2. 安装依赖

```bash
pip install -r requirements_export.txt
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env` 并填写配置：

```bash
cp .env.example .env
```

编辑 `.env` 文件，设置以下变量：
- `LLM_MODEL`: LLM模型名称
- `DASHSCOPE_API_KEY`: DashScope API密钥
- `DASHSCOPE_BASE_URL`: DashScope API地址

### 4. 启动基础设施

```bash
cd milvus_redis
docker-compose up -d
```

这将启动：
- Milvus (端口 19530)
- MySQL (端口 3306)
- Redis (端口 6379)

### 5. 配置数据库

编辑 `config.ini` 文件，配置数据库连接信息。

### 6. 启动API服务

```bash
python -m api.main
```

API服务将在 `http://localhost:8000` 启动。

### 7. 启动Web界面

```bash
streamlit run web/app.py
```

Web界面将在 `http://localhost:8501` 启动。

## 项目结构

```
RAG_system/
├── api/                    # FastAPI接口层
│   ├── main.py            # API主应用
│   ├── models.py          # 请求/响应模型
│   ├── middleware.py      # 中间件
│   └── routers/           # 路由模块
├── base/                   # 基础模块
│   ├── config.py         # 配置管理
│   ├── logger.py         # 日志系统
│   └── monitor.py        # 性能监控
├── rag_qa/                 # RAG问答系统
│   ├── core/             # 核心模块
│   │   ├── rag_system.py # RAG系统
│   │   ├── vector_store.py # 向量存储
│   │   └── ...
│   └── models/           # 模型文件
├── mysql_qa/               # MySQL问答系统
│   ├── db/               # 数据库客户端
│   ├── cache/             # 缓存客户端
│   └── retrieval/        # 检索模块
├── services/               # 服务层
│   ├── unified_qa_service.py # 统一问答服务
│   ├── llm_service.py     # LLM服务
│   └── cache_service.py  # 缓存服务
├── web/                    # Web界面
│   └── app.py            # Streamlit应用
├── exceptions/             # 异常定义
├── config.ini             # 配置文件
└── requirements_export.txt # 依赖列表
```

## API文档

启动API服务后，访问以下地址查看API文档：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### 主要端点

- `POST /api/v1/query` - 统一查询接口
- `POST /api/v1/mysql/query` - MySQL系统查询
- `POST /api/v1/rag/query` - RAG系统查询
- `GET /api/v1/health` - 健康检查
- `GET /api/v1/stats` - 系统统计

## 功能特性

### 1. 智能路由
- 自动选择最优的问答系统
- 优先使用MySQL系统（速度快）
- MySQL未找到答案时自动切换到RAG系统

### 2. 多种检索策略
- 直接检索
- 假设问题检索（HyDE）
- 子查询检索
- 回溯问题检索

### 3. 性能优化
- 查询结果缓存（Redis）
- 动态阈值计算
- 热门问答对自动更新

### 4. 监控和统计
- 查询统计
- 性能监控
- 错误追踪

## 开发指南

### 添加新的检索策略

1. 在 `rag_qa/core/rag_system.py` 中添加新的检索方法
2. 在 `rag_qa/core/strategy_selector.py` 中更新策略选择逻辑

### 扩展配置

在 `config.ini` 中添加新的配置项，在 `base/config.py` 中读取配置。

## 部署

### Docker部署

详见 `docs/deployment.md`

## 故障排查

### 常见问题

1. **Milvus连接失败**
   - 检查Milvus服务是否启动
   - 检查端口19530是否可访问

2. **MySQL连接失败**
   - 检查MySQL服务是否启动
   - 检查config.ini中的数据库配置

3. **LLM调用失败**
   - 检查.env文件中的API密钥
   - 检查网络连接

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License
