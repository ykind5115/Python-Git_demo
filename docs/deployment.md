# 部署指南

## Docker部署

### 1. 构建镜像

```bash
docker build -t rag-system:latest .
```

### 2. 使用Docker Compose

编辑 `docker-compose.yml`，配置环境变量和端口。

启动所有服务：
```bash
docker-compose up -d
```

### 3. 查看日志

```bash
docker-compose logs -f
```

## 生产环境配置

### 1. 环境变量

设置以下环境变量：
- `LLM_MODEL`: LLM模型名称
- `DASHSCOPE_API_KEY`: API密钥
- `DASHSCOPE_BASE_URL`: API地址
- `ENV`: 环境类型（production）

### 2. 配置文件

编辑 `config.ini`，配置生产环境的数据库连接。

### 3. 反向代理

使用Nginx作为反向代理：

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### 4. 进程管理

使用systemd或supervisor管理进程。

## 监控

### 健康检查

定期访问 `/api/v1/health` 端点检查服务状态。

### 日志

日志文件位置：`logs/app.log`

### 性能监控

访问 `/api/v1/stats` 查看系统统计信息。

## 备份和恢复

### 数据库备份

```bash
# MySQL备份
mysqldump -u root -p rag_db > backup.sql

# Redis备份
redis-cli SAVE
```

### 恢复

```bash
# MySQL恢复
mysql -u root -p rag_db < backup.sql
```

