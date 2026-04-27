# MySQL 问答系统

## 1. 模块概述

MySQL 问答系统是 EduRAG 双引擎架构中的"快路径"引擎，基于 MySQL 存储的问答对，使用 BM25 关键词检索实现常见问题的快速匹配。系统采用动态阈值机制避免固定阈值的局限性，并通过 Redis 缓存 + 热门自适应机制提升查询效率。

**源码位置**：`mysql_qa/`

**核心文件**：

| 文件 | 职责 |
|------|------|
| `main.py` | MySQL QA系统主程序，对外提供query接口 |
| `retrieval/bm25_search.py` | BM25检索引擎，动态阈值计算 |
| `db/mysql_client.py` | MySQL数据库客户端 |
| `cache/redis_client.py` | Redis缓存客户端 |
| `utils/preprocess.py` | 预处理工具 |

---

## 2. 系统主程序（main.py）

### 2.1 类定义

```python
class MySQLQASystem:
    def __init__(self)
```

初始化 `MySQLClient`、`RedisClient`、`BM25Search`。

### 2.2 核心方法

```python
def query(self, query) -> dict
```

- 调用 `BM25Search.search(query, threshold=0.53)`
- 找到答案则返回，否则返回 `"SQL未找到答案"`

### 2.3 交互模式

支持 CLI 交互式问答循环，输入 `exit` 退出。

---

## 3. BM25 检索引擎（bm25_search.py）

### 3.1 类定义

```python
class BM25Search:
    def __init__(self, redis_client, mysql_client)
```

### 3.2 检索流程

```
用户查询
    |
    v
1. 检查Redis答案缓存 (answer:{query})
    |
    +-- 命中 --> 直接返回缓存答案
    |
    +-- 未命中 --> 继续
    |
    v
2. Jieba分词
    |
    v
3. BM25Okapi计算分数
    |
    v
4. Softmax归一化
    |
    v
5. 最高分 >= 动态阈值?
    |
    +-- 是 --> 返回答案 + 缓存到Redis + freq+1
    +-- 否 --> 返回None
```

### 3.3 动态阈值计算

```python
def _calculate_dynamic_threshold(self) -> float
```

**算法流程**：

1. 对 MySQL 中所有问题，用 BM25 计算每个问题与自身的匹配分数
2. 对所有自匹配分数做 Softmax 归一化
3. 取所有自匹配分数中的最低值作为动态阈值
4. 默认阈值：0.53

**为什么不用固定阈值？**

- 不同领域的问题，BM25 分数分布差异大
- 固定阈值太高→召回率低，很多匹配到的问题被过滤
- 固定阈值太低→误匹配多，返回不相关答案
- 动态阈值自适应调整，保证每个问题都有合理的匹配标准

### 3.4 热门自适应机制

```python
def _update_top_qa_by_freq(self)
```

- 每N次查询（`cache_update_interval`，默认100次）触发缓存更新
- 从 MySQL 按 `freq` 降序获取前1000条热门问答对
- 更新 Redis 中的 BM25 语料
- 重新计算动态阈值
- 形成正反馈循环：热门问题越查越快

### 3.5 关键方法

| 方法 | 功能 |
|------|------|
| `_load_data()` | Redis优先加载原始/分词问题，miss则从MySQL加载并缓存 |
| `_calculate_dynamic_threshold()` | 计算动态阈值（Softmax归一化的自匹配最低分） |
| `_update_top_qa_by_freq()` | 按频率更新Redis缓存中的热门问答 |
| `search(query, threshold)` | 核心检索：缓存检查→分词→BM25打分→Softmax→阈值判断 |

---

## 4. MySQL 客户端（mysql_client.py）

### 4.1 类定义

```python
class MySQLClient:
    def __init__(self)
```

连接参数从 `Config` 读取，使用 PyMySQL，`autocommit=False`。

### 4.2 QA 表结构

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | INT AUTO_INCREMENT | 主键 |
| `category` | VARCHAR(20) | 问题类别 |
| `question` | VARCHAR(1000) | 问题文本 |
| `answer` | VARCHAR(1000) | 答案文本 |
| `freq` | INT DEFAULT 0 | 命中次数（热门排序依据） |

### 4.3 关键方法

| 方法 | 功能 |
|------|------|
| `create_table(table_name)` | 创建(id, category, question, answer)表 |
| `insert_data(csv_path, table_name)` | 从CSV批量插入数据 |
| `fetch_questions(table_name)` | 获取所有非空问题文本列表 |
| `fetch_answer(question, table_name)` | 按问题精确匹配查询答案(TRIM去空格) |
| `add_freq_column(table_name)` | 添加freq字段(INT DEFAULT 0) |
| `update_freq_by_question(question, table_name)` | 命中次数+1 |
| `get_top_by_freq(table_name, limit)` | 按freq降序获取高频QA对 |
| `close()` | 关闭连接 |

---

## 5. Redis 客户端（redis_client.py）

### 5.1 类定义

```python
class RedisClient:
    def __init__(self)
```

连接参数从 `Config` 读取，`decode_responses=True`。

### 5.2 缓存键设计

| 键模式 | 值类型 | 说明 |
|--------|--------|------|
| `qa_original_questions` | JSON List | 原始问题列表 |
| `qa_tokenized_questions` | JSON List | 分词后问题列表 |
| `answer:{query}` | String/JSON | 单个查询的答案缓存 |

### 5.3 关键方法

| 方法 | 功能 |
|------|------|
| `set_data(key, value)` | JSON序列化后存储 |
| `get_data(key)` | 获取并JSON反序列化 |
| `get_answer(query)` | 以`answer:{query}`为key获取答案，兼容JSON和纯字符串 |

---

## 6. 数据流转全景

```
[CSV文件] --pandas--> [MySQL rag_table] --Jieba--> [分词语料] --BM25--> [Redis缓存]

[用户查询]
    |
    v
[Redis答案缓存] --命中--> 直接返回
    |
    +--未命中
    |
    v
[Jieba分词] --> [BM25Okapi计算] --> [Softmax归一化] --> [阈值判断]
    |                                                        |
    +-- 超阈值 --> 返回答案 + 缓存 + freq+1                  |
    +-- 未超阈值 --> 返回None(触发RAG降级)  <----------------+
```

---

## 7. 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MYSQL_HOST` | 127.0.0.1 | MySQL主机 |
| `MYSQL_PORT` | 3306 | MySQL端口 |
| `MYSQL_USER` | root | MySQL用户 |
| `MYSQL_PASSWORD` | 123456 | MySQL密码 |
| `MYSQL_DATABASE` | rag_db | MySQL数据库 |
| `REDIS_HOST` | localhost | Redis主机 |
| `REDIS_PORT` | 6379 | Redis端口 |
| `REDIS_PASSWORD` | 1234 | Redis密码 |
| `REDIS_DB` | 0 | Redis数据库编号 |
| `cache_update_interval` | 100 | 缓存更新间隔（查询次数） |
