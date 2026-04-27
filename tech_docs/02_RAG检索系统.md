# RAG 检索系统

## 1. 模块概述

RAG 检索系统是 EduRAG 的核心引擎，负责对用户的专业咨询类查询进行语义检索和答案生成。系统基于 Milvus 向量数据库 + BGE-M3 混合嵌入 + CrossEncoder 重排序构建，支持四种自适应检索策略。

**源码位置**：`rag_qa/core/`

**核心文件**：

| 文件 | 职责 |
|------|------|
| `rag_system.py` | RAG系统核心，编排分类→策略→检索→生成全流程 |
| `vector_store.py` | Milvus向量存储，混合检索+重排序 |
| `strategy_selector.py` | 四策略选择器，LLM动态选择检索策略 |
| `query_classifier.py` | BERT查询分类器，通用知识vs专业咨询 |
| `document_processor.py` | Docling文档处理器，多格式解析+层级切分 |
| `document_processor_docling.py` | Docling单文件处理器 |
| `prompts.py` | Prompt模板集合 |

**数据摄取入口**：`rag_qa/main.py` — 文档加载→分块→嵌入→入库的完整流水线

---

## 2. RAG 系统核心（rag_system.py）

### 2.1 类定义

```python
class RAGSystem:
    def __init__(self, vector_store, llm)
```

- `vector_store`：`VectorStore` 实例，负责向量检索
- `llm`：LLM 调用函数（来自 `LLMService`）

### 2.2 核心流程

```
用户查询
    |
    v
QueryClassifier.predict_category(query)
    |
    +-- "通用知识" --> 直接LLM回答（跳过检索）
    +-- "专业咨询" --> StrategySelector.select_strategy(query)
                            |
                            +-- "直接检索"     --> vector_store.hybrid_search_with_rerank(query)
                            +-- "假设问题检索" --> _retrieve_with_hyde(query)
                            +-- "子查询检索"   --> _retrieve_with_subqueries(query)
                            +-- "回溯问题检索" --> _retrieve_with_backtracking(query)
                            |
                            v
                    retrieve_and_merge(query, strategy)
                            |
                            v
                    拼接上下文 + Prompt --> LLM生成答案
```

### 2.3 关键方法

| 方法 | 功能 | 核心逻辑 |
|------|------|----------|
| `generate_answer(query, source_filter)` | 同步生成答案 | 分类→策略→检索→拼上下文→LLM生成 |
| `generate_answer_stream(query, source_filter)` | 流式生成答案 | 同上，但以yield逐token输出 |
| `retrieve_and_merge(query, source_filter, strategy)` | 检索并合并 | 根据策略名分发检索，截取前`CANDIDATE_M`个文档 |
| `_retrieve_with_hyde(query)` | HyDE检索 | LLM生成假设答案→用假设答案检索 |
| `_retrieve_with_subqueries(query)` | 子查询检索 | LLM拆分子查询→分别检索→去重合并 |
| `_retrieve_with_backtracking(query)` | 回溯问题检索 | LLM简化查询→用简化问题检索 |
| `_iter_llm_stream(prompt_input)` | LLM流式适配 | 适配stream_tokens方法，否则退化为一次性调用 |

### 2.4 策略名称映射

| 策略名称 | 内部方法 | 适用场景 |
|----------|----------|----------|
| `"直接检索"` | `hybrid_search_with_rerank(query)` | 意图明确的特定信息查询 |
| `"假设问题检索"` | `_retrieve_with_hyde(query)` | 抽象查询，直接检索效果差 |
| `"子查询检索"` | `_retrieve_with_subqueries(query)` | 涉及多实体/多方面的复杂查询 |
| `"回溯问题检索"` | `_retrieve_with_backtracking(query)` | 复杂查询需简化后才能有效检索 |

---

## 3. 向量存储（vector_store.py）

### 3.1 类定义

```python
class VectorStore:
    def __init__(self, collection_name, host, port, database)
```

### 3.2 Milvus Schema 设计

| 字段 | 类型 | 说明 |
|------|------|------|
| `pk` | INT64 (auto_id) | 主键 |
| `dense_vector` | FLOAT_VECTOR | BGE-M3稠密向量 |
| `sparse_vector` | SPARSE_FLOAT_VECTOR | BGE-M3稀疏向量 |
| `text` | VARCHAR(8192) | 文本内容 |
| `source` | VARCHAR(256) | 来源标识(ai/java/test等) |
| `file_path` | VARCHAR(2048) | 源文件路径 |
| `chunk_id` | VARCHAR(2048) | 块唯一标识 |

### 3.3 索引配置

- 稠密向量：`AUTOINDEX` + `COSINE` 距离
- 稀疏向量：`SPARSE_INVERTED_INDEX` + `IP` 距离

### 3.4 混合检索+重排序流程

```
1. BGE-M3编码查询 -> 稠密向量 + 稀疏向量
2. Milvus Hybrid Search:
   - 稠密向量搜索 (COSINE) + 稀疏向量搜索 (IP)
   - WeightedRanker(1.0, 1.0) 融合
   - 初始召回量: max(k*8, 32)
   - 若hybrid失败，退化到纯稠密向量检索
3. CrossEncoder重排序:
   - 对top max(k*6, 24)个候选做query-passage对打分
   - 按分数降序排列，取top k
4. 返回Document列表
```

### 3.5 关键方法

| 方法 | 功能 |
|------|------|
| `_ensure_milvus_database(host, port, db_name)` | 确保Milvus自定义数据库存在，不存在则创建 |
| `_create_or_load_collection()` | 检查集合是否存在，不存在则警告 |
| `_infer_search_schema()` | 自动推断集合中的稠密/稀疏向量字段名、文本字段名、source字段名 |
| `_encode_query_dense(query)` | 将查询文本编码为稠密向量 |
| `hybrid_search_with_rerank(query, k, source_filter)` | 核心检索方法：编码→过滤→混合检索→重排序→返回TopK |

### 3.6 Source 过滤

支持按学科来源过滤，生成 Milvus 过滤表达式：

```python
# source_filter=["ai", "java"] -> 'source in ["ai", "java"]'
```

### 3.7 降级策略

- Hybrid Search 失败时，自动退化到纯稠密向量检索
- 集合不存在时，给出警告而非报错

---

## 4. 策略选择器（strategy_selector.py）

### 4.1 类定义

```python
class StrategySelector:
    def __init__(self)
```

初始化 `LLMService` 和策略选择 Prompt 模板。

### 4.2 选择逻辑

```python
def select_strategy(self, query) -> str
```

1. 将 query 填入 Prompt 模板
2. 调用 LLM（temperature=0.1，低随机性）
3. LLM 从四种策略中选择一种
4. 失败时默认返回 `"直接检索"`

### 4.3 四种策略说明

| 策略 | 原理 | 适用场景 | 示例查询 |
|------|------|----------|----------|
| 直接检索 | 直接用查询向量检索 | 明确、具体的问题 | "什么是梯度下降" |
| HyDE | LLM生成假设答案→用假设答案检索 | 抽象、模糊的问题 | "如何入门AI" |
| 子查询 | 拆分为多个子查询→分别检索→去重合并 | 多方面、多实体的问题 | "比较BERT和GPT的区别" |
| 回溯问题 | LLM简化复杂查询→用简化问题检索 | 包含冗余信息的复杂问题 | "我是一名大三学生想转行AI应该怎么学" |

---

## 5. 查询分类器（query_classifier.py）

### 5.1 类定义

```python
class QueryClassifier:
    def __init__(self, model_path=None)
```

### 5.2 模型配置

- **基础模型**：BERT-base-Chinese
- **分类标签**：`{"通用知识": 0, "专业咨询": 1}`
- **设备选择**：优先 CUDA，否则 CPU
- **最大序列长度**：128

### 5.3 关键方法

| 方法 | 功能 |
|------|------|
| `load_model()` | 从model_path加载已训练模型，否则从BERT_MODEL_PATH初始化新模型(num_labels=2) |
| `preprocess_data(texts, labels)` | BERT分词(max_length=128)，标签映射 |
| `train_model(data_file)` | 完整训练流程：加载JSON数据→划分训练/验证集→Trainer训练(3 epochs)→评估 |
| `predict_category(query)` | 推理：分词→模型前向→argmax→返回"通用知识"或"专业咨询" |
| `evaluate_model(texts, labels)` | 输出classification_report和混淆矩阵 |

### 5.4 训练数据

- **数据文件**：`rag_qa/classify_data/model_generic_5000.json`
- **数据量**：5000条标注数据
- **训练参数**：3 epochs，BERT标准微调流程

### 5.5 路由决策

```
查询 -> BERT分类器
    |
    +-- "通用知识" -> 直接LLM回答（跳过检索，节省资源）
    +-- "专业咨询" -> 走完整RAG流程
```

---

## 6. 文档处理器

### 6.1 DoclingProcessor（document_processor.py）

```python
class DoclingProcessor:
    def __init__(self)
```

- 初始化 `DocumentConverter` 和 `HierarchicalChunker(max_tokens=PARENT_CHUNK_SIZE, merge_peers=True)`

**核心方法**：

```python
def load_and_process(self, directory_path: str) -> List[Document]
```

- 遍历目录，支持 `.pdf/.docx/.pptx/.md/.png/.jpg`
- 用 Docling 转换 + 层级切分
- 提取元数据：source, file_path, heading_path, page_numbers 等
- 返回 LangChain Document 列表

### 6.2 Docling单文件处理器（document_processor_docling.py）

| 函数 | 功能 |
|------|------|
| `process_multimodal_pdf(file_path)` | 单文件处理：DocumentConverter转换→HierarchicalChunker切分→提取metadata |
| `extract_chunk_metadata(chunk, file_path, chunk_id)` | 提取chunk_id、source、页码、headings等元数据 |

---

## 7. Prompt 模板（prompts.py）

### 7.1 类定义

```python
class RAGPrompts:
```

全静态方法，提供各类 Prompt 模板。

### 7.2 Prompt 列表

| 方法 | 输入变量 | 用途 |
|------|----------|------|
| `rag_prompt()` | context, question, phone | 主RAG回答Prompt，基于上下文回答，无法回答时提供客服电话 |
| `hyde_prompt()` | query | 生成假设答案用于HyDE检索 |
| `subquery_prompt()` | query | 将复杂查询分解为子查询(每行一个) |
| `backtracking_prompt()` | query | 将复杂查询简化为更基础的问题 |

---

## 8. 数据摄取主程序（rag_qa/main.py）

### 8.1 完整流水线

```
run_ingestion(data_dir, source, chunk_size, chunk_overlap, batch_size, collection_name)
    |
    v
1. load_mdx_files(directory) / load_pdf_files(directory)  -- 加载文档
2. chunk_text(text, chunk_size=300, chunk_overlap=50)      -- 分块
3. chunk_documents(docs, chunk_size, chunk_overlap)         -- 批量分块+附加元数据
4. 加载 BGE-M3 EmbeddingFunction                           -- 加载嵌入模型
5. embed_chunks(chunks, embedding_fn, batch_size=32)        -- 批量嵌入
6. insert_to_milvus(client, collection_name, data, batch_size=100)  -- 批量入库
```

### 8.2 分块算法

```python
def chunk_text(text, chunk_size=300, chunk_overlap=50):
```

- 按字符数切分
- 优先在换行符处断句（`rfind("\n")`，需超过 chunk_size 的一半位置）
- 保留重叠区域

### 8.3 CLI 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_dir` | 必填 | 数据目录 |
| `--source` | 必填 | 来源标识 |
| `--chunk_size` | 300 | 子块大小 |
| `--chunk_overlap` | 50 | 重叠字符数 |
| `--batch_size` | 32 | 嵌入批大小 |
| `--collection` | edurag_final | Milvus集合名 |

### 8.4 两层分片策略

| 层级 | 大小 | 用途 |
|------|------|------|
| 父块（Parent Chunk） | 1200字符 | Docling层级切分的 max_tokens 参数，保留文档物理结构 |
| 子块（Child Chunk） | 300字符，重叠50字符 | 实际存入 Milvus 的检索单元，粒度更细，检索精度更高 |
