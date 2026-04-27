"""
数据摄取流水线：将本地文档分块、向量化并存入 Milvus。

用法:
    python -m rag_qa.main --data_dir data/langchain --source langchain
    python -m rag_qa.main --data_dir data/langchain --source langchain --batch_size 32
"""
import argparse
import os
import re
import sys
import time
from typing import Dict, List, Optional

from base import logger, Config

conf = Config()


def load_mdx_files(directory: str) -> List[Dict[str, str]]:
    """递归扫描目录，读取 .mdx / .md 文件，返回 [{path, content, source}, ...]。"""
    docs = []
    for root, _, files in os.walk(directory):
        for fname in files:
            if not fname.lower().endswith((".mdx", ".md")):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                if content.strip():
                    docs.append({
                        "path": fpath,
                        "content": content,
                        "source": os.path.basename(directory),
                    })
            except Exception as e:
                logger.warning(f"读取文件失败 {fpath}: {e}")
    logger.info(f"从 {directory} 加载了 {len(docs)} 个文档文件")
    return docs


def load_pdf_files(directory: str) -> List[Dict[str, str]]:
    """递归扫描目录，读取 .pdf 文件（使用 Docling），返回 [{path, content, source}, ...]。"""
    try:
        from docling.document_converter import DocumentConverter
        from docling.chunking import HierarchicalChunker
    except ImportError:
        logger.error("Docling 未安装，无法处理 PDF 文件。请安装: pip install docling")
        return []

    converter = DocumentConverter()
    chunker = HierarchicalChunker(
        max_tokens=conf.PARENT_CHUNK_SIZE,
        merge_peers=True,
    )
    docs = []
    for root, _, files in os.walk(directory):
        for fname in files:
            if not fname.lower().endswith(".pdf"):
                continue
            fpath = os.path.join(root, fname)
            try:
                logger.info(f"Docling 解析 PDF: {fpath}")
                result = converter.convert(fpath)
                docling_chunks = chunker.chunk(result.document)
                for chunk in docling_chunks:
                    text = chunk.text if hasattr(chunk, "text") else str(chunk)
                    if text.strip():
                        docs.append({
                            "path": fpath,
                            "content": text,
                            "source": os.path.basename(directory),
                        })
            except Exception as e:
                logger.error(f"Docling 处理 {fpath} 失败: {e}")
    logger.info(f"从 {directory} 加载了 {len(docs)} 个 PDF 文档块")
    return docs


def chunk_text(
    text: str,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> List[str]:
    """按字符数分块，保留重叠。"""
    if not text or not text.strip():
        return []
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if end < len(text):
            boundary = chunk.rfind("\n")
            if boundary > chunk_size // 2:
                chunk = chunk[:boundary]
                end = start + boundary
        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)
        start = end - chunk_overlap
        if start <= 0 and end >= len(text):
            break
    return chunks


def chunk_documents(
    docs: List[Dict[str, str]],
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> List[Dict]:
    """将文档列表分块，返回 [{text, source, file_path, chunk_id}, ...]。"""
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["content"], chunk_size, chunk_overlap)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": doc.get("source", ""),
                "file_path": doc.get("path", ""),
                "chunk_id": f"{doc.get('path', 'doc')}_{i}",
            })
    logger.info(f"分块完成: {len(docs)} 个文档 -> {len(all_chunks)} 个文本块")
    return all_chunks


def create_collection(client, collection_name: str, dense_dim: int):
    """创建 Milvus 集合，schema 与 VectorStore 的 _infer_search_schema 兼容。"""
    from pymilvus import CollectionSchema, FieldSchema, DataType

    if client.has_collection(collection_name):
        logger.info(f"集合 {collection_name} 已存在，跳过创建")
        return

    pk = FieldSchema(
        name="pk",
        dtype=DataType.INT64,
        is_primary=True,
        auto_id=True,
    )
    dense_vec = FieldSchema(
        name="dense_vector",
        dtype=DataType.FLOAT_VECTOR,
        dim=dense_dim,
    )
    sparse_vec = FieldSchema(
        name="sparse_vector",
        dtype=DataType.SPARSE_FLOAT_VECTOR,
    )
    text_field = FieldSchema(
        name="text",
        dtype=DataType.VARCHAR,
        max_length=8192,
    )
    source_field = FieldSchema(
        name="source",
        dtype=DataType.VARCHAR,
        max_length=256,
    )
    file_path_field = FieldSchema(
        name="file_path",
        dtype=DataType.VARCHAR,
        max_length=2048,
    )
    chunk_id_field = FieldSchema(
        name="chunk_id",
        dtype=DataType.VARCHAR,
        max_length=2048,
    )

    schema = CollectionSchema(
        fields=[pk, dense_vec, sparse_vec, text_field, source_field, file_path_field, chunk_id_field],
        description="RAG知识库向量集合",
    )

    client.create_collection(
        collection_name=collection_name,
        schema=schema,
    )

    from pymilvus.milvus_client.index import IndexParams

    index_params = IndexParams()
    index_params.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
    index_params.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
    client.create_index(
        collection_name=collection_name,
        index_params=index_params,
    )

    logger.info(f"集合 {collection_name} 创建成功，dense_dim={dense_dim}")


def embed_chunks(
    chunks: List[Dict],
    embedding_fn,
    batch_size: int = 32,
) -> List[Dict]:
    """对文本块批量生成 BGE-M3 嵌入（稠密+稀疏），返回带嵌入的数据。"""
    texts = [c["text"] for c in chunks]
    total = len(texts)
    all_dense = []
    all_sparse = []

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        logger.info(f"嵌入进度: {min(i + batch_size, total)}/{total}")
        try:
            if hasattr(embedding_fn, "encode_documents"):
                enc = embedding_fn.encode_documents(batch)
            else:
                enc = embedding_fn(batch)

            if isinstance(enc, dict):
                dense = enc.get("dense")
                sparse = enc.get("sparse")
            else:
                dense = enc
                sparse = None

            if hasattr(dense, "tolist"):
                dense = dense.tolist()
            else:
                dense = [list(d) for d in dense]
            all_dense.extend(dense)

            if sparse is not None:
                if hasattr(sparse, "tolist"):
                    sparse = sparse.tolist()
                if isinstance(sparse, list) and len(sparse) > 0:
                    all_sparse.extend(sparse)
                else:
                    all_sparse.extend([None] * len(batch))
            else:
                all_sparse.extend([None] * len(batch))

        except Exception as e:
            logger.error(f"嵌入批次 {i}-{i + batch_size} 失败: {e}")
            all_dense.extend([None] * len(batch))
            all_sparse.extend([None] * len(batch))

    results = []
    for idx, chunk in enumerate(chunks):
        if all_dense[idx] is None:
            continue
        results.append({
            **chunk,
            "dense_vector": all_dense[idx],
            "sparse_vector": all_sparse[idx],
        })

    logger.info(f"嵌入完成: {len(results)}/{total} 个文本块成功生成向量")
    return results


def insert_to_milvus(client, collection_name: str, data: List[Dict], batch_size: int = 100):
    """将带嵌入的数据批量插入 Milvus。"""
    if not data:
        logger.warning("没有数据需要插入")
        return

    total = len(data)
    inserted = 0

    for i in range(0, total, batch_size):
        batch = data[i : i + batch_size]
        rows = []
        for item in batch:
            row = {
                "dense_vector": item["dense_vector"],
                "text": item["text"],
                "source": item.get("source", ""),
                "file_path": item.get("file_path", ""),
                "chunk_id": item.get("chunk_id", ""),
            }
            if item.get("sparse_vector") is not None:
                row["sparse_vector"] = item["sparse_vector"]
            rows.append(row)

        try:
            client.insert(
                collection_name=collection_name,
                data=rows,
            )
            inserted += len(rows)
            logger.info(f"插入进度: {inserted}/{total}")
        except Exception as e:
            logger.error(f"插入批次 {i}-{i + batch_size} 失败: {e}")

    logger.info(f"数据插入完成: 共插入 {inserted} 条记录到 {collection_name}")


def run_ingestion(
    data_dir: str,
    source: Optional[str] = None,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
    batch_size: int = 32,
    collection_name: Optional[str] = None,
):
    """执行完整的数据摄取流水线。"""
    start_time = time.time()

    if source is None:
        source = os.path.basename(data_dir)
    if collection_name is None:
        collection_name = conf.MILVUS_COLLECTION_NAME

    logger.info("=" * 60)
    logger.info("开始数据摄取流水线")
    logger.info(f"  数据目录: {data_dir}")
    logger.info(f"  来源标识: {source}")
    logger.info(f"  目标集合: {collection_name}")
    logger.info(f"  分块大小: {chunk_size}, 重叠: {chunk_overlap}")
    logger.info("=" * 60)

    # Step 1: 加载文档
    logger.info("[Step 1/5] 加载文档...")
    docs = load_mdx_files(data_dir)
    pdf_docs = load_pdf_files(data_dir)
    docs.extend(pdf_docs)

    if not docs:
        logger.error("未加载到任何文档，请检查数据目录")
        return

    for doc in docs:
        doc["source"] = source

    # Step 2: 分块
    logger.info("[Step 2/5] 文档分块...")
    chunks = chunk_documents(docs, chunk_size, chunk_overlap)
    if not chunks:
        logger.error("分块结果为空")
        return

    # Step 3: 加载嵌入模型
    logger.info("[Step 3/5] 加载 BGE-M3 嵌入模型...")
    from milvus_model.hybrid import BGEM3EmbeddingFunction

    device_str = conf.torch_device_for_inference()
    use_fp16 = conf.use_fp16_for_inference()

    bge_resolved = os.path.abspath(conf.BGE_M3_MODEL_PATH)
    bge_model_name = bge_resolved if os.path.isdir(bge_resolved) else "BAAI/bge-m3"

    embedding_fn = BGEM3EmbeddingFunction(
        model_name=bge_model_name,
        use_fp16=use_fp16,
        device=device_str,
    )
    dense_dim = embedding_fn.dim["dense"]
    logger.info(f"BGE-M3 加载成功, dense_dim={dense_dim}, device={device_str}")

    # Step 4: 生成嵌入
    logger.info("[Step 4/5] 生成向量嵌入...")
    embedded_data = embed_chunks(chunks, embedding_fn, batch_size)
    if not embedded_data:
        logger.error("嵌入生成失败")
        return

    # Step 5: 创建集合并插入数据
    logger.info("[Step 5/5] 写入 Milvus...")
    from pymilvus import MilvusClient

    _ensure_milvus_database(conf.MILVUS_HOST, conf.MILVUS_PORT, conf.MILVUS_DATABASE_NAME)

    client = MilvusClient(
        uri=f"http://{conf.MILVUS_HOST}:{conf.MILVUS_PORT}",
        db_name=conf.MILVUS_DATABASE_NAME,
    )

    create_collection(client, collection_name, dense_dim)
    insert_to_milvus(client, collection_name, embedded_data)

    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info(f"数据摄取完成! 耗时: {elapsed:.1f}s")
    logger.info(f"  文档数: {len(docs)}")
    logger.info(f"  文本块数: {len(chunks)}")
    logger.info(f"  成功向量化: {len(embedded_data)}")
    logger.info(f"  目标集合: {collection_name}")
    logger.info("=" * 60)


def _ensure_milvus_database(host: str, port, db_name: str) -> None:
    from pymilvus import MilvusClient

    name = (db_name or "").strip()
    if not name or name.lower() == "default":
        return
    uri = f"http://{host}:{port}"
    admin = MilvusClient(uri=uri)
    try:
        if hasattr(admin, "list_databases"):
            if name in admin.list_databases():
                return
        if hasattr(admin, "create_database"):
            logger.info("Milvus 中不存在库 %s，正在创建...", name)
            admin.create_database(db_name=name)
    except Exception as e:
        err = str(e).lower()
        if "already" in err or "exist" in err:
            return
        raise RuntimeError(f"无法创建或校验 Milvus 数据库 {name!r}：{e}") from e


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG 数据摄取流水线")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/langchain",
        help="本地知识库目录路径",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="来源标识（默认使用目录名）",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=300,
        help="文本分块大小（字符数）",
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=50,
        help="分块重叠大小（字符数）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="嵌入批量大小",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Milvus 集合名（默认使用配置文件中的值）",
    )
    args = parser.parse_args()

    run_ingestion(
        data_dir=args.data_dir,
        source=args.source,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
        collection_name=args.collection,
    )
