# 导入 BGE-M3 嵌入函数，用于生成文档和查询的向量表示
from milvus_model.hybrid import BGEM3EmbeddingFunction
# 导入 Milvus 相关类，用于操作向量数据库
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
# 导入 Document 类，用于创建文档对象
from langchain_classic.docstore.document import Document
# 导入 CrossEncoder，用于重排序和 NLI 判断
from sentence_transformers import CrossEncoder
# 导入 hashlib 模块，用于生成唯一 ID 的哈希值
import hashlib
import os

import torch
from base import logger, Config

conf = Config()


def _ensure_milvus_database(host: str, port, db_name: str) -> None:
    """
    Milvus 2.x 使用自定义库名（非 default）时，若从未创建会报 database not found (code=800)。
    在带 db_name 连接前先确保库存在。
    """
    uri = f"http://{host}:{port}"
    name = (db_name or "").strip()
    if not name or name.lower() == "default":
        return
    admin = MilvusClient(uri=uri)
    try:
        if hasattr(admin, "list_databases"):
            if name in admin.list_databases():
                return
        if hasattr(admin, "create_database"):
            logger.info("Milvus 中不存在库 %s，正在创建...", name)
            admin.create_database(db_name=name)
        else:
            logger.warning(
                "当前 pymilvus 无 create_database，请手动在 Milvus 中创建库 %s，"
                "或将 config.ini [milvus] database_name 改为 default",
                name,
            )
    except Exception as e:
        err = str(e).lower()
        if "already" in err or "exist" in err:
            return
        raise RuntimeError(
            f"无法创建或校验 Milvus 数据库 {name!r}：{e}。"
            f"可在 Attu / Milvus 管理工具中手动建库，或把 database_name 改为 default。"
        ) from e


# core/vector_store.py
# 定义 VectorStore 类，封装向量存储和检索功能
class VectorStore:
    # 初始化方法，设置向量存储的基本参数
    def __init__(self,
                 collection_name=conf.MILVUS_COLLECTION_NAME,
                 host=conf.MILVUS_HOST,
                 port=conf.MILVUS_PORT,
                 database=conf.MILVUS_DATABASE_NAME):
        # 设置 Milvus 集合名称
        self.collection_name = collection_name
        # 设置 Milvus 主机地址
        self.host = host
        # 设置 Milvus 端口号
        self.port = port
        # 设置 Milvus 数据库名称
        self.database = database
        # 设置日志记录器
        self.logger = logger
        # 获取配置实例
        self.config = Config()
        device_str = self.config.torch_device_for_inference()
        use_fp16 = self.config.use_fp16_for_inference()
        logger.info(f"VectorStore 推理设备: {device_str}, use_fp16={use_fp16}")
        # 避免 transformers 在 meta 设备上占位后再 .to(device) 触发
        # "Cannot copy out of meta tensor"
        automodel_args: dict = {"low_cpu_mem_usage": False}
        if device_str == "cpu":
            automodel_args["torch_dtype"] = torch.float32
        reranker_path = self.config.RERANKER_MODEL_PATH
        if not reranker_path:
            raise RuntimeError(
                "RERANKER_MODEL_PATH 为空，请检查 config.ini [models] reranker_model_path。"
            )
        try:
            try:
                self.reranker = CrossEncoder(
                    reranker_path,
                    device=device_str,
                    model_kwargs=automodel_args,
                )
            except TypeError:
                try:
                    self.reranker = CrossEncoder(
                        reranker_path,
                        device=device_str,
                        automodel_args=automodel_args,
                    )
                except TypeError:
                    self.reranker = CrossEncoder(reranker_path, device=device_str)
        except Exception as e:
            raise RuntimeError(
                f"加载重排序模型失败（CrossEncoder，路径: {reranker_path}）。"
                f"若出现 zip/archive 损坏，多为 pytorch_model.bin 下载不完整：可删除该文件后重新下载，"
                f"或若目录中已有 model.safetensors 可只保留 safetensors 权重。"
            ) from e

        if not self.config.BGE_M3_MODEL_PATH:
            raise RuntimeError(
                "BGE_M3_MODEL_PATH 为空，请检查 config.ini [models] bge_m3_model_path。"
            )
        bge_resolved = os.path.abspath(self.config.BGE_M3_MODEL_PATH)
        if os.path.isdir(bge_resolved):
            bge_model_name = bge_resolved
            logger.info("BGE-M3 使用本地模型目录: %s", bge_model_name)
        else:
            bge_model_name = "BAAI/bge-m3"
            logger.warning(
                "未找到本地 BGE-M3 目录 (%s)，将使用 Hub 模型 %s（需能访问 huggingface.co）",
                bge_resolved,
                bge_model_name,
            )
        try:
            self.embedding_function = BGEM3EmbeddingFunction(
                model_name=bge_model_name,
                use_fp16=use_fp16,
                device=device_str,
            )
        except Exception as e:
            raise RuntimeError(
                f"加载 BGE-M3 嵌入模型失败（路径: {bge_model_name}）。"
                f"同样请检查权重是否完整（勿用未下完的 .bin/.pt）；建议从镜像重新同步整个模型目录。"
            ) from e
        # 获取稠密向量的维度
        self.dense_dim = self.embedding_function.dim["dense"]
        _ensure_milvus_database(self.host, self.port, self.database)
        # 初始化 Milvus 客户端，连接到指定主机和数据库
        self.client = MilvusClient(
            uri=f"http://{self.host}:{self.port}", db_name=self.database
        )
        # 调用方法创建或加载 Milvus 集合
        self._create_or_load_collection()

    def _create_or_load_collection(self):
        if not self.client.has_collection(self.collection_name):
            logger.warning(
                "Milvus 中不存在集合 %s，检索将无结果；请先在 Milvus 中创建并导入该集合。",
                self.collection_name,
            )
        else:
            logger.info("Milvus 集合已连接: %s", self.collection_name)

    DTYPE_MAP = {
        1: "BOOL", 2: "INT8", 3: "INT16", 4: "INT32", 5: "INT64",
        10: "FLOAT", 11: "DOUBLE", 20: "STRING", 21: "VARCHAR",
        100: "BINARY_VECTOR", 101: "FLOAT_VECTOR", 102: "FLOAT16_VECTOR",
        103: "BFLOAT16_VECTOR", 104: "SPARSE_FLOAT_VECTOR",
    }

    def _infer_search_schema(self):
        """根据集合 schema 推断稠密向量字段与文本字段名。"""
        desc = self.client.describe_collection(self.collection_name)
        fields = desc.get("fields") or []
        dense_f = sparse_f = text_f = src_f = None
        for f in fields:
            if not isinstance(f, dict):
                continue
            name = f.get("name")
            dtype_raw = f.get("dtype", f.get("type"))
            dtype_str = self.DTYPE_MAP.get(dtype_raw, str(dtype_raw))
            if dtype_str == "FLOAT_VECTOR":
                dense_f = dense_f or name
            elif "SPARSE" in dtype_str:
                sparse_f = sparse_f or name
            elif dtype_str in ("VARCHAR", "STRING"):
                ln = (name or "").lower()
                if ln in ("text", "content", "chunk_text", "page_content"):
                    text_f = text_f or name
                if ln == "source":
                    src_f = src_f or name
        if not text_f:
            for f in fields:
                if not isinstance(f, dict):
                    continue
                name = f.get("name")
                dtype_raw = f.get("dtype", f.get("type"))
                dtype_str = self.DTYPE_MAP.get(dtype_raw, str(dtype_raw))
                if name and dtype_str in ("VARCHAR", "STRING"):
                    if (name or "").lower() not in ("pk", "id"):
                        text_f = name
                        break
        return dense_f, sparse_f, text_f, src_f

    def _encode_query_dense(self, query: str):
        ef = self.embedding_function
        if hasattr(ef, "encode_queries"):
            enc = ef.encode_queries([query])
        else:
            enc = ef([query])
        if isinstance(enc, dict) and "dense" in enc:
            dense = enc["dense"]
        else:
            dense = enc

        if hasattr(dense, "tolist"):
            row = dense[0] if len(dense.shape) > 1 else dense
            return row.tolist() if hasattr(row, "tolist") else list(row)
        return list(dense[0]) if dense else []

    def hybrid_search_with_rerank(
        self, query: str, k: int = 5, source_filter=None
    ):
        """
        混合检索 + CrossEncoder 重排序；若无法做 hybrid，则退化为稠密向量检索。
        """
        if not self.client.has_collection(self.collection_name):
            logger.warning("集合 %s 不存在", self.collection_name)
            return []

        dense_f, sparse_f, text_f, src_f = self._infer_search_schema()
        if not dense_f:
            logger.error("集合 %s 未找到 FLOAT_VECTOR 字段", self.collection_name)
            return []

        desc = self.client.describe_collection(self.collection_name)
        schema_fields = desc.get("fields") or []
        actual_field_names = {f.get("name") for f in schema_fields if isinstance(f, dict)}

        try:
            qvec = self._encode_query_dense(query)
        except Exception as e:
            logger.exception("查询向量化失败: %s", e)
            return []

        expr = None
        if source_filter and src_f:
            quoted = ",".join(f'"{s}"' for s in source_filter)
            expr = f"{src_f} in [{quoted}]"

        out_fields = []
        for fn in (text_f, src_f, "pk", "id"):
            if fn and fn not in out_fields and fn in actual_field_names:
                out_fields.append(fn)

        limit = max(k * 8, 32)
        try:
            if sparse_f and hasattr(self.embedding_function, "encode_queries"):
                enc = self.embedding_function.encode_queries([query])
                sparse_data = enc.get("sparse") if isinstance(enc, dict) else None
                if sparse_data is not None:
                    try:
                        sd0 = sparse_data[0]
                        req_d = AnnSearchRequest(
                            data=[qvec],
                            anns_field=dense_f,
                            param={"metric_type": "COSINE", "params": {}},
                            limit=limit,
                            expr=expr,
                        )
                        req_s = AnnSearchRequest(
                            data=[sd0],
                            anns_field=sparse_f,
                            param={"metric_type": "IP", "params": {}},
                            limit=limit,
                            expr=expr,
                        )
                        ranker = WeightedRanker(1.0, 1.0)
                        res = self.client.hybrid_search(
                            collection_name=self.collection_name,
                            reqs=[req_d, req_s],
                            ranker=ranker,
                            limit=limit,
                            output_fields=out_fields,
                        )
                    except Exception as e:
                        logger.warning("hybrid_search 失败，改用单向量检索: %s", e)
                        res = self.client.search(
                            collection_name=self.collection_name,
                            data=[qvec],
                            anns_field=dense_f,
                            search_params={"metric_type": "COSINE", "params": {}},
                            limit=limit,
                            filter=expr,
                            output_fields=out_fields,
                        )
                else:
                    res = self.client.search(
                        collection_name=self.collection_name,
                        data=[qvec],
                        anns_field=dense_f,
                        search_params={"metric_type": "COSINE", "params": {}},
                        limit=limit,
                        filter=expr,
                        output_fields=out_fields,
                    )
            else:
                res = self.client.search(
                    collection_name=self.collection_name,
                    data=[qvec],
                    anns_field=dense_f,
                    search_params={"metric_type": "COSINE", "params": {}},
                    limit=limit,
                    filter=expr,
                    output_fields=out_fields,
                )
        except Exception as e:
            logger.exception("Milvus 检索失败: %s", e)
            return []

        hits = res[0] if res else []
        passages = []
        metas = []
        for hit in hits:
            ent = hit.get("entity") if isinstance(hit, dict) else getattr(
                hit, "entity", {}
            )
            if not isinstance(ent, dict):
                ent = dict(ent) if hasattr(ent, "items") else {}
            text = None
            if text_f and text_f in ent:
                text = ent.get(text_f)
            if not text:
                for key in ("text", "content", "chunk_text", "page_content"):
                    if key in ent and ent[key]:
                        text = ent[key]
                        break
            if not text:
                continue
            passages.append(text)
            metas.append({k: v for k, v in ent.items() if k != text_f})

        if not passages:
            return []

        max_pairs = min(len(passages), max(k * 6, 24))
        pairs = [[query, passages[i]] for i in range(max_pairs)]
        try:
            scores = self.reranker.predict(pairs)
        except Exception as e:
            logger.warning("重排序失败，按向量顺序返回: %s", e)
            return [
                Document(page_content=passages[i], metadata=metas[i])
                for i in range(min(k, len(passages)))
            ]

        order = sorted(
            range(len(scores)), key=lambda i: float(scores[i]), reverse=True
        )
        docs = []
        for i in order[:k]:
            docs.append(
                Document(page_content=passages[i], metadata=metas[i])
            )
        return docs