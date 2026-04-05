# -*- coding:utf-8 -*-
# 导入配置ini文件的解析库
import configparser
# 导入路径操作
import os
from dotenv import load_dotenv
# 先加载 .env 文件（程序启动时自动加载，只需要执行一次）
load_dotenv()

# 获取当前文件的绝对路径
current_file_path = os.path.abspath(__file__)
# print(f'current_file_path--》{current_file_path}')
# 获取当前文件所在目录的绝对路径
current_dir_path = os.path.dirname(current_file_path)
# print(f'current_dir_path--》{current_dir_path}')
# 获取项目根目录的绝对路径
project_root = os.path.dirname(current_dir_path)
# print(project_root)
config_file_path = os.path.join(project_root, 'config.ini')
# print(f'config_file_path--》{config_file_path}')

class Config():
    def __init__(self, config_file=config_file_path):
        # config_file代表配置文件ini的路径
        # 1.创建配置文件解析器
        self.config = configparser.ConfigParser()
        # 2. 读取配置文件
        self.config.read(config_file, encoding='utf-8')
        # 3. 获取相关的配置
        # 3.1 获取Mysql数据库的配置
        # mysql的主机地址
        # self.MYSQL_HOST = self.config["mysql"]["host1"]
        # fallback如果键不存在，这就是充当默认值
        # MySQL 主机地址（优先使用环境变量，用于Docker容器内连接）
        self.MYSQL_HOST = os.getenv('MYSQL_HOST') or self.config.get('mysql', 'host', fallback='localhost')
        # MySQL 用户名
        self.MYSQL_USER = self.config.get('mysql', 'user', fallback='root')
        # MySQL 密码
        self.MYSQL_PASSWORD = self.config.get('mysql', 'password', fallback='123456')
        # MySQL 数据库名
        self.MYSQL_DATABASE = self.config.get('mysql', 'database', fallback='subjects_kg')

        # Redis 配置
        # Redis 主机地址（优先使用环境变量，用于Docker容器内连接）
        self.REDIS_HOST = os.getenv('REDIS_HOST') or self.config.get('redis', 'host', fallback='localhost')
        # Redis 端口
        self.REDIS_PORT = self.config.getint('redis', 'port', fallback=6379)
        # Redis 密码
        self.REDIS_PASSWORD = self.config.get('redis', 'password', fallback='1234')
        # Redis 数据库编号
        self.REDIS_DB = self.config.getint('redis', 'db', fallback=0)

        # Milvus 配置
        # Milvus 主机地址（优先使用环境变量，用于Docker容器内连接）
        self.MILVUS_HOST = os.getenv('MILVUS_HOST') or self.config.get('milvus', 'host', fallback='localhost')
        # Milvus 端口
        self.MILVUS_PORT = self.config.get('milvus', 'port', fallback='19530')
        # Milvus 数据库名
        self.MILVUS_DATABASE_NAME = self.config.get('milvus', 'database_name', fallback='itcast')
        # Milvus 集合名
        self.MILVUS_COLLECTION_NAME = self.config.get('milvus', 'collection_name', fallback='edurag_final')

        # LLM 配置
        # LLM 模型名
        self.LLM_MODEL = os.getenv("LLM_MODEL")
        # DashScope API 密钥
        self.DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
        # DashScope API 地址
        self.DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL")

        # 检索参数
        # 父块大小
        self.PARENT_CHUNK_SIZE = self.config.getint('retrieval', 'parent_chunk_size', fallback=1200)
        # 子块大小
        self.CHILD_CHUNK_SIZE = self.config.getint('retrieval', 'child_chunk_size', fallback=300)
        # 块重叠大小
        self.CHUNK_OVERLAP = self.config.getint('retrieval', 'chunk_overlap', fallback=50)
        # 检索返回数量
        self.RETRIEVAL_K = self.config.getint('retrieval', 'retrieval_k', fallback=5)
        # 最终候选数量
        self.CANDIDATE_M = self.config.getint('retrieval', 'candidate_m', fallback=2)

        # 应用配置
        self.CUSTOMER_SERVICE_PHONE = self.config.get('app', 'customer_service_phone')
        self.VALID_SOURCES = eval(self.config.get('app', 'valid_sources', fallback=["ai", "java", "test", "ops", "bigdata"]))
        # 日志文件路径
        self.LOG_FILE = self.config.get('logger', 'log_file', fallback='logs/app.log')
        
        # MySQL QA系统配置
        self.CACHE_UPDATE_INTERVAL = self.config.getint('mysql_qa', 'cache_update_interval', fallback=100)
        
        # 缓存配置
        self.CACHE_TTL = self.config.getint('cache', 'cache_ttl', fallback=3600)
        
        # 模型配置
        # 获取项目根目录
        self.PROJECT_ROOT = project_root
        # BGE-Reranker 模型路径
        reranker_path = self.config.get('models', 'reranker_model_path', fallback='rag_qa/models/bge-reranker-large')
        self.RERANKER_MODEL_PATH = os.path.join(project_root, reranker_path) if not os.path.isabs(reranker_path) else reranker_path
        # BGE-M3 模型路径
        bge_m3_path = self.config.get('models', 'bge_m3_model_path', fallback='rag_qa/models/bge-m3')
        self.BGE_M3_MODEL_PATH = os.path.join(project_root, bge_m3_path) if not os.path.isabs(bge_m3_path) else bge_m3_path
        # BERT 模型路径
        bert_path = self.config.get('models', 'bert_model_path', fallback='rag_qa/models/bert-base-chinese')
        self.BERT_MODEL_PATH = os.path.join(project_root, bert_path) if not os.path.isabs(bert_path) else bert_path
        # 查询分类器模型路径
        classifier_path = self.config.get('models', 'query_classifier_path', fallback='rag_qa/core/bert_query_classifier')
        self.QUERY_CLASSIFIER_PATH = os.path.join(project_root, classifier_path) if not os.path.isabs(classifier_path) else classifier_path
        # 设备类型
        self.DEVICE = self.config.get('models', 'device', fallback='CUDA')
        # 是否使用FP16
        self.USE_FP16 = self.config.getboolean('models', 'use_fp16', fallback=True)


if __name__ == '__main__':
    conf = Config()
    print(conf.CHUNK_OVERLAP)
    print(conf.VALID_SOURCES)
    print(type(conf.VALID_SOURCES))

    print(conf.DASHSCOPE_API_KEY)