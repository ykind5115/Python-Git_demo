"""
自定义异常类
"""


class RAGSystemError(Exception):
    """RAG系统基础异常"""
    pass


class MySQLQAError(Exception):
    """MySQL QA系统异常"""
    pass


class VectorStoreError(Exception):
    """向量存储异常"""
    pass


class LLMError(Exception):
    """LLM调用异常"""
    pass


class ConfigurationError(Exception):
    """配置错误异常"""
    pass


class DatabaseConnectionError(Exception):
    """数据库连接异常"""
    pass

