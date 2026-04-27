"""
统一问答服务，整合MySQL和RAG两个系统
"""
import time
from typing import Optional, List, Literal, Iterator, Dict, Any
from base import logger
from exceptions import MySQLQAError, RAGSystemError
from services.llm_service import LLMService
from services.cache_service import CacheService


class UnifiedQAService:
    """统一问答服务"""
    
    def __init__(self):
        """初始化统一问答服务"""
        self.mysql_system = None
        self.rag_system = None
        self.llm_service = None
        self.vector_store = None
        self.cache_service = CacheService()
        self._initialize_services()
    
    def _initialize_services(self):
        """延迟初始化各个服务"""
        try:
            # 初始化LLM服务
            self.llm_service = LLMService()
            logger.info("LLM服务初始化完成")
        except Exception as e:
            logger.warning(f"LLM服务初始化失败: {str(e)}")
        
        # MySQL和RAG系统将在首次使用时初始化（延迟加载）
        logger.info("统一问答服务初始化完成（延迟加载）")
    
    def _get_mysql_system(self):
        """获取MySQL QA系统（延迟初始化）"""
        if self.mysql_system is None:
            try:
                from mysql_qa.main import MySQLQASystem
                self.mysql_system = MySQLQASystem()
                logger.info("MySQL QA系统初始化完成")
            except Exception as e:
                logger.error(f"MySQL QA系统初始化失败: {str(e)}")
                raise MySQLQAError(f"MySQL QA系统初始化失败: {str(e)}")
        return self.mysql_system
    
    def _get_rag_system(self):
        """获取RAG系统（延迟初始化）"""
        if self.rag_system is None:
            try:
                from rag_qa.core.rag_system import RAGSystem
                from rag_qa.core.vector_store import VectorStore
                
                # 初始化向量存储
                if self.vector_store is None:
                    self.vector_store = VectorStore()
                
                # 初始化RAG系统
                self.rag_system = RAGSystem(
                    vector_store=self.vector_store,
                    llm=self.llm_service
                )
                logger.info("RAG系统初始化完成")
            except Exception as e:
                logger.error(f"RAG系统初始化失败: {str(e)}")
                raise RAGSystemError(f"RAG系统初始化失败: {str(e)}")
        return self.rag_system

    def mysql(self):
        """对外暴露 MySQL QA，供 API 层依赖注入。"""
        return self._get_mysql_system()

    def rag(self):
        """对外暴露 RAG 系统。"""
        return self._get_rag_system()

    @staticmethod
    def _chunk_text_for_stream(text: str, chunk_size: int = 12) -> Iterator[str]:
        """非 LLM 流式路径（如 MySQL 命中）按块输出，便于前端打字机效果。"""
        if not text:
            return
        for i in range(0, len(text), chunk_size):
            yield text[i : i + chunk_size]

    def query_stream(
        self,
        query: str,
        source_filter: Optional[List[str]] = None,
        system: Literal["auto", "mysql", "rag"] = "auto",
    ) -> Iterator[Dict[str, Any]]:
        """
        流式查询：产出 SSE 友好的事件字典。
        事件类型: meta | token | done | error
        流式接口不走 Redis 结果缓存。
        """
        start_time = time.time()
        sources = source_filter

        try:
            if system == "mysql":
                mysql_sys = self._get_mysql_system()
                answer = mysql_sys.query(query)
                yield {
                    "type": "meta",
                    "system_used": "mysql",
                    "sources": sources,
                }
                if answer:
                    for piece in self._chunk_text_for_stream(answer):
                        yield {"type": "token", "text": piece}
                yield {
                    "type": "done",
                    "processing_time": time.time() - start_time,
                    "system_used": "mysql",
                    "full_answer": answer or "",
                }
                return

            if system == "rag":
                rag_sys = self._get_rag_system()
                yield {
                    "type": "meta",
                    "system_used": "rag",
                    "sources": sources,
                }
                parts: List[str] = []
                for piece in rag_sys.generate_answer_stream(
                    query, source_filter=source_filter
                ):
                    parts.append(piece)
                    yield {"type": "token", "text": piece}
                yield {
                    "type": "done",
                    "processing_time": time.time() - start_time,
                    "system_used": "rag",
                    "full_answer": "".join(parts),
                }
                return

            # auto
            try:
                mysql_sys = self._get_mysql_system()
                answer = mysql_sys.query(query)
                if answer and answer != "SQL未找到答案":
                    yield {
                        "type": "meta",
                        "system_used": "mysql",
                        "sources": sources,
                    }
                    for piece in self._chunk_text_for_stream(answer):
                        yield {"type": "token", "text": piece}
                    yield {
                        "type": "done",
                        "processing_time": time.time() - start_time,
                        "system_used": "mysql",
                        "full_answer": answer,
                    }
                    return
            except Exception as e:
                logger.warning(f"MySQL查询失败，切换到RAG流式: {str(e)}")

            rag_sys = self._get_rag_system()
            yield {
                "type": "meta",
                "system_used": "rag",
                "sources": sources,
            }
            parts = []
            for piece in rag_sys.generate_answer_stream(
                query, source_filter=source_filter
            ):
                parts.append(piece)
                yield {"type": "token", "text": piece}
            yield {
                "type": "done",
                "processing_time": time.time() - start_time,
                "system_used": "rag",
                "full_answer": "".join(parts),
            }
        except Exception as e:
            logger.error(f"流式查询失败: {str(e)}")
            yield {
                "type": "error",
                "message": str(e),
                "processing_time": time.time() - start_time,
            }

    async def query(
        self,
        query: str,
        source_filter: Optional[List[str]] = None,
        system: Literal["auto", "mysql", "rag"] = "auto"
    ) -> dict:
        """
        统一查询接口
        
        Args:
            query: 用户查询
            source_filter: 学科过滤列表
            system: 使用的系统（auto/mysql/rag）
            
        Returns:
            包含答案、系统、处理时间等的字典
        """
        start_time = time.time()
        system_used = None
        answer = None
        sources = source_filter
        
        # 检查缓存
        cached_result = self.cache_service.get_cached_result(query, system, source_filter)
        if cached_result:
            return cached_result
        
        try:
            if system == "mysql":
                # 直接使用MySQL系统
                mysql_sys = self._get_mysql_system()
                answer = mysql_sys.query(query)
                system_used = "mysql"
            
            elif system == "rag":
                # 直接使用RAG系统
                rag_sys = self._get_rag_system()
                answer = rag_sys.generate_answer(query, source_filter=source_filter)
                system_used = "rag"
            
            else:  # system == "auto"
                # 自动选择：优先使用MySQL，如果未找到答案则使用RAG
                try:
                    mysql_sys = self._get_mysql_system()
                    answer = mysql_sys.query(query)
                    system_used = "mysql"
                    
                    # 检查MySQL是否找到有效答案
                    if not answer or answer == "SQL未找到答案":
                        logger.info("MySQL未找到答案，切换到RAG系统")
                        rag_sys = self._get_rag_system()
                        answer = rag_sys.generate_answer(query, source_filter=source_filter)
                        system_used = "rag"
                except Exception as e:
                    logger.warning(f"MySQL查询失败，切换到RAG系统: {str(e)}")
                    rag_sys = self._get_rag_system()
                    answer = rag_sys.generate_answer(query, source_filter=source_filter)
                    system_used = "rag"
            
            processing_time = time.time() - start_time
            
            result = {
                "answer": answer,
                "system_used": system_used,
                "processing_time": processing_time,
                "sources": sources
            }
            
            # 缓存结果
            self.cache_service.set_cached_result(query, system, result, source_filter)
            
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"查询处理失败: {str(e)}")
            raise

