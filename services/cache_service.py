"""
查询结果缓存服务
"""
import hashlib
import json
from typing import Optional
from base import logger, Config
from mysql_qa.cache.redis_client import RedisClient


class CacheService:
    """查询结果缓存服务"""
    
    def __init__(self):
        self.config = Config()
        self.redis_client = RedisClient()
        self.cache_ttl = getattr(self.config, 'CACHE_TTL', 3600)  # 默认1小时
        self.logger = logger
    
    def _generate_cache_key(self, query: str, system: str, source_filter: Optional[list] = None) -> str:
        """生成缓存键"""
        cache_data = {
            "query": query,
            "system": system,
            "source_filter": source_filter
        }
        cache_str = json.dumps(cache_data, sort_keys=True, ensure_ascii=False)
        cache_hash = hashlib.md5(cache_str.encode('utf-8')).hexdigest()
        return f"query_cache:{cache_hash}"
    
    def get_cached_result(self, query: str, system: str, source_filter: Optional[list] = None) -> Optional[dict]:
        """获取缓存的结果"""
        try:
            cache_key = self._generate_cache_key(query, system, source_filter)
            cached_data = self.redis_client.get_data(cache_key)
            if cached_data:
                self.logger.info(f"缓存命中: {query[:50]}...")
                return json.loads(cached_data) if isinstance(cached_data, str) else cached_data
            return None
        except Exception as e:
            self.logger.warning(f"获取缓存失败: {str(e)}")
            return None
    
    def set_cached_result(self, query: str, system: str, result: dict, source_filter: Optional[list] = None):
        """设置缓存结果"""
        try:
            cache_key = self._generate_cache_key(query, system, source_filter)
            cache_data = json.dumps(result, ensure_ascii=False)
            self.redis_client.client.setex(
                cache_key,
                self.cache_ttl,
                cache_data
            )
            self.logger.info(f"缓存已设置: {query[:50]}...")
        except Exception as e:
            self.logger.warning(f"设置缓存失败: {str(e)}")
    
    def clear_cache(self, pattern: str = "query_cache:*"):
        """清除缓存"""
        try:
            keys = self.redis_client.client.keys(pattern)
            if keys:
                self.redis_client.client.delete(*keys)
                self.logger.info(f"已清除 {len(keys)} 个缓存项")
        except Exception as e:
            self.logger.warning(f"清除缓存失败: {str(e)}")

