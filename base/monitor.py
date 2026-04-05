"""
监控和性能统计工具
"""
import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, List
from base import logger


class PerformanceMonitor:
    """性能监控器"""
    
    def __init__(self):
        self.stats = {
            "total_queries": 0,
            "mysql_queries": 0,
            "rag_queries": 0,
            "total_processing_time": 0.0,
            "error_count": 0,
            "query_times": [],
            "error_details": []
        }
        self.logger = logger
    
    def record_query(self, system: str, processing_time: float, success: bool = True):
        """记录查询统计"""
        self.stats["total_queries"] += 1
        self.stats["total_processing_time"] += processing_time
        self.stats["query_times"].append(processing_time)
        
        if system == "mysql":
            self.stats["mysql_queries"] += 1
        elif system == "rag":
            self.stats["rag_queries"] += 1
        
        if not success:
            self.stats["error_count"] += 1
    
    def record_error(self, error_type: str, error_message: str):
        """记录错误"""
        self.stats["error_count"] += 1
        self.stats["error_details"].append({
            "type": error_type,
            "message": error_message,
            "timestamp": datetime.now().isoformat()
        })
        # 只保留最近100条错误记录
        if len(self.stats["error_details"]) > 100:
            self.stats["error_details"] = self.stats["error_details"][-100:]
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        total = self.stats["total_queries"]
        if total == 0:
            return {
                "total_queries": 0,
                "mysql_queries": 0,
                "rag_queries": 0,
                "avg_processing_time": 0.0,
                "error_rate": 0.0
            }
        
        avg_time = self.stats["total_processing_time"] / total
        error_rate = self.stats["error_count"] / total if total > 0 else 0.0
        
        return {
            "total_queries": total,
            "mysql_queries": self.stats["mysql_queries"],
            "rag_queries": self.stats["rag_queries"],
            "avg_processing_time": avg_time,
            "error_rate": error_rate
        }
    
    def reset(self):
        """重置统计"""
        self.stats = {
            "total_queries": 0,
            "mysql_queries": 0,
            "rag_queries": 0,
            "total_processing_time": 0.0,
            "error_count": 0,
            "query_times": [],
            "error_details": []
        }


# 全局监控实例
monitor = PerformanceMonitor()

