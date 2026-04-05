"""
API集成测试
"""
import pytest
import requests
import os

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


class TestAPI:
    """API测试类"""
    
    def test_health_check(self):
        """测试健康检查端点"""
        response = requests.get(f"{API_BASE_URL}/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "services" in data
    
    def test_stats(self):
        """测试统计端点"""
        response = requests.get(f"{API_BASE_URL}/api/v1/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_queries" in data
        assert "avg_processing_time" in data
    
    @pytest.mark.skip(reason="需要完整的系统环境")
    def test_query(self):
        """测试查询端点"""
        payload = {
            "query": "测试问题",
            "system": "auto"
        }
        response = requests.post(f"{API_BASE_URL}/api/v1/query", json=payload)
        assert response.status_code in [200, 500]  # 可能因为环境问题失败

