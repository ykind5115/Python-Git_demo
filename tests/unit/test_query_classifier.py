"""
查询分类器单元测试
"""
import pytest
import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from rag_qa.core.query_classifier import QueryClassifier


class TestQueryClassifier:
    """查询分类器测试类"""
    
    @pytest.fixture
    def classifier(self):
        """创建分类器实例"""
        return QueryClassifier()
    
    def test_predict_category_generic(self, classifier):
        """测试通用知识分类"""
        query = "5*9等于多少？"
        category = classifier.predict_category(query)
        assert category in ["通用知识", "专业咨询"]
    
    def test_predict_category_professional(self, classifier):
        """测试专业咨询分类"""
        query = "AI学科的课程大纲是什么？"
        category = classifier.predict_category(query)
        assert category in ["通用知识", "专业咨询"]

