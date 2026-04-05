"""
pytest配置和fixtures
"""
import pytest
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


@pytest.fixture
def sample_query():
    """示例查询"""
    return "AI学科的课程大纲是什么？"


@pytest.fixture
def sample_source_filter():
    """示例学科过滤"""
    return ["ai"]

