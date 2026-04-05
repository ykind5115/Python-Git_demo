"""
Streamlit Web界面
"""
import streamlit as st
import requests
import time
from datetime import datetime
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 配置页面
st.set_page_config(
    page_title="RAG问答系统",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API基础URL
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# 初始化会话状态
if "history" not in st.session_state:
    st.session_state.history = []
if "query_count" not in st.session_state:
    st.query_count = 0


def query_api(query: str, system: str = "auto", source_filter: list = None):
    """调用API接口"""
    try:
        url = f"{API_BASE_URL}/api/v1/query"
        payload = {
            "query": query,
            "system": system,
            "source_filter": source_filter
        }
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API调用失败: {str(e)}")
        return None


def main():
    """主函数"""
    st.title("🤖 RAG问答系统")
    st.markdown("---")
    
    # 侧边栏
    with st.sidebar:
        st.header("⚙️ 设置")
        
        # 系统选择
        system = st.selectbox(
            "选择系统",
            ["auto", "mysql", "rag"],
            help="auto: 自动选择最优系统\nmysql: 使用MySQL QA系统\nrag: 使用RAG系统"
        )
        
        # 学科过滤
        st.subheader("学科过滤")
        source_options = ["ai", "java", "test", "ops", "bigdata"]
        selected_sources = st.multiselect(
            "选择学科",
            source_options,
            help="选择要检索的学科，留空表示不限制"
        )
        
        # 统计信息
        st.markdown("---")
        st.subheader("📊 统计")
        st.metric("查询次数", st.session_state.get("query_count", 0))
        st.metric("历史记录", len(st.session_state.history))
        
        # 清空历史
        if st.button("清空历史记录"):
            st.session_state.history = []
            st.rerun()
    
    # 主界面
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("💬 输入查询")
        query = st.text_input(
            "请输入您的问题",
            placeholder="例如：AI学科的课程大纲是什么？",
            key="query_input"
        )
        
        col_btn1, col_btn2 = st.columns([1, 4])
        with col_btn1:
            submit = st.button("🔍 查询", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("ℹ️ 使用说明")
        st.markdown("""
        1. 在输入框中输入您的问题
        2. 选择使用的系统（可选）
        3. 选择学科过滤（可选）
        4. 点击查询按钮获取答案
        """)
    
    # 处理查询
    if submit and query:
        with st.spinner("正在处理查询..."):
            start_time = time.time()
            result = query_api(
                query=query,
                system=system,
                source_filter=selected_sources if selected_sources else None
            )
            processing_time = time.time() - start_time
        
        if result:
            # 显示结果
            st.markdown("---")
            st.subheader("📝 回答")
            
            # 答案
            st.info(result.get("answer", "未获取到答案"))
            
            # 详细信息
            col_info1, col_info2, col_info3 = st.columns(3)
            with col_info1:
                st.metric("使用系统", result.get("system_used", "unknown").upper())
            with col_info2:
                st.metric("处理时间", f"{result.get('processing_time', 0):.2f}s")
            with col_info3:
                if result.get("sources"):
                    st.metric("来源", ", ".join(result["sources"]))
            
            # 添加到历史
            history_item = {
                "query": query,
                "answer": result.get("answer", ""),
                "system": result.get("system_used", ""),
                "time": result.get("processing_time", 0),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            st.session_state.history.insert(0, history_item)
            st.session_state.query_count = st.session_state.get("query_count", 0) + 1
    
    # 显示历史记录
    if st.session_state.history:
        st.markdown("---")
        st.subheader("📜 查询历史")
        
        for idx, item in enumerate(st.session_state.history[:10]):  # 只显示最近10条
            with st.expander(f"查询 {idx + 1}: {item['query'][:50]}..."):
                st.write(f"**时间**: {item['timestamp']}")
                st.write(f"**系统**: {item['system'].upper()}")
                st.write(f"**耗时**: {item['time']:.2f}s")
                st.write(f"**回答**: {item['answer']}")


if __name__ == "__main__":
    main()

