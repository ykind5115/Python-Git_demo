"""
Streamlit Web界面 - 多轮对话式知识问答
"""
from __future__ import annotations

import json
import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="RAG智能问答",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _api_headers():
    token = st.session_state.get("token", "")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def api_login(username: str, password: str):
    try:
        resp = requests.post(
            f"{API_BASE_URL}/api/v1/auth/login",
            json={"username": username, "password": password},
            timeout=10,
        )
        return resp.json()
    except Exception as e:
        return {"ok": False, "msg": str(e)}


def api_register(username: str, password: str):
    try:
        resp = requests.post(
            f"{API_BASE_URL}/api/v1/auth/register",
            json={"username": username, "password": password},
            timeout=10,
        )
        return resp.json()
    except Exception as e:
        return {"ok": False, "msg": str(e)}


def api_list_conversations():
    try:
        resp = requests.get(
            f"{API_BASE_URL}/api/v1/conversations",
            headers=_api_headers(),
            timeout=10,
        )
        return resp.json()
    except Exception:
        return {"ok": False, "conversations": []}


def api_get_messages(conv_id: str):
    try:
        resp = requests.get(
            f"{API_BASE_URL}/api/v1/conversations/{conv_id}/messages",
            headers=_api_headers(),
            timeout=10,
        )
        return resp.json()
    except Exception:
        return {"ok": False, "messages": []}


def api_delete_conversation(conv_id: str):
    try:
        resp = requests.delete(
            f"{API_BASE_URL}/api/v1/conversations/{conv_id}",
            headers=_api_headers(),
            timeout=10,
        )
        return resp.json()
    except Exception:
        return {"ok": False}


def api_chat_stream(query: str, conv_id=None, source_filter=None, system="auto"):
    payload = {
        "query": query,
        "conversation_id": conv_id,
        "source_filter": source_filter,
        "system": system,
    }
    with requests.post(
        f"{API_BASE_URL}/api/v1/conversations/chat",
        json=payload,
        headers=_api_headers(),
        stream=True,
        timeout=300,
    ) as resp:
        if resp.status_code == 401:
            yield {"type": "error", "message": "登录已过期，请重新登录"}
            return
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            try:
                yield json.loads(line[6:])
            except json.JSONDecodeError:
                continue


def render_login_page():
    st.markdown("""
    <div style='text-align:center; padding-top:80px;'>
        <h1>🤖 RAG智能问答系统</h1>
        <p style='font-size:18px; color:#888;'>基于知识库的多轮对话问答</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["登录", "注册"])

    with tab1:
        with st.form("login_form"):
            username = st.text_input("用户名", key="login_user")
            password = st.text_input("密码", type="password", key="login_pass")
            submitted = st.form_submit_button("登录", use_container_width=True)
            if submitted:
                if not username or not password:
                    st.warning("请输入用户名和密码")
                else:
                    result = api_login(username, password)
                    if result.get("ok"):
                        st.session_state.token = result["token"]
                        st.session_state.user_id = result["user_id"]
                        st.session_state.username = result["username"]
                        st.session_state.current_conv_id = None
                        st.rerun()
                    else:
                        st.error(result.get("msg", "登录失败"))

    with tab2:
        with st.form("register_form"):
            username = st.text_input("用户名", key="reg_user")
            password = st.text_input("密码", type="password", key="reg_pass")
            password2 = st.text_input("确认密码", type="password", key="reg_pass2")
            submitted = st.form_submit_button("注册", use_container_width=True)
            if submitted:
                if not username or not password:
                    st.warning("请输入用户名和密码")
                elif password != password2:
                    st.warning("两次密码不一致")
                else:
                    result = api_register(username, password)
                    if result.get("ok"):
                        st.session_state.token = result["token"]
                        st.session_state.user_id = result["user_id"]
                        st.session_state.username = result["username"]
                        st.session_state.current_conv_id = None
                        st.rerun()
                    else:
                        st.error(result.get("msg", "注册失败"))


def render_sidebar():
    with st.sidebar:
        st.markdown(f"👤 **{st.session_state.get('username', '')}**")
        if st.button("退出登录", use_container_width=True):
            for key in ["token", "user_id", "username", "current_conv_id"]:
                st.session_state.pop(key, None)
            st.rerun()

        st.markdown("---")

        if st.button("➕ 新建对话", use_container_width=True, type="primary"):
            st.session_state.current_conv_id = None
            st.rerun()

        st.subheader("💬 对话历史")
        result = api_list_conversations()
        convs = result.get("conversations", [])

        if not convs:
            st.info("暂无对话记录")

        for conv in convs:
            conv_id = conv["id"]
            title = conv.get("title", "新对话")
            is_active = st.session_state.get("current_conv_id") == conv_id

            col1, col2 = st.columns([5, 1])
            with col1:
                btn_type = "primary" if is_active else "secondary"
                if st.button(
                    f"{'▶ ' if is_active else ''}{title}",
                    key=f"conv_{conv_id}",
                    use_container_width=True,
                ):
                    st.session_state.current_conv_id = conv_id
                    st.rerun()
            with col2:
                if st.button("🗑", key=f"del_{conv_id}"):
                    api_delete_conversation(conv_id)
                    if st.session_state.get("current_conv_id") == conv_id:
                        st.session_state.current_conv_id = None
                    st.rerun()

        st.markdown("---")
        st.subheader("⚙️ 设置")
        system = st.selectbox("查询系统", ["auto", "mysql", "rag"], key="system_select")
        source_options = ["ai", "java", "test", "ops", "bigdata", "langchain"]
        selected_sources = st.multiselect("学科过滤", source_options, key="source_select")


def render_chat():
    conv_id = st.session_state.get("current_conv_id")

    messages = []
    if conv_id:
        result = api_get_messages(conv_id)
        messages = result.get("messages", [])

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            with st.chat_message("user"):
                st.markdown(content)
        else:
            with st.chat_message("assistant"):
                st.markdown(content)

    if prompt := st.chat_input("输入您的问题..."):
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            full_answer = ""
            meta_out = {}
            try:
                def token_gen():
                    nonlocal full_answer
                    for event in api_chat_stream(
                        query=prompt,
                        conv_id=conv_id,
                        source_filter=st.session_state.get("source_select") or None,
                        system=st.session_state.get("system_select", "auto"),
                    ):
                        et = event.get("type")
                        if et == "token":
                            yield event.get("text", "")
                            full_answer += event.get("text", "")
                        elif et == "chat_meta":
                            new_conv_id = event.get("conversation_id")
                            if new_conv_id and not conv_id:
                                st.session_state.current_conv_id = new_conv_id
                        elif et == "done":
                            meta_out["processing_time"] = event.get("processing_time")
                            meta_out["system_used"] = event.get("system_used")
                        elif et == "error":
                            yield f"\n\n**错误**: {event.get('message', '未知错误')}"

                if hasattr(st, "write_stream"):
                    st.write_stream(token_gen)
                else:
                    st.markdown("".join(token_gen()))
            except Exception as e:
                st.error(f"查询失败: {e}")

        if not conv_id and st.session_state.get("current_conv_id"):
            st.rerun()


def main():
    if not st.session_state.get("token"):
        render_login_page()
        return

    st.title("🤖 RAG智能问答")
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
