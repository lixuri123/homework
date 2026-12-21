"""Streamlit front end: one input box, answer + intent + sources shown."""
import requests
import streamlit as st

st.title("企业智能数据分析平台")
query = st.text_input("请输入问题", "2025年12月销售额是多少")
if st.button("提问") and query:
    resp = requests.post("http://localhost:8000/chat", json={"query": query}, timeout=30)
    data = resp.json()
    st.write(data["answer"])
    st.caption(f"intent={data['intent']} sources={data['sources']} "
               f"{data['execution_time_ms']}ms")
    st.json(data["evidence"])
