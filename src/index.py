import streamlit as st
from io import BytesIO
from rag import RAG
from agent import Agent

rag = RAG()
agent = Agent(rag=rag)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    with st.container():
        with st.container(horizontal=True, width="content"):
            st.caption("Количество чанков в RAG:")
            chunks_count = st.caption(rag.get_chunks_count())

        uploaded_documents = st.file_uploader("Загрузка документов в RAG", accept_multiple_files=True, type=[
                                              "pdf", "docx", "xlsx", "pptx", "md", "txt", "html", "csv", "png", "jpg", "jpeg", "tiff", "bmp", "webp"])
        if st.button("Загрузить документы", use_container_width=True):
            if uploaded_documents is not None:
                for uploaded_document in uploaded_documents:
                    st.toast(f"Обработка {uploaded_document.name}")
                    rag.load_document_bytes_to_db(
                        BytesIO(uploaded_document.getvalue()), document_name=uploaded_document.name)
                    st.toast(f"Документ {uploaded_document.name} обработан")
                    chunks_count.caption(rag.get_chunks_count())

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Введите ваш запрос"):
    formatted_prompt = prompt.replace("\n", "\n\n")
    with st.chat_message("user"):
        st.markdown(formatted_prompt)
    st.session_state.messages.append(
        {"role": "user", "content": formatted_prompt})
    with st.chat_message("assistant"):
        response = st.write_stream(agent.query(prompt=prompt))
    st.session_state.messages.append(
        {"role": "assistant", "content": response})
