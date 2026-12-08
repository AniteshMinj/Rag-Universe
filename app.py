"""
Streamlit chat UI for rag_test.py (keep both files in the same folder).

Install:  pip install streamlit
Run:      streamlit run app.py
"""
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from rag_test import EMBED_MODEL, LLM_MODEL, SOURCE_URL, format_docs, get_vectorstore

load_dotenv()

st.set_page_config(page_title="Universe RAG", page_icon="🌌", layout="centered")

missing = [k for k in ("GROQ_API_KEY", "PINECONE_API_KEY") if not os.getenv(k)]
if missing:
    st.error(f"Missing environment variables: {', '.join(missing)}. Add them to your .env file.")
    st.stop()


@st.cache_resource(show_spinner="Loading embeddings and connecting to Pinecone...")
def load_resources():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = get_vectorstore(embeddings)
    return vectorstore


vectorstore = load_resources()

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer the question using ONLY the context below. "
     "If the answer is not in the context, say you don't know.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    k = st.slider("Chunks to retrieve (k)", 1, 10, 4)
    show_sources = st.checkbox("Show source chunks", value=True)
    st.caption(f"Model: `{LLM_MODEL}`")
    st.caption(f"Source: {SOURCE_URL}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.title("🌌 Universe RAG")
st.caption("Ask questions about the NASA Universe page. Answers come only from the knowledge base.")

# ---------- Chat history ----------
if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(docs):
    with st.expander(f"Sources ({len(docs)} chunks)"):
        for i, d in enumerate(docs, 1):
            st.markdown(f"**{i}.** start_index: `{d.get('start_index')}`")
            st.text(d["text"][:600])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources") and show_sources:
            render_sources(m["sources"])

# ---------- New question ----------
if question := st.chat_input("Ask about the Universe..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving..."):
            docs = vectorstore.similarity_search(question, k=k)

        llm = ChatGroq(model=LLM_MODEL, temperature=0)
        chain = prompt | llm | StrOutputParser()
        answer = st.write_stream(
            chain.stream({"context": format_docs(docs), "question": question})
        )

        sources = [
            {"text": d.page_content, "start_index": d.metadata.get("start_index")}
            for d in docs
        ]
        if show_sources:
            render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
