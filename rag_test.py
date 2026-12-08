"""
RAG test: WebBaseLoader -> split -> HF embeddings -> Pinecone -> Groq LLM.

Install:
    pip install -r requirements.txt

.env file:
    GROQ_API_KEY=...
    PINECONE_API_KEY=...
    TAVILY_API_KEY=...   # optional, only if you add a web-search tool later

Usage:
    python rag_test.py                          # interactive prompt
    python rag_test.py "What is dark matter?"   # one or more questions
    python rag_test.py --reindex "..."          # force re-load and re-upsert the page
"""
import argparse
import os
import sys
import time

import numpy as np
from dotenv import load_dotenv

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

SOURCE_URL = "https://nasa.fandom.com/wiki/Universe"
INDEX_NAME = "galaxy-rag-kb"
NAMESPACE = "galaxy-rag"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
LLM_MODEL = "openai/gpt-oss-120b"
MODEL_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


class FastEmbedder(Embeddings):
    """ONNX build of all-MiniLM-L6-v2 (no PyTorch, far less RAM than sentence-transformers).
    Same model and 384 dims, so it works with your existing Pinecone index."""

    def __init__(self, model_name=EMBED_MODEL, cache_dir=MODEL_CACHE):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    @staticmethod
    def _norm(v):
        v = np.asarray(v, dtype="float32")
        return (v / (np.linalg.norm(v) + 1e-12)).tolist()

    def embed_documents(self, texts):
        return [self._norm(v) for v in self.model.embed(list(texts))]

    def embed_query(self, text):
        return self._norm(next(iter(self.model.embed([text]))))


def get_embeddings():
    return FastEmbedder()


def check_env():
    load_dotenv()
    missing = [k for k in ("GROQ_API_KEY", "PINECONE_API_KEY") if not os.getenv(k)]
    if missing:
        sys.exit(f"Missing environment variables: {', '.join(missing)}")
    # Never print the actual keys, only whether they are set.
    for k in ("GROQ_API_KEY", "PINECONE_API_KEY", "TAVILY_API_KEY"):
        print(f"{k} configured:", bool(os.getenv(k)))


def load_and_split():
    loader = WebBaseLoader(
        web_paths=(SOURCE_URL,),
        requests_kwargs={"headers": {"User-Agent": "Mozilla/5.0 Agentic-RAG-Industry-Demo"}},
    )
    raw_docs = loader.load()
    print("Loaded documents:", len(raw_docs), "| Source:", raw_docs[0].metadata.get("source"))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, add_start_index=True
    )
    chunks = splitter.split_documents(raw_docs)
    print("Total chunks:", len(chunks))
    return chunks


def get_vectorstore(embeddings, reindex=False):
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    existing = [i["name"] for i in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(1)

    index = pc.Index(INDEX_NAME)
    stats = index.describe_index_stats()
    count = stats.namespaces.get(NAMESPACE).vector_count if NAMESPACE in stats.namespaces else 0

    if count == 0 or reindex:
        print("Upserting chunks into Pinecone...")
        chunks = load_and_split()
        PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            index_name=INDEX_NAME,
            namespace=NAMESPACE,
        )
        time.sleep(5)  # serverless indexes need a moment before new vectors are queryable
    else:
        print(f"Using existing index '{INDEX_NAME}' ({count} vectors in '{NAMESPACE}')")

    return PineconeVectorStore(index=index, embedding=embeddings, namespace=NAMESPACE)


def format_docs(docs):
    return "\n\n".join(f"[Source: {d.metadata.get('source')}]\n{d.page_content}" for d in docs)


def build_chain(retriever):
    llm = ChatGroq(model=LLM_MODEL, temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant. Answer the question using ONLY the context below. "
         "If the answer is not in the context, say you don't know.\n\n"
         "Context:\n{context}"),
        ("human", "{question}"),
    ])
    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def main():
    parser = argparse.ArgumentParser(description="RAG over a web page using Pinecone + Groq")
    parser.add_argument("questions", nargs="*", help="Questions to ask (omit for interactive mode)")
    parser.add_argument("--reindex", action="store_true", help="Re-load the page and upsert again")
    parser.add_argument("-k", type=int, default=4, help="Number of chunks to retrieve")
    args = parser.parse_args()

    check_env()

    embeddings = get_embeddings()
    vectorstore = get_vectorstore(embeddings, reindex=args.reindex)
    retriever = vectorstore.as_retriever(search_kwargs={"k": args.k})
    chain = build_chain(retriever)

    if args.questions:
        for q in args.questions:
            print(f"\nQ: {q}\nA: {chain.invoke(q)}")
        return

    print("\nAsk a question (empty line or 'exit' to quit).")
    while True:
        try:
            q = input("\nQ: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        print("A:", chain.invoke(q))


if __name__ == "__main__":
    main()