# RAG_Test
import os
from getpass import getpass

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
print("GROQ_API_KEY configured:", GROQ_API_KEY)
print("TAVILY_API_KEY configured:", TAVILY_API_KEY)
print("PINECONE_API_KEY configured:", PINECONE_API_KEY)

# Load Document
from langchain_community.document_loaders import WebBaseLoader

SOURCE_URL = "https://nasa.fandom.com/wiki/Universe"

loader = WebBaseLoader(
    web_paths=(SOURCE_URL,),
    requests_kwargs={
        "headers": {
            "User-Agent": "Mozilla/5.0 Agentic-RAG-Industry-Demo"
        }
    },
)

raw_docs = loader.load()

print("Loaded documents:", len(raw_docs))
print("Source:", raw_docs[0].metadata.get("source"))
print("\nPreview:\n")
#print(raw_docs[0].page_content[:10000])
### Split the Documents
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True,
)

chunks = splitter.split_documents(raw_docs)

print("Total chunks:", len(chunks))
print("\nFirst chunk preview:\n")
#print(chunks[0].page_content[:900])
### Create Free Local Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)


sample_vector = embeddings.embed_query("What is Agentic RAG?")
print("Embedding dimensions:", len(sample_vector))
### Create Pinecone Vector
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
import time

INDEX_NAME = "galaxy-rag-kb"
NAMESPACE = "galaxy-rag"

# Connect to Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)

# Create the index only if it does not already exist.
existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]


if INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        )
    )

    # Wait until Pinecone reports the new index as ready.
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)

vectorstore_upsert = PineconeVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name=INDEX_NAME,
    namespace=NAMESPACE,
)

retriever_upsert = vectorstore_upsert.as_retriever(
    search_kwargs={
        "k": 4,
        "namespace": NAMESPACE,
    }
)
print("Pinecone index ready:", INDEX_NAME)
# Load existing Pinecone index
index = pc.Index(INDEX_NAME)

# Connect existing index with LangChain
vectorstore = PineconeVectorStore(
    index=index,
    embedding=embeddings,
    namespace=NAMESPACE,
)

retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 4,
        "namespace": NAMESPACE,
    }
)

print("Existing Pinecone index loaded:", INDEX_NAME)
### Test Private KB Retrieval
test_question = " Dark matter is estimated to constitute what percentage of the total mass–energy in the Universe?"

kb_docs = retriever.invoke(test_question)

for i, doc in enumerate(kb_docs, 1):
    print(f"\n--- KB RESULT {i} ---")
    print("Source:", doc.metadata.get("source"))
    print(doc.page_content[:700])
### Initialize grok LLM
from langchain_groq import ChatGroq

llm_grok = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
)

print(llm_grok.invoke("Explain Agentic RAG in one sentence.").content)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

def format_docs(docs):
    return "\n\n".join(
        f"[Source: {d.metadata.get('source')}]\n{d.page_content}" for d in docs
    )

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer the question using ONLY the context below. "
     "If the answer is not in the context, say you don't know.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])

rag_chain = (
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm_grok
    | StrOutputParser()
)

question = "Dark matter is estimated to constitute what percentage of the total mass-energy in the Universe?"
print(rag_chain.invoke(question))

question = "What is RAG?"
print(rag_chain.invoke(question))
