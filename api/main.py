from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from api.routes.llm import router as llm_router
from config.setting import load_settings
from ingestion.stores.chroma_store import ChromaVectorStore
from llm.providers.ollama_embeddings import OllamaEmbedder
from llm.providers.ollama_provider import OllamaProvider
from llm.providers.llm_service import LLMService
from rag.rag_service import RAGService
from rag.retriever import RAGRetriever

# 定義一個異步上下文管理器，用於在 FastAPI 應用程序的生命週期中加載設置，初始化 LLMService，並將其存儲在應用程序的狀態中。
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()

    provider = OllamaProvider(
        base_url=settings.ollama.base_url,
        model=settings.ollama.model,
        temperature=settings.generation.temperature,
        num_predict=settings.generation.num_predict,
    )
    llm_service = LLMService(provider)

    project_root = Path(__file__).resolve().parents[1]
    persist_directory = Path(settings.chroma.persist_directory)
    if not persist_directory.is_absolute():
        persist_directory = project_root / persist_directory

    # 初始化 ChromaVectorStore 和 OllamaEmbedder，並將它們用於創建 RAGRetriever 實例。
    vector_store = ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=settings.chroma.collection,
    )
    
    embedder = OllamaEmbedder(
        base_url=settings.ollama.base_url,
        model=settings.embedding.model,
    )
    
    retriever = RAGRetriever(embedder, vector_store)
    
    # 初始化 RAGService，並將其存儲在應用程序的狀態中。
    app.state.rag_service = RAGService(
        retriever=retriever,
        llm_service=llm_service,
        top_k=settings.rag.top_k,
    )

    yield


app = FastAPI(
    title="Enterprise RAG",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(llm_router)
