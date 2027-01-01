from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from fastapi import FastAPI

from api.routes.llm import router as llm_router
from config.setting import load_settings
from ingestion.ingest_pdf import ingest_pdfs
from ingestion.stores.chroma_store import ChromaVectorStore
from llm.providers.ollama_embeddings import OllamaEmbedder
from llm.providers.ollama_provider import OllamaProvider
from llm.providers.llm_service import LLMService
from rag.rag_service import RAGService
from rag.retriever import RAGRetriever


LOGGER = logging.getLogger(__name__)


def _is_truthy_env(name: str, default: bool = False) -> bool:
    """解析布林型環境變數，支援常見的 true/1/yes/on 寫法。"""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


# 定義一個異步上下文管理器，用於在 FastAPI 應用程序的生命週期中加載設置、
# 視環境變數決定是否自動初始化空向量庫，並將 RAGService 存儲在應用程序狀態中。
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

    # 初始化 ChromaVectorStore，確認持久化目錄與 collection 已建立。
    vector_store = ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=settings.chroma.collection,
    )

    # 容器化首次啟動時使用空 named volume，啟用 AUTO_INGEST_IF_EMPTY 會自動呼叫 Ollama
    # 嵌入並匯入 ingestion/docs 內的 PDF；若已有資料則直接跳過避免重複索引。
    if _is_truthy_env("AUTO_INGEST_IF_EMPTY", default=False) and vector_store.collection.count() == 0:
        LOGGER.info(
            "Chroma collection '%s' 目前為空，開始自動匯入參考 PDF。",
            settings.chroma.collection,
        )
        total_chunks = ingest_pdfs()
        LOGGER.info("自動匯入完成，共寫入 %d 個 chunks。", total_chunks)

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


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """提供輕量健康檢查端點，供 Docker healthcheck 與反向代理確認 API 已可接收請求。"""
    return {"status": "ok"}
