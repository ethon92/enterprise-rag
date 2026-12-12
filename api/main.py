from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from api.routes.llm import router as llm_router
from config.setting import load_settings
from llm.providers.ollama_provider import OllamaProvider
from llm.providers.llm_service import LLMService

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
    app.state.llm_service = LLMService(provider)

    yield


app = FastAPI(
    title="Enterprise RAG",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(llm_router)