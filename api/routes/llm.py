from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from rag.rag_service import RAGService

# 定義 FastAPI 的路由器，並設置前綴為 "/llm" 和標籤為 "llm"。
router = APIRouter(prefix="/llm", tags=["llm"])


class ChatRequest(BaseModel):
    message: str


class SourceReference(BaseModel):
    source: str
    page: int


class ChatResponse(BaseModel):
    user_message: str
    llm_response: str
    sources: list[SourceReference]
    # 回傳每段實際檢索文字，供作品展示頁呈現 RAG 答案依據。
    retrieved_contexts: list[str]

# 定義一個依賴函數，用於從 FastAPI 的請求中獲取 RAGService 實例。
def get_rag_service(request: Request) -> RAGService:
    return request.app.state.rag_service

# 定義一個 POST 路由 "/chat"，用於接收用戶的聊天請求，並使用 RAGService 生成回答。
@router.post("/chat", response_model=ChatResponse)
def chat_with_llm(
    body: ChatRequest,
    service: RAGService = Depends(get_rag_service),
) -> ChatResponse:
    result = service.ask(body.message)
    return ChatResponse(
        user_message=body.message,
        llm_response=result["answer"],
        sources=result["sources"],
        retrieved_contexts=result.get("retrieved_contexts", []),
    )
