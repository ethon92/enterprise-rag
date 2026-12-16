from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from llm.providers.llm_service import LLMService

# 定義 FastAPI 的路由器，並設置前綴為 "/llm" 和標籤為 "llm"。
router = APIRouter(prefix="/llm", tags=["llm"])


class ChatRequest(BaseModel):
    message: str
    system_prompt: str | None = None


class ChatResponse(BaseModel):
    user_message: str
    llm_response: str

# 定義一個依賴函數，用於從 FastAPI 的請求中獲取 LLMService 實例。
def get_llm_service(request: Request) -> LLMService:
    return request.app.state.llm_service

# 定義一個 POST 路由 "/chat"，用於接收用戶的聊天請求，並使用 LLMService 生成回答。
@router.post("/chat", response_model=ChatResponse)
def chat_with_llm(
    body: ChatRequest,
    service: LLMService = Depends(get_llm_service),
) -> ChatResponse:
    answer = service.ask(body.message, system_prompt=body.system_prompt)
    return ChatResponse(user_message=body.message, llm_response=answer)