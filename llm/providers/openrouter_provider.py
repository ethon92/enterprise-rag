"""透過 OpenRouter 相容的 Chat Completions API 產生 RAG 回答。"""

from pathlib import Path

import requests

from llm.providers.base_provider import BaseLLMProvider


class OpenRouterProvider(BaseLLMProvider):
    """使用 OpenRouter API key 和指定模型替代雲端環境無法連線的本機 Ollama。"""

    def __init__(
        self,
        api_key: str,
        model: str = "openrouter/free",
        base_url: str = "https://openrouter.ai/api/v1",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: int = 120,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

        # 系統提示詞和本機 Ollama 共用，讓兩種部署模式維持相同的回答規則。
        prompt_path = Path(__file__).resolve().parents[2] / "prompts" / "system_prompt.txt"
        self.system_prompt = prompt_path.read_text(encoding="utf-8").strip()

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """送出非串流對話請求並回傳模型文字，HTTP 錯誤會交由呼叫端顯示。"""
        effective_system_prompt = (
            system_prompt if system_prompt is not None else self.system_prompt
        )
        messages = []
        if effective_system_prompt:
            messages.append({"role": "system", "content": effective_system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-Title": "Enterprise RAG",
            },
            json={
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "stream": False,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()

        # 即使 HTTP 狀態是 200，OpenRouter 仍可能在回應本文或單一 choice 中帶有錯誤。
        # 先檢查這些欄位，避免後續把錯誤誤判成模型沒有文字回答。
        payload = response.json()
        choice = (payload.get("choices") or [{}])[0]
        error = payload.get("error") or choice.get("error")
        if error:
            error_message = (
                error.get("message", str(error))
                if isinstance(error, dict)
                else str(error)
            )
            raise RuntimeError(f"OpenRouter 回報生成錯誤：{error_message}")

        message = choice.get("message") or {}
        content = message.get("content")

        # OpenRouter 多數回應是字串；部分相容端點會回傳分段內容，僅合併文字區塊，
        # 不把圖片、音訊或其他非文字資料轉成錯誤的字串表示。
        if isinstance(content, list):
            content = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
                and part.get("type") in {"text", "output_text"}
                and isinstance(part.get("text"), str)
            )
        elif not isinstance(content, str):
            content = ""

        content = content.strip()
        if content:
            return content

        # 不回傳 reasoning 內容，避免把模型內部推理當成面向使用者的答案。
        # 以模型名稱、結束原因和生成 ID 提供可在 OpenRouter logs 對照的診斷資訊。
        finish_reason = choice.get("finish_reason") or "未提供"
        actual_model = payload.get("model") or self.model
        generation_id = (
            payload.get("id") or response.headers.get("X-Generation-Id") or "未提供"
        )
        if message.get("tool_calls"):
            reason = "模型只回傳工具呼叫，但此 provider 尚未啟用工具執行"
        elif finish_reason == "length":
            reason = (
                "模型可能已將輸出 token 預算用於內部推理；"
                "請提高 OpenRouter max_tokens 或改用非推理模型"
            )
        else:
            reason = "模型未產生可顯示的文字內容"
        raise ValueError(
            "OpenRouter 沒有回傳文字答案："
            f"{reason}（model={actual_model}, finish_reason={finish_reason}, "
            f"generation_id={generation_id}）"
        )
