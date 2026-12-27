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
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("OpenRouter response did not contain plain text content")
        return content.strip()
