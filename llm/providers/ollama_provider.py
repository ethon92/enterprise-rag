import requests

from llm.providers.base_provider import BaseLLMProvider

# 定義本地端 Ollama LLM 提供者，繼承自 BaseLLMProvider，實現 generate 方法。
class OllamaProvider(BaseLLMProvider):

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.2,
        num_predict: int = 512,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_predict = num_predict

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None
    ) -> str:

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        }

        if system_prompt:
            payload["system"] = system_prompt

        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=180
        )
    # 當 response 狀態碼不是 200 時，raise_for_status() 會拋出 HTTPError，這樣可以讓使用者知道請求失敗的原因。
        response.raise_for_status()

        return response.json()["response"]