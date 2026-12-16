from pathlib import Path

import requests

from llm.providers.base_provider import BaseLLMProvider

# 定義本地端 Ollama LLM 提供者，繼承自 BaseLLMProvider，實現 generate 方法。
class OllamaProvider(BaseLLMProvider):

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        num_predict: int,
        system_prompt: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_predict = num_predict

        # 讀取系統提示詞，從 prompts/system_prompt.txt 文件中讀取內容，並去除首尾空白字符。
        if system_prompt is None:
            prompt_path = (
                Path(__file__).resolve().parents[2]
                / "prompts"
                / "system_prompt.txt"
            )
            system_prompt = prompt_path.read_text(encoding="utf-8").strip()

        self.system_prompt = system_prompt

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None
    ) -> str:

        effective_system_prompt = (
            system_prompt if system_prompt is not None else self.system_prompt
        )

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

        if effective_system_prompt:
            payload["system"] = effective_system_prompt

        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=180
        )
    # 當 response 狀態碼不是 200 時，raise_for_status() 會拋出 HTTPError，這樣可以讓使用者知道請求失敗的原因。
        response.raise_for_status()

        return response.json()["response"]
