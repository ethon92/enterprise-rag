from llm.providers.base_provider import BaseLLMProvider

# 定義 LLMService 類別，負責與 LLM 提供者進行互動，並提供 ask 方法來向 LLM 提問。
class LLMService:

    def __init__(self, provider: BaseLLMProvider):
        self.provider = provider

    def ask(
        self,
        question: str,
        system_prompt: str | None = None
    ) -> str:

        # 使用提供者的 generate 方法來生成回答，並傳入問題和系統提示。
        return self.provider.generate(
            prompt=question,
            system_prompt=system_prompt
        )