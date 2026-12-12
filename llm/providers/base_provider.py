from abc import ABC, abstractmethod

# 定義抽象方法，所有 LLM 提供者都應該繼承此類並實現 generate 方法。
class BaseLLMProvider(ABC):

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None
    ) -> str:
        pass