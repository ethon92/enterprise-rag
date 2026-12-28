from pathlib import Path

import yaml
from pydantic import BaseModel


class OllamaSettings(BaseModel):
    base_url: str
    model: str


class OpenRouterSettings(BaseModel):
    """保存雲端聊天模型的 API 設定與獨立輸出 token 上限。"""

    base_url: str = "https://openrouter.ai/api/v1"
    model: str = "openrouter/free"
    # OpenRouter 的部分路由會把輸出 token 用於內部推理，需保留足夠空間產生可見回答。
    max_tokens: int = 2048


class GenerationSettings(BaseModel):
    temperature: float
    num_predict: int


class EmbeddingSettings(BaseModel):
    model: str


class ChromaSettings(BaseModel):
    collection: str
    persist_directory: str


class RagSettings(BaseModel):
    top_k: int = 4


class EvaluationSettings(BaseModel):
    """集中保存評估資料集、報告位置與本機 judge 模型的執行參數。"""

    dataset_path: str
    report_directory: str
    judge_model: str
    judge_num_predict: int = 512
    faithfulness_num_predict: int = 2048
    # 單一 Ollama judge 同時只跑一個 Ragas 指標，減少本機推論資源競爭與請求逾時。
    metric_concurrency: int = 1
    # 評估模型在長 prompt 下可能需要較久生成，統一控制 judge 與 embedding client 的期限。
    request_timeout: int = 600
    version: str = "2.0.0"


class Settings(BaseModel):
    provider: str
    ollama: OllamaSettings
    openrouter: OpenRouterSettings
    generation: GenerationSettings
    embedding: EmbeddingSettings
    chroma: ChromaSettings
    rag: RagSettings
    # 評估設定沿用同一份 YAML，避免資料集及 judge 參數散落在程式碼中。
    evaluation: EvaluationSettings

# 定義一個函數，用於從 "model_config.yaml" 文件中加載設置，並返回一個 Settings 實例。
def load_settings() -> Settings:
    config_path = Path(__file__).with_name("model_config.yaml")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return Settings.model_validate(data)
