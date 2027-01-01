import os
from pathlib import Path

import yaml
from pydantic import BaseModel


class OllamaSettings(BaseModel):
    base_url: str
    model: str


class OpenRouterSettings(BaseModel):
    """保存雲端聊天模型的 API 設定"""

    base_url: str = "https://openrouter.ai/api/v1"
    model: str = "openrouter/free"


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


def _apply_env_overrides(data: dict) -> dict:
    """套用環境變數覆寫 YAML 設定，讓容器部署不需修改設定檔即可切換連線位址與模型。

    未設定或僅含空白字元的環境變數會被忽略，以維持本機開發環境的 YAML 預設行為。
    """
    env_mappings = (
        ("ollama", "base_url", "OLLAMA_BASE_URL"),
        ("ollama", "model", "OLLAMA_MODEL"),
        ("embedding", "model", "EMBEDDING_MODEL"),
        ("chroma", "collection", "CHROMA_COLLECTION"),
        ("chroma", "persist_directory", "CHROMA_PERSIST_DIRECTORY"),
    )
    for section, key, env_name in env_mappings:
        raw_value = os.getenv(env_name)
        if raw_value is None:
            continue
        cleaned_value = raw_value.strip()
        if not cleaned_value:
            continue
        data.setdefault(section, {})[key] = cleaned_value
    return data


# 讀取 "model_config.yaml" 並套用選填環境變數覆寫，經 Pydantic 驗證後回傳 Settings 實例。
def load_settings() -> Settings:
    config_path = Path(__file__).with_name("model_config.yaml")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data = _apply_env_overrides(data)
    return Settings.model_validate(data)
