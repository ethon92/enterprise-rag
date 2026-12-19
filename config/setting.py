from pathlib import Path

import yaml
from pydantic import BaseModel


class OllamaSettings(BaseModel):
    base_url: str
    model: str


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


class Settings(BaseModel):
    provider: str
    ollama: OllamaSettings
    generation: GenerationSettings
    embedding: EmbeddingSettings
    chroma: ChromaSettings
    rag: RagSettings

# 定義一個函數，用於從 "model_config.yaml" 文件中加載設置，並返回一個 Settings 實例。
def load_settings() -> Settings:
    config_path = Path(__file__).with_name("model_config.yaml")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return Settings.model_validate(data)
