import requests

# OllamaEmbedder 用於將文本嵌入到向量空間中，使用 Ollama API。
class OllamaEmbedder:
    def __init__(self, base_url: str, model: str, batch_size: int = 32):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch_size = batch_size

    # embed_documents 方法接受一個文本列表，將其分批發送到 Ollama API 以獲取嵌入向量，並返回嵌入向量的列表。
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            response = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": batch},
                timeout=180,
            )
            response.raise_for_status()
            batch_embeddings = response.json()["embeddings"]
            if len(batch_embeddings) != len(batch):
                raise ValueError("Ollama returned a different number of embeddings than inputs")
            embeddings.extend(batch_embeddings)

        return embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
