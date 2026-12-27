"""以 FastEmbed ONNX 執行中文向量嵌入，供 Streamlit Cloud 使用。"""


class FastEmbedder:
    """提供與 OllamaEmbedder 相同的方法介面，避免改動共用檢索流程。"""

    def __init__(self, model: str = "BAAI/bge-small-zh-v1.5", batch_size: int = 32):
        # 延後匯入可讓只使用本機 Ollama 的 FastAPI 模式不必載入 FastEmbed runtime。
        from fastembed import TextEmbedding

        self.model_name = model
        self.batch_size = batch_size
        self.model = TextEmbedding(model_name=model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批次編碼文件片段，將 ONNX 向量轉成 Chroma 接受的 Python float 清單。"""
        if not texts:
            return []
        vectors = self.model.embed(texts, batch_size=self.batch_size)
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        """依 BGE 中文檢索建議為短查詢加上任務提示，再產生查詢向量。"""
        instruction = "為這個句子生成表示以用於檢索相關文章："
        return self.embed_documents([f"{instruction}{text}"])[0]
