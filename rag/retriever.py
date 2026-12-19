from ingestion.stores.chroma_store import ChromaVectorStore
from llm.providers.ollama_embeddings import OllamaEmbedder

# RAGRetriever 類用於從向量存儲中檢索與問題相關的文檔。
class RAGRetriever:
    def __init__(self, embedder: OllamaEmbedder, vector_store: ChromaVectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    # retrieve 方法接受一個問題和 top_k 參數，返回與問題最相關的文檔列表。
    def retrieve(self, question: str, top_k: int) -> list[dict]:
        query_embedding = self.embedder.embed_query(question)
        return self.vector_store.search(query_embedding, top_k=top_k)
