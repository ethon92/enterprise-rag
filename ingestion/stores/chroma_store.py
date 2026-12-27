from pathlib import Path

import chromadb

# ChromaVectorStore 是一個用於將文本塊和其嵌入向量存儲到 Chroma 向量數據庫的類。
# 它提供了初始化 Chroma 客戶端、創建或獲取集合，以及替換特定源的文本塊和嵌入的方法。
class ChromaVectorStore:
    def __init__(self, persist_directory: str | Path | None, collection_name: str):
        # Streamlit Cloud 使用記憶體版 collection，避免把暫存磁碟誤當成持久資料庫。
        # 本機 API 和 ingestion 仍傳入資料夾路徑，沿用既有的持久化行為。
        self.client = (
            chromadb.EphemeralClient()
            if persist_directory is None
            else chromadb.PersistentClient(path=str(persist_directory))
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # replace_source 方法用於替換特定源的文本塊和嵌入。
    # 首先檢查文本塊和嵌入的數量是否匹配，然後刪除舊的文本塊，最後將新的文本塊、元數據和嵌入上傳到 Chroma 集合中。
    def replace_source(self, source: str, chunks: list[dict], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")

        self.collection.delete(where={"source": source})
        if not chunks:
            return

        self.collection.upsert(
            ids=[chunk["id"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[chunk["metadata"] for chunk in chunks],
            embeddings=embeddings,
        )

    # search 方法用於在 Chroma 集合中查詢與給定嵌入向量最相似的文本塊。
    def search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        if self.collection.count() == 0:
            return []

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        return [
            {"text": text, "metadata": metadata, "distance": distance}
            for text, metadata, distance in zip(documents, metadatas, distances)
        ]
