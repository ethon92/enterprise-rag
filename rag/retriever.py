import math
import re

from ingestion.stores.chroma_store import ChromaVectorStore
from llm.providers.ollama_embeddings import OllamaEmbedder


_PRODUCT_QUERY_HINTS = ("產品", "商品", "方案", "服務")
_PRODUCT_CONTEXT_TERMS = "產品 方案 服務"


def _lexical_terms(text: str) -> set[str]:
    """將中英文查詢切成可比對詞彙，補足中文沒有空白分詞的限制。"""
    normalized = text.lower()
    terms = set(re.findall(r"[a-z0-9]+", normalized))
    for phrase in re.findall(r"[\u4e00-\u9fff]+", normalized):
        # 以相鄰雙字作為中文詞彙近似，讓「產品」「電信」等詞能與不同長度片段比對。
        terms.update(phrase[index:index + 2] for index in range(len(phrase) - 1))
    return terms


# RAGRetriever 負責將使用者問題與向量資料庫中的文檔進行檢索，並返回最相關的文檔列表。
class RAGRetriever:
    def __init__(self, embedder: OllamaEmbedder, vector_store: ChromaVectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    # retrieve 方法接受一個問題和 top_k 參數，返回與問題最相關的文檔列表。
    def retrieve(self, question: str, top_k: int) -> list[dict]:
        query_embedding = self.embedder.embed_query(question)
        # 先取較大的向量候選集合，再以詞彙命中與表格主題重排；直接只取 top_k
        # 會讓相關產品列在混合排序前就被排除，無法改善表格查詢的召回率。
        candidate_count = max(top_k * 8, 32)
        candidates = self.vector_store.search(query_embedding, top_k=candidate_count)
        if len(candidates) <= 1:
            return candidates[:top_k]

        is_product_query = any(hint in question for hint in _PRODUCT_QUERY_HINTS)
        retrieval_text = (
            f"{question} {_PRODUCT_CONTEXT_TERMS}" if is_product_query else question
        )
        query_terms = _lexical_terms(retrieval_text)
        if not query_terms:
            return candidates[:top_k]

        # 以候選集合中的文件頻率計算 IDF，降低「公司」「服務」等常見詞的影響，
        # 並提高只出現在少數候選片段中的產品關鍵詞權重。
        term_document_frequency = {
            term: sum(term in _lexical_terms(candidate["text"]) for candidate in candidates)
            for term in query_terms
        }
        term_weights = {
            term: math.log(1 + (len(candidates) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in term_document_frequency.items()
        }
        total_weight = sum(term_weights.values()) or 1.0

        ranked = []
        for candidate in candidates:
            document_terms = _lexical_terms(candidate["text"])
            lexical_score = sum(
                weight for term, weight in term_weights.items() if term in document_terms
            ) / total_weight
            # Chroma cosine distance 越低越相似；將其轉成 0 到 1 的語意相似度。
            semantic_score = max(0.0, min(1.0, 1.0 - float(candidate["distance"])))
            topic_score = (
                1.0
                if is_product_query
                and candidate["metadata"].get("topic") == "products_services"
                else 0.0
            )
            # 語意檢索仍是主要排序依據；關鍵詞與產品表格標記負責把明確產品列往前推。
            hybrid_score = (
                0.45 * semantic_score + 0.45 * lexical_score + 0.10 * topic_score
            )
            # 籠統的「有哪些產品」查詢需要完整目錄才能支援整份標準答案，
            # 因此把跨頁完整目錄置於只涵蓋單一產品的列級片段之前。
            if (
                is_product_query
                and candidate["metadata"].get("chunk_role") == "complete_catalog"
            ):
                hybrid_score += 0.25
            ranked.append((hybrid_score, candidate))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [candidate for _, candidate in ranked[:top_k]]
