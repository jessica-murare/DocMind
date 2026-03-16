# src/retriever.py
from typing import List
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


class HybridRetriever:
    def __init__(
        self,
        vector_db,
        chunks: List[Document],
        top_k: int = 5,
        bm25_weight: float = 0.4,
        vector_weight: float = 0.6,
    ):
        self.vector_db = vector_db
        self.chunks = chunks
        self.top_k = top_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

        tokenized = [doc.page_content.lower().split() for doc in chunks]
        self.bm25 = BM25Okapi(tokenized)

    def _bm25_search(self, query: str, top_k: int):
        scores = self.bm25.get_scores(query.lower().split())
        scored = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def _normalize(self, scores: List[float]) -> List[float]:
        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            return [1.0] * len(scores)
        return [(s - min_s) / (max_s - min_s) for s in scores]

    def retrieve(self, query: str, top_k: int = None) -> List[Document]:
        k = top_k or self.top_k
        fetch_k = k * 3

        # Vector search
        vector_results = self.vector_db.retrieve_with_scores(query, top_k=fetch_k)
        vector_docs = [d for d, _ in vector_results]
        vector_scores = [s for _, s in vector_results]

        # BM25 search
        bm25_results = self._bm25_search(query, fetch_k)
        bm25_docs = [d for d, _ in bm25_results]
        bm25_scores = [s for _, s in bm25_results]

        # Normalize
        norm_vector = self._normalize(vector_scores) if vector_scores else []
        norm_bm25 = self._normalize(bm25_scores) if bm25_scores else []

        # Merge
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for doc, score in zip(vector_docs, norm_vector):
            key = doc.page_content[:100]
            scores[key] = self.vector_weight * score
            doc_map[key] = doc

        for doc, score in zip(bm25_docs, norm_bm25):
            key = doc.page_content[:100]
            if key in scores:
                scores[key] += self.bm25_weight * score
            else:
                scores[key] = self.bm25_weight * score
                doc_map[key] = doc

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[key] for key, _ in ranked[:k]]


class ReRanker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        print(f"  Loading re-ranker: {model}")
        self.model = CrossEncoder(model)

    def rerank(
        self, query: str, chunks: List[Document], top_k: int = 5
    ) -> List[Document]:
        if not chunks:
            return []
        pairs = [[query, chunk.page_content] for chunk in chunks]
        scores = self.model.predict(pairs)
        scored = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        for doc, score in scored[:top_k]:
            doc.metadata["rerank_score"] = round(float(score), 4)
        return [doc for doc, _ in scored[:top_k]]