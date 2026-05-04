"""Module 2: Hybrid Search — BM25 (Vietnamese) + Dense (OpenAI) + RRF."""

import os, sys, time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME, EMBEDDING_MODEL,
                    EMBEDDING_DIM, BM25_TOP_K, DENSE_TOP_K, HYBRID_TOP_K, OPENAI_API_KEY)


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: dict
    method: str  # "bm25", "dense", "hybrid"


def segment_vietnamese(text: str) -> str:
    """Segment Vietnamese text into words using underthesea.
    Replaces underscores in compound tokens so BM25 can match individual parts.
    """
    from underthesea import word_tokenize
    segmented = word_tokenize(text, format="text")
    return segmented.replace("_", " ")


class BM25Search:
    def __init__(self) -> None:
        self.corpus_tokens: list[list[str]] = []
        self.documents: list[dict] = []
        self.bm25 = None

    def index(self, chunks: list[dict]) -> None:
        """Build BM25 index from chunks."""
        from rank_bm25 import BM25Okapi

        self.documents = chunks
        self.corpus_tokens = [
            segment_vietnamese(chunk["text"]).split() for chunk in chunks
        ]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[SearchResult]:
        """Search using BM25."""
        if self.bm25 is None or not self.documents:
            return []

        tokenized_query = segment_vietnamese(query).split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results: list[SearchResult] = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append(SearchResult(
                    text=self.documents[idx]["text"],
                    score=float(scores[idx]),
                    metadata=self.documents[idx].get("metadata", {}),
                    method="bm25",
                ))
        return results


class DenseSearch:
    """Dense vector search using OpenAI text-embedding-3-small + Qdrant."""

    def __init__(self) -> None:
        from qdrant_client import QdrantClient
        from openai import OpenAI
        self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self._openai = OpenAI(api_key=OPENAI_API_KEY)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using OpenAI text-embedding-3-small."""
        response = self._openai.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def index(self, chunks: list[dict], collection: str = COLLECTION_NAME) -> None:
        """Index chunks into Qdrant."""
        from qdrant_client.models import Distance, VectorParams, PointStruct

        self.client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )

        texts = [c["text"] for c in chunks]
        # Embed in batches of 100 to stay within API limits
        batch_size = 100
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            all_vectors.extend(self._embed(batch))

        points = [
            PointStruct(
                id=i,
                vector=all_vectors[i],
                payload={**c.get("metadata", {}), "text": c["text"]},
            )
            for i, c in enumerate(chunks)
        ]
        for start in range(0, len(points), batch_size):
            self.client.upsert(collection_name=collection, points=points[start:start + batch_size])

    def search(self, query: str, top_k: int = DENSE_TOP_K, collection: str = COLLECTION_NAME) -> list[SearchResult]:
        """Search using dense vectors."""
        query_vector = self._embed([query])[0]
        response = self.client.query_points(
            collection_name=collection, query=query_vector, limit=top_k
        )
        return [
            SearchResult(
                text=point.payload.get("text", ""),
                score=point.score,
                metadata={k: v for k, v in point.payload.items() if k != "text"},
                method="dense",
            )
            for point in response.points
        ]


def reciprocal_rank_fusion(results_list: list[list[SearchResult]], k: int = 60,
                           top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
    """Merge ranked lists using RRF: score(d) = sum 1/(k + rank)."""
    rrf_scores: dict[str, dict] = {}

    for result_list in results_list:
        for rank, result in enumerate(result_list):
            key = result.text
            if key not in rrf_scores:
                rrf_scores[key] = {"score": 0.0, "result": result}
            rrf_scores[key]["score"] += 1.0 / (k + rank + 1)

    sorted_items = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)[:top_k]

    return [
        SearchResult(
            text=item["result"].text,
            score=item["score"],
            metadata=item["result"].metadata,
            method="hybrid",
        )
        for item in sorted_items
    ]


class HybridSearch:
    """Combines BM25 + Dense (OpenAI) + RRF."""
    def __init__(self) -> None:
        self.bm25 = BM25Search()
        self.dense = DenseSearch()

    def index(self, chunks: list[dict]) -> None:
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def search(self, query: str, top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
        bm25_results = self.bm25.search(query, top_k=BM25_TOP_K)
        dense_results = self.dense.search(query, top_k=DENSE_TOP_K)
        return reciprocal_rank_fusion([bm25_results, dense_results], top_k=top_k)


if __name__ == "__main__":
    print(f"Original:  Nhan vien duoc nghi phep nam")
    print(f"Segmented: {segment_vietnamese('Nhan vien duoc nghi phep nam')}")
