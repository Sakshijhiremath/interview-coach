"""Search over CV chunks using a Qdrant in-memory vector store."""
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient, models

from .cv_parser import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class CVIndex:
    COLLECTION = "cv"

    def __init__(self, chunks: list[Chunk], embedder) -> None:
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.embedder = embedder
        self.support_threshold = embedder.support_threshold
        self.partial_threshold = embedder.partial_threshold

        embedder.fit([c.text for c in chunks])
        vectors = embedder.embed([c.text for c in chunks]) if chunks else np.zeros((0, 1))
        self._client = QdrantClient(":memory:")
        if chunks:
            self._client.create_collection(
                self.COLLECTION,
                vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
            )
            self._client.upsert(
                self.COLLECTION,
                points=[
                    models.PointStruct(id=i, vector=v.tolist(), payload={"chunk_id": c.id})
                    for i, (v, c) in enumerate(zip(vectors, chunks))
                ],
            )

    def search(self, text: str, k: int = 3) -> list[Hit]:
        if not self.chunks or not text.strip():
            return []
        vector = self.embedder.embed([text])[0]
        result = self._client.query_points(self.COLLECTION, query=vector.tolist(), limit=k)
        return [Hit(self.by_id[p.payload["chunk_id"]], float(p.score)) for p in result.points]

    def full_text(self) -> str:
        return "\n".join(c.text for c in self.chunks)
