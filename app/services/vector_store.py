import json
import logging
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)


class VectorStore:
    """
    FAISS flat index paired with a JSON metadata sidecar.

    FAISS only stores float32 vectors; document metadata (filename, text, language)
    lives in a companion JSON file keyed by the same integer IDs.
    """

    def __init__(self, index_path: str, metadata_path: str, dimension: int) -> None:
        self._index_path = Path(index_path)
        self._metadata_path = Path(metadata_path)
        self._dimension = dimension
        self._metadata: dict[int, dict[str, Any]] = {}

        self._index = self._load_or_create_index()
        self._load_metadata()
        logger.info(
            "VectorStore ready. Index size: %d vectors, path: %s",
            self._index.ntotal,
            self._index_path,
        )

    def _load_or_create_index(self) -> faiss.IndexFlatIP:
        if self._index_path.exists():
            logger.info("Loading existing FAISS index from %s", self._index_path)
            return faiss.read_index(str(self._index_path))

        logger.info("Creating new FAISS IndexFlatIP with dimension %d", self._dimension)
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        return faiss.IndexFlatIP(self._dimension)

    def _load_metadata(self) -> None:
        if self._metadata_path.exists():
            with open(self._metadata_path, encoding="utf-8") as f:
                raw = json.load(f)
            # JSON keys are always strings; cast back to int for FAISS ID alignment.
            self._metadata = {int(k): v for k, v in raw.items()}
            logger.info("Loaded %d metadata entries.", len(self._metadata))

    def add(
        self,
        vectors: np.ndarray,
        doc_id: str,
        filename: str,
        chunks: list[str],
        language: str,
    ) -> None:
        if vectors.shape[0] == 0:
            return

        start_id = self._index.ntotal
        self._index.add(vectors)

        for i, chunk in enumerate(chunks):
            self._metadata[start_id + i] = {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": i,
                "content": chunk,
                "language": language,
            }

        self._persist()
        logger.info(
            "Added %d vectors for doc_id=%s. Total index size: %d",
            len(chunks),
            doc_id,
            self._index.ntotal,
        )

    def search(self, query_vector: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        if self._index.ntotal == 0:
            logger.warning("Search called on empty index.")
            return []

        q = query_vector.reshape(1, -1).astype(np.float32)
        actual_k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(q, actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx == -1:
                # FAISS pads with -1 when fewer results exist than requested k.
                continue
            meta = dict(self._metadata[int(idx)])
            # Clamp to [0, 1]: L2-normalised vectors can yield small negative cosines.
            meta["similarity_score"] = float(max(0.0, min(1.0, score)))
            results.append(meta)

        return results

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal

    def _persist(self) -> None:
        faiss.write_index(self._index, str(self._index_path))

        # Write to a temp file then rename to reduce the risk of a corrupt state
        # if the process dies mid-write.
        tmp_path = self._metadata_path.with_suffix(".tmp")
        self._metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self._metadata_path)


_vector_store: VectorStore | None = None


def get_vector_store(dimension: int | None = None) -> VectorStore:
    global _vector_store
    if _vector_store is None:
        if dimension is None:
            raise RuntimeError(
                "VectorStore has not been initialised yet. " "Pass dimension= on the first call."
            )
        settings = get_settings()
        _vector_store = VectorStore(
            index_path=settings.faiss_index_path,
            metadata_path=settings.faiss_metadata_path,
            dimension=dimension,
        )
    return _vector_store
