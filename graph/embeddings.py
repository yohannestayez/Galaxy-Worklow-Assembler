from __future__ import annotations

from typing import Any

import numpy as np
import torch

from config import EmbeddingConfig
from graph.database import FIELDS_BY_LABEL, Neo4jRepository


class SemanticEmbeddingService:
    def __init__(self, config: EmbeddingConfig, device: torch.device):
        self.config = config
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.config.model_name, device=str(self.device))
            native_dim = self._model.get_sentence_embedding_dimension()
            if native_dim != self.config.dimension:
                raise ValueError(
                    f"Embedding model produces {native_dim} dimensions, configured for "
                    f"{self.config.dimension}; an untrained projection is intentionally unsupported"
                )
        return self._model

    def ensure_all(self, repository: Neo4jRepository, force: bool = False) -> dict[str, np.ndarray]:
        matrices: dict[str, np.ndarray] = {}
        for label in sorted(FIELDS_BY_LABEL):
            nodes = repository.fetch_nodes(label)
            valid = (
                not force
                and len(nodes) > 0
                and nodes["embedding"].notna().all()
                and (nodes["embedding_model"] == self.config.model_name).all()
                and (nodes["embedding_version"] == self.config.version).all()
                and (nodes["embedding_dimension"] == self.config.dimension).all()
            )
            if valid:
                matrix = np.asarray(nodes["embedding"].tolist(), dtype=np.float32)
            else:
                texts = [self.config.query_prefix + (str(text) if text else label) for text in nodes["text"]]
                matrix = self.encode(texts)
                records = [
                    {"node_id": node_id, "embedding": matrix[index].tolist()}
                    for index, node_id in enumerate(nodes["id"].tolist())
                ]
                repository.write_embeddings(
                    label, records, self.config.model_name, self.config.version, self.config.dimension
                )
            if matrix.ndim != 2 or matrix.shape != (len(nodes), self.config.dimension):
                raise ValueError(f"Invalid {label} embedding matrix shape: {matrix.shape}")
            matrices[label] = matrix
        return matrices

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.config.dimension), dtype=np.float32)
        encoded: Any = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=True,
        )
        return np.asarray(encoded, dtype=np.float32)
