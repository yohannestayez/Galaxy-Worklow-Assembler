from __future__ import annotations

import json
import logging
from pathlib import Path

from config import Settings, set_reproducibility
from graph.database import Neo4jRepository
from graph.graph_builder import GraphBuilder, load_prepared_graph
from modelling.evaluation import evaluate_full_catalog
from modelling.model import build_model
from modelling.training import load_checkpoint, train_model


LOGGER = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = settings.resolve_device()
        set_reproducibility(settings.seed)

    def inspect(self) -> dict:
        repository = Neo4jRepository(self.settings.neo4j)
        try:
            result = repository.inspect()
            print(json.dumps(result, indent=2, default=str))
            return result
        finally:
            repository.close()

    def prepare(self, force_embeddings: bool = False, force_similarity: bool = False) -> Path:
        repository = Neo4jRepository(self.settings.neo4j)
        try:
            path = GraphBuilder(self.settings, repository, self.device).prepare(
                force_embeddings=force_embeddings, force_similarity=force_similarity
            )
            LOGGER.info("Prepared graph written to %s", path)
            return path
        finally:
            repository.close()

    def train(self) -> Path:
        prepared = self._load_prepared()
        model = build_model(prepared["splits"]["train"], self.settings.model).to(self.device)
        checkpoint, _ = train_model(
            model, prepared["splits"]["train"], prepared["splits"]["validation"],
            self.settings, self.device
        )
        LOGGER.info("Best checkpoint written to %s", checkpoint)
        return checkpoint

    def evaluate(self, split: str = "test", checkpoint: str | Path | None = None) -> dict:
        if split not in {"validation", "test"}:
            raise ValueError("Evaluation split must be validation or test")
        prepared = self._load_prepared()
        split_data = prepared["splits"][split]
        model = build_model(prepared["splits"]["train"], self.settings.model).to(self.device)
        checkpoint_path = Path(checkpoint) if checkpoint else self.settings.artifact_path(
            self.settings.artifacts.checkpoint_file
        )
        load_checkpoint(model, checkpoint_path, self.device)
        metrics = evaluate_full_catalog(
            model, split_data, self.device, self.settings.evaluation.ks,
            self.settings.evaluation.score_batch_size, self.settings.evaluation.compute_global_ap
        )
        relative = (self.settings.artifacts.validation_metrics_file if split == "validation"
                    else self.settings.artifacts.test_metrics_file)
        output = self.settings.artifact_path(relative)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2))
        return metrics

    def run(self, force_embeddings: bool = False, force_similarity: bool = False) -> dict:
        self.prepare(force_embeddings, force_similarity)
        self.train()
        return self.evaluate("test")

    def _load_prepared(self) -> dict:
        path = self.settings.artifact_path(self.settings.artifacts.graph_file)
        if not path.exists():
            raise FileNotFoundError(f"Prepared graph not found at {path}; run prepare first")
        payload = load_prepared_graph(path)
        if payload["metadata"]["data_fingerprint"] != self.settings.data_fingerprint:
            raise ValueError("Prepared graph data configuration differs from the active configuration; run prepare again")
        return payload
