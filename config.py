from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


@dataclass
class Neo4jConfig:
    database: str = "neo4j"
    graph_name: str = "galaxy-logic-graph"
    write_batch_size: int = 500


@dataclass
class EmbeddingConfig:
    model_name: str = "intfloat/e5-large-v2"
    dimension: int = 1024
    batch_size: int = 32
    version: str = "e5-v2-template-v2"
    query_prefix: str = "passage: "


@dataclass
class SimilarityConfig:
    threshold: float = 0.8
    top_k: int = 5
    batch_size: int = 256
    version: str = "structural-mutual-top5-v2"


@dataclass
class ModelConfig:
    hidden_dim: int = 256
    num_layers: int = 3
    attention_heads: int = 8
    dropout: float = 0.1
    random_walk_dim: int = 16
    temporal_dim: int = 32


@dataclass
class SplitConfig:
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    seed: int = 42


@dataclass
class TrainingConfig:
    epochs: int = 50
    learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    negative_ratio: int = 2
    batch_size: int = 256
    num_neighbors: list[int] = field(default_factory=lambda: [25, 18, 12])
    warmup_epochs: int = 5
    plateau_patience: int = 2
    early_stopping_patience: int = 20
    evaluation_interval: int = 3
    gradient_clip: float = 1.0
    bce_weight: float = 1.0
    cosine_weight: float = 0.5
    monitor_metric: str = "NDCG@10"


@dataclass
class EvaluationConfig:
    ks: list[int] = field(default_factory=lambda: [1, 3, 5, 10])
    score_batch_size: int = 2048
    compute_global_ap: bool = True


@dataclass
class ArtifactConfig:
    root: str = "artifacts"
    graph_file: str = "graphs/prepared_graph.pt"
    checkpoint_file: str = "checkpoints/best_model.pt"
    history_file: str = "metrics/training_history.json"
    validation_metrics_file: str = "metrics/validation.json"
    test_metrics_file: str = "metrics/test.json"


@dataclass
class Settings:
    seed: int = 42
    device: str = "auto"
    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    artifacts: ArtifactConfig = field(default_factory=ArtifactConfig)

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: list[str] | None = None) -> "Settings":
        config_path = Path(path).resolve()
        with config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        for override in overrides or []:
            key, separator, value = override.partition("=")
            if not separator:
                raise ValueError(f"Invalid override {override!r}; expected key=value")
            target = raw
            parts = key.split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = yaml.safe_load(value)
        settings = cls(
            seed=raw.get("seed", 42),
            device=raw.get("device", "auto"),
            neo4j=Neo4jConfig(**raw.get("neo4j", {})),
            embeddings=EmbeddingConfig(**raw.get("embeddings", {})),
            similarity=SimilarityConfig(**raw.get("similarity", {})),
            model=ModelConfig(**raw.get("model", {})),
            split=SplitConfig(**raw.get("split", {})),
            training=TrainingConfig(**raw.get("training", {})),
            evaluation=EvaluationConfig(**raw.get("evaluation", {})),
            artifacts=ArtifactConfig(**raw.get("artifacts", {})),
        )
        root = Path(settings.artifacts.root)
        if not root.is_absolute():
            settings.artifacts.root = str((config_path.parent.parent / root).resolve())
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.model.hidden_dim % self.model.attention_heads:
            raise ValueError("model.hidden_dim must be divisible by attention_heads")
        if not 0 < self.split.train_fraction < 1:
            raise ValueError("split.train_fraction must be between zero and one")
        if self.split.train_fraction + self.split.validation_fraction >= 1:
            raise ValueError("train and validation fractions must leave a test split")
        if any(k <= 0 for k in self.evaluation.ks):
            raise ValueError("evaluation.ks must contain positive integers")
        if len(self.training.num_neighbors) != self.model.num_layers:
            raise ValueError("training.num_neighbors must have one entry per GNN layer")

    def artifact_path(self, relative: str) -> Path:
        return Path(self.artifacts.root) / relative

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    @property
    def data_fingerprint(self) -> str:
        """Hash only settings that change prepared graph artifacts."""
        payload = {
            "seed": self.seed,
            "neo4j": asdict(self.neo4j),
            "embeddings": asdict(self.embeddings),
            "similarity": asdict(self.similarity),
            "split": asdict(self.split),
            "random_walk_dim": self.model.random_walk_dim,
            "temporal_dim": self.model.temporal_dim,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


def set_reproducibility(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def load_environment_file(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))
