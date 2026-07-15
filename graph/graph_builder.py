from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import HeteroData

from config import Settings
from graph.database import FIELDS_BY_LABEL, Neo4jRepository
from graph.embeddings import SemanticEmbeddingService
from graph.positional_encoding import add_random_walk_encoding, add_temporal_encoding
from graph.similarity import ToolSimilarityBuilder
from graph.splitting import create_split_data, workflow_splits


NEXT_STEP = ("step", "next_step", "step")
FORWARD_TOOL_USE = ("step", "step_uses_tool", "tool")
REVERSE_TOOL_USE = ("tool", "used_by_step", "step")
SIMILAR_TO = ("tool", "similar_to", "tool")


class GraphBuilder:
    def __init__(self, settings: Settings, repository: Neo4jRepository, device: torch.device):
        self.settings = settings
        self.repository = repository
        self.device = device

    def prepare(self, force_embeddings: bool = False, force_similarity: bool = False) -> Path:
        embedding_service = SemanticEmbeddingService(self.settings.embeddings, self.device)
        matrices = embedding_service.ensure_all(self.repository, force=force_embeddings)
        data = HeteroData()
        node_mappings: dict[str, dict[Any, int]] = {}
        node_ids: dict[str, list[Any]] = {}

        for label in sorted(FIELDS_BY_LABEL):
            frame = self.repository.fetch_nodes(label)
            ids = frame["id"].tolist()
            node_ids[label] = ids
            node_mappings[label] = {node_id: index for index, node_id in enumerate(ids)}
            data[label.lower()].x = torch.as_tensor(matrices[label], dtype=torch.float32).cpu()

        self._add_edges(data, node_mappings)
        self._add_step_tool_labels(data, node_mappings)

        tool_embeddings = data["tool"].x
        data[SIMILAR_TO].edge_index = ToolSimilarityBuilder(
            self.settings.similarity, self.settings.embeddings
        ).ensure(self.repository, node_ids["Tool"], tool_embeddings, force=force_similarity)

        workflow_step_pairs = self.repository.workflow_step_pairs()
        add_temporal_encoding(data, workflow_step_pairs, node_mappings, self.settings.model.temporal_dim)
        add_random_walk_encoding(data, self.settings.model.random_walk_dim)

        workflow_membership, masks = workflow_splits(
            self.repository.workflow_ids(), workflow_step_pairs, node_mappings["Step"], self.settings.split
        )
        split_data = {name: create_split_data(data, mask) for name, mask in masks.items()}
        payload = {
            "data": data,
            "splits": split_data,
            "masks": masks,
            "workflow_membership": workflow_membership,
            "node_mappings": node_mappings,
            "node_ids": node_ids,
            "metadata": {
                "data_fingerprint": self.settings.data_fingerprint,
                "config_fingerprint": self.settings.fingerprint,
                "seed": self.settings.seed,
                "node_counts": {node_type: data[node_type].num_nodes for node_type in data.node_types},
                "edge_counts": {"|".join(edge_type): data[edge_type].num_edges for edge_type in data.edge_types},
            },
        }
        path = self.settings.artifact_path(self.settings.artifacts.graph_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        manifest = path.with_suffix(".json")
        manifest.write_text(json.dumps(payload["metadata"], indent=2), encoding="utf-8")
        return path

    def _add_edges(self, data: HeteroData, mappings: dict[str, dict[Any, int]]) -> None:
        for _, row in self.repository.edge_types().iterrows():
            src_label, relation, dst_label = row["src"], row["rel"], row["dst"]
            normalized = (src_label.lower(), relation.lower(), dst_label.lower())
            if normalized == FORWARD_TOOL_USE or relation == "SIMILAR_TO":
                continue
            frame = self.repository.fetch_edges(src_label, relation, dst_label)
            pairs = [
                (mappings[src_label][src], mappings[dst_label][dst])
                for src, dst in zip(frame["src"], frame["dst"])
                if src in mappings[src_label] and dst in mappings[dst_label]
            ]
            data[normalized].edge_index = _pairs_to_tensor(pairs)

    def _add_step_tool_labels(self, data: HeteroData, mappings: dict[str, dict[Any, int]]) -> None:
        frame = self.repository.fetch_step_tool_pairs()
        duplicates = frame.groupby("step_id").size()
        duplicates = duplicates[duplicates > 1]
        if not duplicates.empty:
            raise ValueError(f"Steps with multiple STEP_USES_TOOL relationships: {len(duplicates)}")
        tool_index = torch.full((len(mappings["Step"]),), -1, dtype=torch.long)
        reverse_pairs = []
        for _, row in frame.iterrows():
            step = mappings["Step"].get(row["step_id"])
            tool = mappings["Tool"].get(row["tool_id"])
            if step is not None and tool is not None:
                tool_index[step] = tool
                reverse_pairs.append((tool, step))
        data["step"].tool_index = tool_index
        data[REVERSE_TOOL_USE].edge_index = _pairs_to_tensor(reverse_pairs)


def load_prepared_graph(path: str | Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _pairs_to_tensor(pairs: list[tuple[int, int]]) -> torch.Tensor:
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long).T.contiguous()
