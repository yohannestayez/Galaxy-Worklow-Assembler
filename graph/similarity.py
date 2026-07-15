from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import EmbeddingConfig, SimilarityConfig
from graph.database import Neo4jRepository


def similarity_build_id(embedding: EmbeddingConfig, similarity: SimilarityConfig) -> str:
    return (
        f"{similarity.version}|{embedding.model_name}|{embedding.version}|"
        f"threshold={similarity.threshold}|top_k={similarity.top_k}"
    )


class ToolSimilarityBuilder:
    def __init__(self, config: SimilarityConfig, embedding_config: EmbeddingConfig):
        self.config = config
        self.build_id = similarity_build_id(embedding_config, config)

    def ensure(self, repository: Neo4jRepository, tool_ids: list[Any], embeddings: torch.Tensor,
               force: bool = False) -> torch.Tensor:
        mapping = {node_id: index for index, node_id in enumerate(tool_ids)}
        if not force:
            existing = repository.fetch_similarity_edges(self.build_id)
            if not existing.empty:
                pairs = [
                    (mapping[src], mapping[dst])
                    for src, dst in zip(existing["src"], existing["dst"])
                    if src in mapping and dst in mapping
                ]
                return _edge_tensor(pairs)
        else:
            repository.retire_similarity_build(self.build_id)

        input_frame, output_frame = repository.tool_signatures()
        inputs = _signature_map(input_frame)
        outputs = _signature_map(output_frame)
        normalized = F.normalize(embeddings.float(), dim=-1).cpu()
        top_neighbors: dict[int, list[tuple[float, int]]] = {}

        for start in tqdm(range(0, len(tool_ids), self.config.batch_size), desc="Tool similarity"):
            end = min(start + self.config.batch_size, len(tool_ids))
            scores = normalized[start:end] @ normalized.T
            for local_index, row in enumerate(scores):
                index = start + local_index
                node_id = tool_ids[index]
                row[index] = -1
                candidate_indices = torch.where(row > self.config.threshold)[0].tolist()
                candidates = [
                    (float(row[other]), other)
                    for other in candidate_indices
                    if inputs[node_id] == inputs[tool_ids[other]]
                    and outputs[node_id] == outputs[tool_ids[other]]
                ]
                candidates.sort(reverse=True)
                top_neighbors[index] = candidates[:self.config.top_k]

        directed: list[tuple[int, int, float]] = []
        neighbor_sets = {i: {j for _, j in values} for i, values in top_neighbors.items()}
        for left, candidates in top_neighbors.items():
            for score, right in candidates:
                if left < right and left in neighbor_sets.get(right, set()):
                    directed.extend([(left, right, score), (right, left, score)])

        records = [
            {"src_id": tool_ids[src], "dst_id": tool_ids[dst], "score": score}
            for src, dst, score in directed
        ]
        repository.write_similarity_edges(records, self.build_id)
        return _edge_tensor([(src, dst) for src, dst, _ in directed])


def _signature_map(frame) -> defaultdict[Any, frozenset[tuple[str, str]]]:
    result: defaultdict[Any, frozenset[tuple[str, str]]] = defaultdict(frozenset)
    for _, row in frame.iterrows():
        result[row["tool_id"]] = frozenset(tuple(pair) for pair in row["signature"])
    return result


def _edge_tensor(pairs: list[tuple[int, int]]) -> torch.Tensor:
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long).T.contiguous()
