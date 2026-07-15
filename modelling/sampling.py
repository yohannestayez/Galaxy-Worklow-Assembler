from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F

from graph.graph_builder import NEXT_STEP, SIMILAR_TO


def prepare_next_tool_adjacency(data) -> dict[int, set[int]]:
    if NEXT_STEP not in data.edge_types:
        raise ValueError(f"Missing required supervision relation {NEXT_STEP}")
    adjacency: defaultdict[int, set[int]] = defaultdict(set)
    source, destination = data[NEXT_STEP].edge_index
    for src, dst in zip(source.tolist(), destination.tolist()):
        tool = int(data["step"].tool_index[dst])
        if tool >= 0:
            adjacency[src].add(tool)
    if not adjacency:
        raise ValueError("No next-tool supervision pairs were produced")
    return dict(adjacency)


def similarity_neighbors(edge_index: torch.Tensor | None) -> dict[int, set[int]]:
    result: defaultdict[int, set[int]] = defaultdict(set)
    if edge_index is not None:
        for src, dst in edge_index.T.tolist():
            result[src].add(dst)
            result[dst].add(src)
    return result


def sample_negatives(positive_tools: set[int], step_embeddings: torch.Tensor,
                     tool_embeddings: torch.Tensor, source: int, ratio: int,
                     similar_neighbors: dict[int, set[int]], generator: torch.Generator) -> list[int]:
    count = len(positive_tools) * ratio
    excluded = set(positive_tools)
    for tool in positive_tools:
        excluded.update(similar_neighbors.get(tool, set()))
    valid_mask = torch.ones(tool_embeddings.shape[0], dtype=torch.bool, device=tool_embeddings.device)
    if excluded:
        valid_mask[torch.tensor(sorted(excluded), device=tool_embeddings.device)] = False
    candidates = torch.where(valid_mask)[0]
    if candidates.numel() == 0 or count == 0:
        return []

    scores = step_embeddings[source] @ tool_embeddings[candidates].T
    hard_count = min(count // 2, candidates.numel())
    hard = candidates[torch.topk(scores, hard_count).indices] if hard_count else candidates[:0]
    remaining_mask = valid_mask.clone()
    remaining_mask[hard] = False
    remaining = torch.where(remaining_mask)[0]
    easy_count = min(count - hard_count, remaining.numel())
    if easy_count:
        permutation = torch.randperm(remaining.numel(), generator=generator)[:easy_count]
        easy = remaining.cpu()[permutation].to(tool_embeddings.device)
    else:
        easy = remaining[:0]
    return torch.cat([hard, easy]).tolist()


@torch.no_grad()
def prepare_supervision(data, adjacency: dict[int, set[int]], model, ratio: int,
                        device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    device_data = data.clone().to(device)
    embeddings = model(device_data.x_dict, device_data.edge_index_dict)
    steps = F.normalize(embeddings["step"], dim=-1)
    tools = F.normalize(embeddings["tool"], dim=-1)
    similarity = data[SIMILAR_TO].edge_index if SIMILAR_TO in data.edge_types else None
    neighbors = similarity_neighbors(similarity)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    sources: list[int] = []
    destinations: list[int] = []
    labels: list[float] = []
    for source, positives in sorted(adjacency.items()):
        for tool in sorted(positives):
            sources.append(source); destinations.append(tool); labels.append(1.0)
        negatives = sample_negatives(positives, steps, tools, source, ratio, neighbors, generator)
        for tool in negatives:
            sources.append(source); destinations.append(tool); labels.append(0.0)
    return (
        torch.tensor([sources, destinations], dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )
