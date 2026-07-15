from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import torch
from torch_geometric.data import Data, HeteroData
from torch_geometric.transforms import AddRandomWalkPE


NEXT_STEP = ("step", "next_step", "step")


def add_temporal_encoding(data: HeteroData, workflow_step_pairs, node_mappings: dict[str, dict[Any, int]],
                          dimension: int) -> None:
    if dimension % 2:
        raise ValueError("Temporal encoding dimension must be even")
    workflow_steps: defaultdict[Any, set[int]] = defaultdict(set)
    for _, row in workflow_step_pairs.iterrows():
        step_id = row["step_id"]
        if step_id in node_mappings["Step"]:
            workflow_steps[row["workflow_id"]].add(node_mappings["Step"][step_id])

    adjacency: defaultdict[int, list[int]] = defaultdict(list)
    parents: defaultdict[int, set[int]] = defaultdict(set)
    if NEXT_STEP in data.edge_types:
        for src, dst in data[NEXT_STEP].edge_index.T.tolist():
            adjacency[src].append(dst)
            parents[dst].add(src)

    positions = torch.zeros(data["step"].num_nodes, dtype=torch.long)
    for steps in workflow_steps.values():
        roots = sorted(step for step in steps if not (parents[step] & steps))
        queue = deque((root, 0) for root in (roots or sorted(steps)[:1]))
        visited: set[int] = set()
        while queue:
            node, position = queue.popleft()
            if node in visited or node not in steps:
                continue
            visited.add(node)
            positions[node] = position
            queue.extend((child, position + 1) for child in adjacency[node] if child in steps)

    encoding = torch.zeros((data["step"].num_nodes, dimension), dtype=data["step"].x.dtype)
    position_values = positions.to(dtype=encoding.dtype).unsqueeze(1)
    frequencies = torch.pow(10000.0, -torch.arange(0, dimension, 2, dtype=encoding.dtype) / dimension)
    encoding[:, 0::2] = torch.sin(position_values * frequencies)
    encoding[:, 1::2] = torch.cos(position_values * frequencies)
    data["step"].x = torch.cat([data["step"].x, encoding], dim=1)


def add_random_walk_encoding(data: HeteroData, dimension: int) -> None:
    if NEXT_STEP not in data.edge_types:
        raise ValueError(f"Required edge type {NEXT_STEP} is absent")
    homogeneous = Data(num_nodes=data["step"].num_nodes, edge_index=data[NEXT_STEP].edge_index)
    encoded = AddRandomWalkPE(walk_length=dimension, attr_name="pe")(homogeneous)
    data["step"].x = torch.cat([data["step"].x, encoded.pe.to(data["step"].x.dtype)], dim=1)
