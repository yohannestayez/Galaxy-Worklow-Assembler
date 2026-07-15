from __future__ import annotations

import random
from typing import Any

import torch
from torch_geometric.data import HeteroData

from config import SplitConfig


def workflow_splits(workflow_ids: list[Any], workflow_step_pairs, step_mapping: dict[Any, int],
                    config: SplitConfig) -> tuple[dict[str, list[Any]], dict[str, torch.Tensor]]:
    shuffled = list(workflow_ids)
    random.Random(config.seed).shuffle(shuffled)
    train_end = int(len(shuffled) * config.train_fraction)
    validation_end = train_end + int(len(shuffled) * config.validation_fraction)
    workflows = {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:validation_end],
        "test": shuffled[validation_end:],
    }
    workflow_to_split = {
        workflow_id: split for split, ids in workflows.items() for workflow_id in ids
    }
    split_nodes: dict[str, set[int]] = {name: set() for name in workflows}
    for _, row in workflow_step_pairs.iterrows():
        split = workflow_to_split.get(row["workflow_id"])
        index = step_mapping.get(row["step_id"])
        if split is not None and index is not None:
            split_nodes[split].add(index)
    total = len(step_mapping)
    masks = {
        split: torch.tensor([index in indices for index in range(total)], dtype=torch.bool)
        for split, indices in split_nodes.items()
    }
    assert_split_isolation(masks)
    return workflows, masks


def assert_split_isolation(masks: dict[str, torch.Tensor]) -> None:
    names = list(masks)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlap = masks[left] & masks[right]
            if overlap.any():
                raise ValueError(f"Step leakage between {left} and {right}: {int(overlap.sum())} nodes")


def create_split_data(data: HeteroData, step_mask: torch.Tensor) -> HeteroData:
    split = HeteroData()
    for node_type in data.node_types:
        split[node_type].x = data[node_type].x
        if node_type == "step":
            split[node_type].tool_index = data[node_type].tool_index
    for edge_type in data.edge_types:
        src_type, _, dst_type = edge_type
        edge_index = data[edge_type].edge_index
        source_allowed = step_mask if src_type == "step" else torch.ones(data[src_type].num_nodes, dtype=torch.bool)
        destination_allowed = step_mask if dst_type == "step" else torch.ones(data[dst_type].num_nodes, dtype=torch.bool)
        keep = source_allowed[edge_index[0]] & destination_allowed[edge_index[1]]
        split[edge_type].edge_index = edge_index[:, keep]
    return split
