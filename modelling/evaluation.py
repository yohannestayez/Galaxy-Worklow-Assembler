from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from modelling.sampling import prepare_next_tool_adjacency


@torch.no_grad()
def evaluate_full_catalog(model, data, device: torch.device, ks: Iterable[int],
                          score_batch_size: int = 2048, compute_global_ap: bool = True) -> dict[str, float | int]:
    model.eval()
    data = data.clone().to(device)
    latent = model(data.x_dict, data.edge_index_dict)
    step_embeddings = F.normalize(latent["step"], dim=-1)
    tool_embeddings = F.normalize(latent["tool"], dim=-1)
    adjacency = prepare_next_tool_adjacency(data)
    ks = sorted(set(int(k) for k in ks))
    metric_values: dict[str, list[float]] = {
        **{f"NDCG@{k}": [] for k in ks},
        **{f"Hit@{k}": [] for k in ks},
        **{f"Precision@{k}": [] for k in ks},
        **{f"Recall@{k}": [] for k in ks},
        "AP": [],
        "MRR": [],
    }
    global_labels: list[np.ndarray] = []
    global_scores: list[np.ndarray] = []

    for source, positives in sorted(adjacency.items()):
        score_parts = []
        for start in range(0, tool_embeddings.shape[0], score_batch_size):
            score_parts.append(step_embeddings[source] @ tool_embeddings[start:start + score_batch_size].T)
        scores = torch.cat(score_parts).float().cpu().numpy()
        labels = np.zeros(len(scores), dtype=np.int8)
        labels[list(positives)] = 1
        order = np.argsort(-scores, kind="stable")
        ranked = labels[order]
        relevant_ranks = np.flatnonzero(ranked) + 1
        metric_values["MRR"].append(1.0 / relevant_ranks[0] if len(relevant_ranks) else 0.0)
        metric_values["AP"].append(float(average_precision_score(labels, scores)))
        for k in ks:
            cutoff = min(k, len(ranked))
            hits = int(ranked[:cutoff].sum())
            metric_values[f"Hit@{k}"].append(float(hits > 0))
            metric_values[f"Precision@{k}"].append(hits / k)
            metric_values[f"Recall@{k}"].append(hits / len(positives))
            dcg = sum(float(ranked[i]) / math.log2(i + 2) for i in range(cutoff))
            idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(positives))))
            metric_values[f"NDCG@{k}"].append(dcg / idcg if idcg else 0.0)
        if compute_global_ap:
            global_labels.append(labels)
            global_scores.append(scores)

    result: dict[str, float | int] = {
        key if key != "AP" else "MAP": float(np.mean(values)) if values else 0.0
        for key, values in metric_values.items()
    }
    if compute_global_ap and global_labels:
        result["Global_AP"] = float(average_precision_score(
            np.concatenate(global_labels), np.concatenate(global_scores)
        ))
    result["num_steps"] = len(adjacency)
    result["num_tools"] = int(tool_embeddings.shape[0])
    return result
