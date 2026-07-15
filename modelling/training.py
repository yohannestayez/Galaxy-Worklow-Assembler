from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.loader import LinkNeighborLoader

from config import Settings
from graph.graph_builder import SIMILAR_TO
from modelling.evaluation import evaluate_full_catalog
from modelling.sampling import prepare_next_tool_adjacency, prepare_supervision


LOGGER = logging.getLogger(__name__)
SUPERVISION_EDGE_TYPE = ("step", "next_tool", "tool")


def train_one_epoch(model, optimizer, data, adjacency, settings: Settings,
                    device: torch.device, epoch: int) -> float:
    edge_label_index, edge_label = prepare_supervision(
        data, adjacency, model, settings.training.negative_ratio, device, settings.seed + epoch
    )
    loader = LinkNeighborLoader(
        data,
        num_neighbors=settings.training.num_neighbors,
        edge_label_index=(SUPERVISION_EDGE_TYPE, edge_label_index),
        edge_label=edge_label,
        batch_size=settings.training.batch_size,
        shuffle=True,
        num_workers=0,
    )
    model.train()
    total_loss = 0.0
    total_pairs = 0
    cosine_loss_function = torch.nn.CosineEmbeddingLoss(margin=0.0)

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        latent = model(batch.x_dict, batch.edge_index_dict)
        labels = batch[SUPERVISION_EDGE_TYPE].edge_label
        label_edges = batch[SUPERVISION_EDGE_TYPE].edge_label_index
        step_vectors = F.normalize(latent["step"][label_edges[0]], dim=-1)
        tool_vectors = F.normalize(latent["tool"][label_edges[1]], dim=-1)
        scores = (step_vectors * tool_vectors).sum(dim=-1)
        positive_weight = torch.tensor(float(settings.training.negative_ratio), device=device)
        bce_loss = F.binary_cross_entropy_with_logits(scores, labels, pos_weight=positive_weight)
        cosine_loss = _tool_similarity_loss(
            latent.get("tool"), batch.edge_index_dict.get(SIMILAR_TO),
            settings.training.negative_ratio, cosine_loss_function, device
        )
        loss = settings.training.bce_weight * bce_loss + settings.training.cosine_weight * cosine_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.training.gradient_clip)
        optimizer.step()
        pair_count = scores.numel()
        total_loss += loss.detach().item() * pair_count
        total_pairs += pair_count
    return total_loss / max(total_pairs, 1)


def _tool_similarity_loss(tool_vectors, edge_index, ratio: int, loss_function, device) -> torch.Tensor:
    if tool_vectors is None or edge_index is None or edge_index.numel() == 0:
        return torch.zeros((), device=device)
    vectors = F.normalize(tool_vectors, dim=-1)
    positive_src, positive_dst = edge_index
    known = {(int(src), int(dst)) for src, dst in edge_index.T.tolist()}
    target_count = positive_src.numel() * ratio
    negative_pairs: list[tuple[int, int]] = []
    attempts = 0
    maximum_attempts = max(target_count * 20, 100)
    while len(negative_pairs) < target_count and attempts < maximum_attempts:
        src = int(torch.randint(vectors.shape[0], (1,), device=device))
        dst = int(torch.randint(vectors.shape[0], (1,), device=device))
        attempts += 1
        if src != dst and (src, dst) not in known and (dst, src) not in known:
            negative_pairs.append((src, dst))
    targets = torch.ones(positive_src.numel(), device=device)
    left = vectors[positive_src]
    right = vectors[positive_dst]
    if negative_pairs:
        negative = torch.tensor(negative_pairs, dtype=torch.long, device=device)
        left = torch.cat([left, vectors[negative[:, 0]]])
        right = torch.cat([right, vectors[negative[:, 1]]])
        targets = torch.cat([targets, -torch.ones(len(negative_pairs), device=device)])
    return loss_function(left, right, targets)


def train_model(model, train_data, validation_data, settings: Settings,
                device: torch.device) -> tuple[Path, list[dict[str, float]]]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.training.learning_rate, weight_decay=settings.training.weight_decay
    )
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=settings.training.plateau_patience, min_lr=1e-6
    )
    train_adjacency = prepare_next_tool_adjacency(train_data)
    checkpoint_path = settings.artifact_path(settings.artifacts.checkpoint_file)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    best_metric = float("-inf")
    stale_evaluations = 0

    for epoch in range(1, settings.training.epochs + 1):
        if epoch <= settings.training.warmup_epochs:
            factor = 0.1 + 0.9 * epoch / settings.training.warmup_epochs
            optimizer.param_groups[0]["lr"] = settings.training.learning_rate * factor
        loss = train_one_epoch(model, optimizer, train_data, train_adjacency, settings, device, epoch)
        record = {"epoch": float(epoch), "loss": loss, "learning_rate": optimizer.param_groups[0]["lr"]}
        should_evaluate = epoch == 1 or epoch % settings.training.evaluation_interval == 0
        if should_evaluate:
            metrics = evaluate_full_catalog(
                model, validation_data, device, settings.evaluation.ks,
                settings.evaluation.score_batch_size, settings.evaluation.compute_global_ap
            )
            record.update({key: float(value) for key, value in metrics.items()})
            monitored = float(metrics[settings.training.monitor_metric])
            if epoch > settings.training.warmup_epochs:
                plateau.step(monitored)
            if monitored > best_metric:
                best_metric = monitored
                stale_evaluations = 0
                torch.save({
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "monitor_metric": settings.training.monitor_metric,
                    "monitor_value": monitored,
                    "config": settings.as_dict(),
                    "config_fingerprint": settings.fingerprint,
                }, checkpoint_path)
            else:
                stale_evaluations += 1
            LOGGER.info("epoch=%d loss=%.5f %s=%.5f", epoch, loss, settings.training.monitor_metric, monitored)
        history.append(record)
        if stale_evaluations >= settings.training.early_stopping_patience:
            LOGGER.info("Early stopping after epoch %d", epoch)
            break

    history_path = settings.artifact_path(settings.artifacts.history_file)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return checkpoint_path, history


def load_checkpoint(model, path: str | Path, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint
