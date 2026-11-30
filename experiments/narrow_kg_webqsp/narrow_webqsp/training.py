from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .data import GraphSample
from .features import hash_text, localize_edges, structural_features
from .models import GGRControlledRetriever, NarrowRetriever, parameter_count
from .paths import GoldTargets, build_gold_targets


@dataclass
class PreparedGraph:
    sample: GraphSample
    edge_index: np.ndarray
    edge_type: np.ndarray
    node_features: np.ndarray
    edge_struct: np.ndarray
    question_features: np.ndarray
    graph_stats: np.ndarray
    relation_similarity: np.ndarray
    targets: GoldTargets


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_graphs(
    samples: Sequence[GraphSample],
    relation_matrix: np.ndarray,
    *,
    text_dim: int,
    max_hops: int,
    max_paths_per_answer: int,
    target_config: dict,
) -> tuple[list[PreparedGraph], dict[str, int]]:
    prepared: list[PreparedGraph] = []
    stats = {"input": len(samples), "no_edges": 0, "topic_missing": 0, "no_reachable_answer": 0}
    for sample in samples:
        if not sample.edges:
            stats["no_edges"] += 1
            continue
        edge_index, edge_type, global_to_local, _ = localize_edges(sample.edges)
        topic_local = [global_to_local[topic] for topic in sample.topics if topic in global_to_local]
        if not topic_local:
            stats["topic_missing"] += 1
            continue
        question_features = hash_text(sample.question, text_dim)
        relation_similarity = relation_matrix @ question_features
        targets = build_gold_targets(
            sample.edges,
            sample.topics,
            sample.answer_ids,
            relation_similarity,
            max_hops,
            max_paths_per_answer,
            eta_path=float(target_config["eta_path"]),
            positive_floor=float(target_config["positive_floor"]),
            length_penalty=float(target_config["length_penalty"]),
            semantic_weight=float(target_config["semantic_weight"]),
            direction_weight=float(target_config["direction_weight"]),
        )
        if not targets.reachable_answers:
            stats["no_reachable_answer"] += 1
        node_features, edge_struct = structural_features(edge_index, topic_local, max_hops)
        graph_stats = np.asarray(
            [
                min(1.0, math.log1p(node_features.shape[0]) / 10.0),
                min(1.0, math.log1p(edge_index.shape[1]) / 10.0),
                min(1.0, len(sample.question.split()) / 30.0),
                min(1.0, len(topic_local) / 4.0),
            ],
            dtype=np.float32,
        ).reshape(1, -1)
        prepared.append(
            PreparedGraph(
                sample,
                edge_index,
                edge_type,
                node_features,
                edge_struct,
                question_features.reshape(1, -1),
                graph_stats,
                relation_similarity,
                targets,
            )
        )
    stats["prepared"] = len(prepared)
    return prepared, stats


def _to_tensors(graph: PreparedGraph, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "node_features": torch.from_numpy(graph.node_features).to(device),
        "edge_index": torch.from_numpy(graph.edge_index).to(device),
        "edge_type": torch.from_numpy(graph.edge_type).to(device),
        "question_features": torch.from_numpy(graph.question_features).to(device),
        "edge_struct": torch.from_numpy(graph.edge_struct).to(device),
        "graph_stats": torch.from_numpy(graph.graph_stats).to(device),
    }


def _sample_indices(
    targets: np.ndarray,
    edge_semantic: np.ndarray,
    negative_ratio: int,
    max_negative_edges: int,
    rng: np.random.Generator,
) -> np.ndarray:
    positive = np.flatnonzero(targets > 0.0)
    negative = np.flatnonzero(targets <= 0.0)
    if len(positive) == 0:
        return np.asarray([], dtype=np.int64)
    count = min(len(negative), max_negative_edges, max(len(positive) * negative_ratio, 16))
    hard_count = count // 2
    if hard_count:
        hard = negative[np.argsort(edge_semantic[negative])[-hard_count:]]
    else:
        hard = np.asarray([], dtype=np.int64)
    remaining = np.setdiff1d(negative, hard, assume_unique=False)
    random_count = min(count - len(hard), len(remaining))
    random_negative = rng.choice(remaining, size=random_count, replace=False) if random_count else np.asarray([], dtype=np.int64)
    return np.concatenate([positive, hard, random_negative]).astype(np.int64)


def _balanced_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    positive = targets > 0.0
    positive_count = positive.sum().clamp_min(1)
    negative_count = (~positive).sum().clamp_min(1)
    weights = torch.ones_like(targets)
    weights[positive] = negative_count.float() / positive_count.float()
    return nn.functional.binary_cross_entropy_with_logits(logits, targets, weight=weights)


def _rank_loss(logits: torch.Tensor, targets: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    positive_logits = logits[targets > 0.0]
    negative_logits = logits[targets <= 0.0]
    if positive_logits.numel() == 0 or negative_logits.numel() == 0:
        return logits.sum() * 0.0
    k = min(16, positive_logits.numel(), negative_logits.numel())
    positives = torch.topk(positive_logits, k=k, largest=False).values
    negatives = torch.topk(negative_logits, k=k, largest=True).values
    return torch.relu(margin - positives + negatives).mean()


def _split_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Give positive and negative edge groups equal graph-level weight."""
    positive = targets > 0.0
    negative = ~positive
    pieces = []
    if positive.any():
        pieces.append(nn.functional.binary_cross_entropy_with_logits(logits[positive], targets[positive]))
    if negative.any():
        pieces.append(nn.functional.binary_cross_entropy_with_logits(logits[negative], targets[negative]))
    if not pieces:
        return logits.sum() * 0.0
    return torch.stack(pieces).mean()


@torch.no_grad()
def validation_loss(
    model: nn.Module,
    graphs: Sequence[PreparedGraph],
    method: str,
    device: torch.device,
    coverage_aux_weight: float,
) -> float:
    model.eval()
    losses = []
    for graph in graphs:
        target_np = graph.targets.binary if method == "ggr_controlled" else graph.targets.necessity
        if not np.any(target_np > 0.0):
            continue
        tensors = _to_tensors(graph, device)
        output = model(**tensors)
        target = torch.from_numpy(target_np).to(device)
        loss = _split_bce(output.edge_logits, target)
        if method == "narrow_kg":
            binary = torch.from_numpy(graph.targets.binary).to(device)
            loss = loss + coverage_aux_weight * _split_bce(output.global_logits, binary)
        losses.append(float(loss.cpu()))
    return float(np.mean(losses)) if losses else float("inf")


def train_one(
    method: str,
    train_graphs: Sequence[PreparedGraph],
    dev_graphs: Sequence[PreparedGraph],
    relation_matrix: np.ndarray,
    config: dict,
    output_dir: Path,
    device: torch.device,
) -> dict:
    model_cfg = config["model"]
    train_cfg = config["training"]
    relation_tensor = torch.from_numpy(relation_matrix).to(device)
    model: nn.Module
    if method == "ggr_controlled":
        model = GGRControlledRetriever(
            relation_tensor,
            int(model_cfg["hidden_dim"]),
            int(model_cfg["num_layers"]),
            float(model_cfg["dropout"]),
        ).to(device)
    elif method == "narrow_kg":
        model = NarrowRetriever(
            relation_tensor,
            int(model_cfg["hidden_dim"]),
            int(model_cfg["num_layers"]),
            float(model_cfg["dropout"]),
        ).to(device)
    else:
        raise ValueError(f"unknown method: {method}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    accumulation = int(train_cfg["gradient_accumulation"])
    rng = np.random.default_rng(int(config["seed"]) + (0 if method == "ggr_controlled" else 1))
    best_dev = float("inf")
    patience = 0
    history = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = rng.permutation(len(train_graphs))
        losses = []
        used = 0
        gate_values = []
        for position, graph_index in enumerate(order, start=1):
            graph = train_graphs[int(graph_index)]
            target_np = graph.targets.binary if method == "ggr_controlled" else graph.targets.necessity
            edge_semantic = graph.relation_similarity[graph.edge_type]
            indices_np = _sample_indices(
                target_np,
                edge_semantic,
                int(train_cfg["negative_ratio"]),
                int(train_cfg["max_negative_edges"]),
                rng,
            )
            if not len(indices_np):
                continue
            tensors = _to_tensors(graph, device)
            output = model(**tensors)
            indices = torch.from_numpy(indices_np).to(device)
            target = torch.from_numpy(target_np[indices_np]).to(device)
            selected_logits = output.edge_logits[indices]
            loss = _balanced_bce(selected_logits, target)
            if method == "narrow_kg":
                loss = loss + 0.15 * _rank_loss(selected_logits, target)
                binary_target = torch.from_numpy(graph.targets.binary[indices_np]).to(device)
                loss = loss + float(train_cfg["coverage_aux_weight"]) * _balanced_bce(
                    output.global_logits[indices], binary_target
                )
                gate_values.append(float(output.gate.detach().cpu()))
            (loss / accumulation).backward()
            losses.append(float(loss.detach().cpu()))
            used += 1
            if used % accumulation == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        if used % accumulation:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        dev_loss = validation_loss(
            model,
            dev_graphs,
            method,
            device,
            float(train_cfg.get("coverage_aux_weight", 0.0)),
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else float("inf"),
            "dev_loss": dev_loss,
            "used_graphs": used,
            "mean_gate": float(np.mean(gate_values)) if gate_values else None,
        }
        history.append(row)
        print(f"{method} epoch={epoch} train={row['train_loss']:.4f} dev={dev_loss:.4f} used={used}")
        if dev_loss < best_dev - 1e-5:
            best_dev = dev_loss
            patience = 0
            torch.save(model.state_dict(), output_dir / f"{method}.pt")
        else:
            patience += 1
            if patience >= int(train_cfg["patience"]):
                break

    result = {
        "method": method,
        "parameters": parameter_count(model),
        "best_dev_loss": best_dev,
        "history": history,
        "checkpoint": str(output_dir / f"{method}.pt"),
    }
    (output_dir / f"{method}_training.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def load_model(
    method: str,
    relation_matrix: np.ndarray,
    config: dict,
    checkpoint: Path,
    device: torch.device,
) -> nn.Module:
    model_cfg = config["model"]
    relation_tensor = torch.from_numpy(relation_matrix).to(device)
    if method == "ggr_controlled":
        model: nn.Module = GGRControlledRetriever(
            relation_tensor, int(model_cfg["hidden_dim"]), int(model_cfg["num_layers"]), float(model_cfg["dropout"])
        )
    else:
        model = NarrowRetriever(
            relation_tensor, int(model_cfg["hidden_dim"]), int(model_cfg["num_layers"]), float(model_cfg["dropout"])
        )
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def model_probabilities(model: nn.Module, graph: PreparedGraph, device: torch.device) -> tuple[np.ndarray, float]:
    with torch.no_grad():
        output = model(**_to_tensors(graph, device))
        probabilities = torch.sigmoid(output.edge_logits).cpu().numpy()
        gate = float(output.gate.cpu())
    return probabilities, gate
