from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace
from typing import Sequence

import numpy as np

from narrow_webqsp.paths import (
    PathRecord,
    beam_candidates,
    select_baseline_paths,
    select_narrow_paths,
)
from narrow_webqsp.training import PreparedGraph


ADVANCED_BASELINES = ("parog_adapter", "mobilekgqa_adapter", "toporag_adapter", "vog_adapter")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _semantic_probabilities(graph: PreparedGraph) -> np.ndarray:
    similarity = graph.relation_similarity[graph.edge_type]
    outward = graph.edge_struct[:, 2] - graph.edge_struct[:, 3]
    topic_incident = graph.edge_struct[:, 4] + graph.edge_struct[:, 5]
    return _sigmoid(3.0 * similarity + 0.35 * outward + 0.20 * topic_incident)


def _parog_probabilities(graph: PreparedGraph) -> np.ndarray:
    """Plan-first relation ordering, adapted to a fixed local graph.

    The relation plan is induced from question--relation similarity.  Edges that
    instantiate a top planned relation and move away from a topic receive a
    structured planning bonus before path search.
    """
    relation_scores = graph.relation_similarity
    relation_order = np.argsort(relation_scores)[::-1]
    planned = {int(relation): rank for rank, relation in enumerate(relation_order[:8])}
    plan_bonus = np.asarray(
        [1.0 / (1.0 + planned[int(relation)]) if int(relation) in planned else 0.0 for relation in graph.edge_type],
        dtype=np.float32,
    )
    similarity = relation_scores[graph.edge_type]
    outward = graph.edge_struct[:, 2] - graph.edge_struct[:, 3]
    return _sigmoid(2.8 * similarity + 1.15 * plan_bonus + 0.30 * outward)


def _mobilekgqa_probabilities(graph: PreparedGraph, relation_features: np.ndarray) -> np.ndarray:
    """Binary-hash similarity used as a compact retrieval score."""
    query = graph.question_features.reshape(-1)
    query_bits = np.where(query >= 0.0, 1, -1)
    relation_bits = np.where(relation_features >= 0.0, 1, -1)
    hamming_similarity = (relation_bits == query_bits[None, :]).mean(axis=1)
    outward = graph.edge_struct[:, 2] - graph.edge_struct[:, 3]
    scores = 6.0 * (hamming_similarity[graph.edge_type] - 0.5) + 0.35 * outward
    return _sigmoid(scores.astype(np.float32))


def _cycle_support(graph: PreparedGraph) -> np.ndarray:
    adjacency: dict[int, set[int]] = defaultdict(set)
    for head, _, tail in graph.sample.edges:
        adjacency[int(head)].add(int(tail))
        adjacency[int(tail)].add(int(head))
    support = np.zeros(len(graph.sample.edges), dtype=np.float32)
    for index, (head, _, tail) in enumerate(graph.sample.edges):
        left = adjacency[int(head)]
        right = adjacency[int(tail)]
        if len(left) > len(right):
            left, right = right, left
        triangles = sum(neighbor in right for neighbor in left)
        support[index] = math.log1p(triangles)
    peak = float(support.max())
    return support / peak if peak > 0.0 else support


def _toporag_probabilities(graph: PreparedGraph) -> np.ndarray:
    similarity = graph.relation_similarity[graph.edge_type]
    cycle = _cycle_support(graph)
    outward = graph.edge_struct[:, 2] - graph.edge_struct[:, 3]
    return _sigmoid(2.7 * similarity + 1.2 * cycle + 0.25 * outward)


def _vog_rerank(paths: Sequence[PathRecord], graph: PreparedGraph) -> list[PathRecord]:
    relation_scores = graph.relation_similarity
    verified: list[PathRecord] = []
    for path in paths:
        semantics = np.asarray([relation_scores[r] for r in path.relations], dtype=np.float32)
        if semantics.size == 0:
            continue
        bottleneck = float(semantics.min())
        mean_semantic = float(semantics.mean())
        direction = float(np.mean([value == 1 for value in path.directions]))
        verification = 0.55 * path.score + 0.25 * mean_semantic + 0.15 * bottleneck + 0.05 * direction
        verified.append(replace(path, score=verification))
    return sorted(verified, key=lambda path: (path.score, -len(path.edge_indices)), reverse=True)


def retrieve_controlled_baseline(
    method: str,
    graph: PreparedGraph,
    relation_features: np.ndarray,
    *,
    max_hops: int,
    beam_size: int,
    per_node_candidates: int,
    edge_budget: int,
) -> tuple[set[int], list[PathRecord]]:
    if method == "parog_adapter":
        probabilities = _parog_probabilities(graph)
    elif method == "mobilekgqa_adapter":
        probabilities = _mobilekgqa_probabilities(graph, relation_features)
    elif method == "toporag_adapter":
        probabilities = _toporag_probabilities(graph)
    elif method == "vog_adapter":
        probabilities = _semantic_probabilities(graph)
    else:
        raise ValueError(f"unknown controlled baseline: {method}")

    candidates = beam_candidates(
        graph.sample.edges,
        graph.sample.topics,
        probabilities,
        max_hops=max_hops,
        beam_size=beam_size,
        per_node_candidates=per_node_candidates,
    )
    if method == "vog_adapter":
        candidates = _vog_rerank(candidates, graph)
    if method in {"parog_adapter", "toporag_adapter"}:
        return select_narrow_paths(
            candidates,
            edge_budget,
            coverage_weight=0.10,
            redundancy_weight=0.15,
            cost_weight=0.01,
        )
    return select_baseline_paths(candidates, edge_budget)
