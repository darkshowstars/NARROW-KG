from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TraversalArc:
    edge_index: int
    next_node: int
    direction: int
    relation: int


@dataclass(frozen=True)
class PathRecord:
    edge_indices: tuple[int, ...]
    nodes: tuple[int, ...]
    directions: tuple[int, ...]
    relations: tuple[int, ...]
    score: float


@dataclass
class GoldTargets:
    binary: np.ndarray
    necessity: np.ndarray
    path_mass: np.ndarray
    counterfactual: np.ndarray
    paths: tuple[PathRecord, ...]
    reachable_answers: tuple[int, ...]


def build_adjacency(edges: Sequence[tuple[int, int, int]]) -> dict[int, list[TraversalArc]]:
    adjacency: dict[int, list[TraversalArc]] = defaultdict(list)
    for index, (head, relation, tail) in enumerate(edges):
        adjacency[head].append(TraversalArc(index, tail, 1, relation))
        adjacency[tail].append(TraversalArc(index, head, -1, relation))
    return adjacency


def _distance_to_answer(
    adjacency: Mapping[int, Sequence[TraversalArc]],
    answer: int,
    max_hops: int,
) -> dict[int, int]:
    distance = {answer: 0}
    queue: deque[int] = deque([answer])
    while queue:
        node = queue.popleft()
        if distance[node] >= max_hops:
            continue
        for arc in adjacency.get(node, ()):  # traversal is allowed both ways, direction stays explicit
            if arc.next_node not in distance:
                distance[arc.next_node] = distance[node] + 1
                queue.append(arc.next_node)
    return distance


def enumerate_gold_paths(
    edges: Sequence[tuple[int, int, int]],
    topics: Sequence[int],
    answers: Sequence[int],
    relation_similarity: np.ndarray,
    max_hops: int,
    max_paths_per_answer: int,
) -> dict[int, list[PathRecord]]:
    adjacency = build_adjacency(edges)
    output: dict[int, list[PathRecord]] = {}
    for answer in answers:
        distance = _distance_to_answer(adjacency, answer, max_hops)
        found: list[PathRecord] = []

        def visit(
            node: int,
            path_edges: tuple[int, ...],
            path_nodes: tuple[int, ...],
            directions: tuple[int, ...],
            relations: tuple[int, ...],
        ) -> None:
            if len(found) >= max_paths_per_answer:
                return
            if node == answer and path_edges:
                semantic = float(np.mean([relation_similarity[relation] for relation in relations]))
                direction = float(np.mean([1.0 if value == 1 else 0.0 for value in directions]))
                found.append(PathRecord(path_edges, path_nodes, directions, relations, semantic + 0.1 * direction))
                return
            depth = len(path_edges)
            if depth >= max_hops:
                return
            arcs = sorted(
                adjacency.get(node, ()),
                key=lambda arc: (float(relation_similarity[arc.relation]), arc.direction, -arc.edge_index),
                reverse=True,
            )
            for arc in arcs:
                if arc.next_node in path_nodes:
                    continue
                remaining = distance.get(arc.next_node)
                if remaining is None or depth + 1 + remaining > max_hops:
                    continue
                visit(
                    arc.next_node,
                    path_edges + (arc.edge_index,),
                    path_nodes + (arc.next_node,),
                    directions + (arc.direction,),
                    relations + (arc.relation,),
                )

        for topic in topics:
            if topic in distance and distance[topic] <= max_hops:
                visit(topic, (), (topic,), (), ())
            if len(found) >= max_paths_per_answer:
                break
        if found:
            output[answer] = found
    return output


def build_gold_targets(
    edges: Sequence[tuple[int, int, int]],
    topics: Sequence[int],
    answers: Sequence[int],
    relation_similarity: np.ndarray,
    max_hops: int,
    max_paths_per_answer: int,
    *,
    eta_path: float,
    positive_floor: float,
    length_penalty: float,
    semantic_weight: float,
    direction_weight: float,
) -> GoldTargets:
    paths_by_answer = enumerate_gold_paths(
        edges,
        topics,
        answers,
        relation_similarity,
        max_hops,
        max_paths_per_answer,
    )
    num_edges = len(edges)
    binary = np.zeros(num_edges, dtype=np.float32)
    path_mass = np.zeros(num_edges, dtype=np.float32)
    counterfactual = np.zeros(num_edges, dtype=np.float32)
    all_paths: list[PathRecord] = []
    reachable = tuple(paths_by_answer)
    denominator = max(1, len(reachable))

    for answer_paths in paths_by_answer.values():
        logits = []
        for path in answer_paths:
            semantic = float(np.mean([relation_similarity[relation] for relation in path.relations]))
            forward_fraction = float(np.mean([1.0 if value == 1 else 0.0 for value in path.directions]))
            logits.append(
                -length_penalty * len(path.edge_indices)
                + semantic_weight * semantic
                + direction_weight * forward_fraction
            )
        peak = max(logits)
        weights = np.asarray([math.exp(value - peak) for value in logits], dtype=np.float64)
        weights /= weights.sum()
        edge_sets = [set(path.edge_indices) for path in answer_paths]
        indispensable = set.intersection(*edge_sets) if edge_sets else set()
        for path, weight in zip(answer_paths, weights):
            binary[list(path.edge_indices)] = 1.0
            path_mass[list(path.edge_indices)] += float(weight) / denominator
            all_paths.append(PathRecord(path.edge_indices, path.nodes, path.directions, path.relations, float(weight)))
        for edge_index in indispensable:
            counterfactual[edge_index] += 1.0 / denominator

    peak_mass = float(path_mass.max())
    normalized_mass = path_mass / peak_mass if peak_mass > 0.0 else path_mass
    necessity = eta_path * np.minimum(normalized_mass, 1.0) + (1.0 - eta_path) * np.minimum(counterfactual, 1.0)
    necessity = np.maximum(necessity, positive_floor * binary)
    return GoldTargets(binary, necessity.astype(np.float32), path_mass, counterfactual, tuple(all_paths), reachable)


def _path_jaccard(left: PathRecord, right: PathRecord) -> float:
    a, b = set(left.edge_indices), set(right.edge_indices)
    return len(a & b) / len(a | b) if a or b else 0.0


def beam_candidates(
    edges: Sequence[tuple[int, int, int]],
    topics: Sequence[int],
    edge_probabilities: np.ndarray,
    *,
    max_hops: int,
    beam_size: int,
    per_node_candidates: int,
) -> list[PathRecord]:
    adjacency = build_adjacency(edges)
    beam = [PathRecord((), (topic,), (), (), 0.0) for topic in topics]
    candidates: list[PathRecord] = []
    for _ in range(max_hops):
        expanded: list[PathRecord] = []
        for state in beam:
            node = state.nodes[-1]
            arcs = sorted(
                adjacency.get(node, ()),
                key=lambda arc: (float(edge_probabilities[arc.edge_index]), arc.direction),
                reverse=True,
            )[:per_node_candidates]
            for arc in arcs:
                if arc.next_node in state.nodes:
                    continue
                log_probability = math.log(max(1e-6, float(edge_probabilities[arc.edge_index])))
                raw_sum = state.score * math.sqrt(max(1, len(state.edge_indices))) + log_probability
                length = len(state.edge_indices) + 1
                score = raw_sum / math.sqrt(length)
                expanded.append(
                    PathRecord(
                        state.edge_indices + (arc.edge_index,),
                        state.nodes + (arc.next_node,),
                        state.directions + (arc.direction,),
                        state.relations + (arc.relation,),
                        score,
                    )
                )
        expanded.sort(key=lambda path: (path.score, -len(path.edge_indices)), reverse=True)
        beam = expanded[:beam_size]
        candidates.extend(beam)
        if not beam:
            break
    unique: dict[tuple[int, ...], PathRecord] = {}
    for path in candidates:
        unique.setdefault(path.edge_indices, path)
    return sorted(unique.values(), key=lambda path: path.score, reverse=True)


def select_baseline_paths(candidates: Sequence[PathRecord], edge_budget: int) -> tuple[set[int], list[PathRecord]]:
    selected_edges: set[int] = set()
    selected_paths: list[PathRecord] = []
    for path in candidates:
        union = selected_edges | set(path.edge_indices)
        if len(union) <= edge_budget:
            selected_edges = union
            selected_paths.append(path)
        if len(selected_edges) >= edge_budget:
            break
    return selected_edges, selected_paths


def select_narrow_paths(
    candidates: Sequence[PathRecord],
    edge_budget: int,
    *,
    coverage_weight: float,
    redundancy_weight: float,
    cost_weight: float,
) -> tuple[set[int], list[PathRecord]]:
    remaining = list(candidates)
    selected_edges: set[int] = set()
    selected_relations: set[int] = set()
    selected_paths: list[PathRecord] = []
    while remaining:
        feasible = [path for path in remaining if len(selected_edges | set(path.edge_indices)) <= edge_budget]
        if not feasible:
            break

        def gain(path: PathRecord) -> float:
            probability_score = math.exp(path.score / max(1.0, math.sqrt(len(path.edge_indices))))
            new_relations = len(set(path.relations) - selected_relations)
            new_edges = len(set(path.edge_indices) - selected_edges)
            redundancy = max((_path_jaccard(path, old) for old in selected_paths), default=0.0)
            return probability_score + coverage_weight * new_relations - redundancy_weight * redundancy - cost_weight * new_edges

        chosen = max(feasible, key=lambda path: (gain(path), path.score))
        if gain(chosen) <= 0:
            break
        selected_paths.append(chosen)
        selected_edges.update(chosen.edge_indices)
        selected_relations.update(chosen.relations)
        remaining.remove(chosen)
        if len(selected_edges) >= edge_budget:
            break
    return selected_edges, selected_paths


def controller_action(
    confidence: float,
    margin: float,
    missing_gap_probability: float,
    hop: int,
    *,
    stop_threshold: float,
    repair_threshold: float,
    max_hops: int,
) -> str:
    if confidence >= stop_threshold and margin >= 0.05:
        return "stop"
    if missing_gap_probability >= repair_threshold:
        return "repair"
    if hop < max_hops:
        return "expand"
    return "abstain"


def retrieval_metrics(
    selected_edges: set[int],
    selected_paths: Sequence[PathRecord],
    edges: Sequence[tuple[int, int, int]],
    targets: GoldTargets,
    answer_ids: Sequence[int],
) -> dict[str, float]:
    selected_nodes = {node for edge_index in selected_edges for node in (edges[edge_index][0], edges[edge_index][2])}
    reachable_answers = set(targets.reachable_answers)
    answer_set = set(answer_ids)
    answer_hit = float(bool(selected_nodes & answer_set))
    answer_recall = len(selected_nodes & answer_set) / max(1, len(answer_set))
    gold_edges = set(np.flatnonzero(targets.binary > 0.0).tolist())
    proof_edge_recall = len(selected_edges & gold_edges) / max(1, len(gold_edges))
    proof_complete = float(any(set(path.edge_indices) <= selected_edges for path in targets.paths))
    return {
        "answer_hit": answer_hit,
        "answer_recall": answer_recall,
        "reachable_answer_fraction": len(reachable_answers) / max(1, len(answer_set)),
        "proof_edge_recall": proof_edge_recall,
        "proof_complete": proof_complete,
        "selected_edges": float(len(selected_edges)),
        "selected_paths": float(len(selected_paths)),
    }
