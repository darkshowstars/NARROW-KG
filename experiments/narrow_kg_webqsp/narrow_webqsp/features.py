from __future__ import annotations

import hashlib
import math
import re
from collections import deque
from typing import Sequence

import numpy as np


TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_relation(text: str) -> str:
    return text.replace("_", " ").replace(".", " ").replace("/", " ")


def hash_text(text: str, dim: int) -> np.ndarray:
    """Deterministic signed feature hashing over words and character trigrams."""
    clean = " ".join(TOKEN_RE.findall(text.lower()))
    tokens = clean.split()
    features = tokens + [f"#{clean[i:i + 3]}" for i in range(max(0, len(clean) - 2))]
    vector = np.zeros(dim, dtype=np.float32)
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        vector[value % dim] += 1.0 if ((value >> 8) & 1) else -1.0
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector


def relation_matrix(relations: Sequence[str], dim: int) -> np.ndarray:
    return np.stack([hash_text(normalize_relation(relation), dim) for relation in relations])


def localize_edges(edges: Sequence[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray, dict[int, int], list[int]]:
    nodes = sorted({node for h, _, t in edges for node in (h, t)})
    global_to_local = {node: index for index, node in enumerate(nodes)}
    edge_index = np.asarray(
        [[global_to_local[h] for h, _, _ in edges], [global_to_local[t] for _, _, t in edges]],
        dtype=np.int64,
    )
    edge_type = np.asarray([r for _, r, _ in edges], dtype=np.int64)
    return edge_index, edge_type, global_to_local, nodes


def undirected_distances(edge_index: np.ndarray, topic_local: Sequence[int], max_hops: int) -> np.ndarray:
    num_nodes = int(edge_index.max()) + 1 if edge_index.size else len(topic_local)
    unreachable = max_hops + 1
    distance = np.full(num_nodes, unreachable, dtype=np.int64)
    adjacency: list[list[int]] = [[] for _ in range(num_nodes)]
    for head, tail in zip(edge_index[0], edge_index[1]):
        adjacency[int(head)].append(int(tail))
        adjacency[int(tail)].append(int(head))
    queue: deque[int] = deque()
    for node in topic_local:
        distance[node] = 0
        queue.append(node)
    while queue:
        node = queue.popleft()
        if distance[node] >= max_hops:
            continue
        for neighbor in adjacency[node]:
            if distance[neighbor] > distance[node] + 1:
                distance[neighbor] = distance[node] + 1
                queue.append(neighbor)
    return distance


def structural_features(
    edge_index: np.ndarray,
    topic_local: Sequence[int],
    max_hops: int,
) -> tuple[np.ndarray, np.ndarray]:
    num_nodes = int(edge_index.max()) + 1
    indegree = np.bincount(edge_index[1], minlength=num_nodes).astype(np.float32)
    outdegree = np.bincount(edge_index[0], minlength=num_nodes).astype(np.float32)
    distance = undirected_distances(edge_index, topic_local, max_hops)
    topic_mask = np.zeros(num_nodes, dtype=np.float32)
    topic_mask[list(topic_local)] = 1.0
    node_features = np.stack(
        [
            topic_mask,
            np.log1p(indegree) / max(1.0, math.log1p(float(indegree.max()))),
            np.log1p(outdegree) / max(1.0, math.log1p(float(outdegree.max()))),
            np.minimum(distance, max_hops + 1) / float(max_hops + 1),
        ],
        axis=1,
    ).astype(np.float32)
    head_distance = distance[edge_index[0]]
    tail_distance = distance[edge_index[1]]
    edge_struct = np.stack(
        [
            head_distance / float(max_hops + 1),
            tail_distance / float(max_hops + 1),
            (tail_distance > head_distance).astype(np.float32),
            (head_distance > tail_distance).astype(np.float32),
            topic_mask[edge_index[0]],
            topic_mask[edge_index[1]],
        ],
        axis=1,
    ).astype(np.float32)
    return node_features, edge_struct


def cosine_rows(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return matrix @ vector
