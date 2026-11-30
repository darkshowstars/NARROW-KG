from __future__ import annotations

import hashlib
import heapq
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class GraphSample:
    sample_id: str
    question: str
    topics: tuple[int, ...]
    answer_ids: tuple[int, ...]
    answer_texts: tuple[str, ...]
    edges: tuple[tuple[int, int, int], ...]


def _rank(seed: int, sample_id: str) -> int:
    raw = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(raw[:8], "big")


def deterministic_jsonl_sample(path: Path, limit: int, seed: int) -> list[dict]:
    """Select the lowest stable-hash rows without loading a whole JSONL split."""
    if limit <= 0:
        return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    heap: list[tuple[int, str, dict]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rank = _rank(seed, str(row["id"]))
            entry = (-rank, str(row["id"]), row)
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif rank < -heap[0][0]:
                heapq.heapreplace(heap, entry)
    return [entry[2] for entry in sorted(heap, key=lambda item: -item[0])]


def _answer_kb_ids(rows: Iterable[dict]) -> set[str]:
    needed: set[str] = set()
    for row in rows:
        for answer in row.get("answers", []):
            kb_id = answer.get("kb_id")
            if isinstance(kb_id, str):
                needed.add(kb_id)
    return needed


def resolve_entity_ids(entity_file: Path, needed_kb_ids: set[str]) -> dict[str, int]:
    found: dict[str, int] = {}
    with entity_file.open(encoding="utf-8") as handle:
        for entity_id, line in enumerate(handle):
            kb_id = line.strip()
            if kb_id in needed_kb_ids:
                found[kb_id] = entity_id
                if len(found) == len(needed_kb_ids):
                    break
    return found


def load_split(data_dir: Path, split: str, limit: int, seed: int) -> list[GraphSample]:
    rows = deterministic_jsonl_sample(data_dir / f"{split}.json", limit, seed)
    answer_lookup = resolve_entity_ids(data_dir / "entities.txt", _answer_kb_ids(rows))
    samples: list[GraphSample] = []
    for row in rows:
        answer_ids = []
        answer_texts = []
        for answer in row.get("answers", []):
            kb_id = answer.get("kb_id")
            if isinstance(kb_id, int):
                answer_ids.append(kb_id)
            elif kb_id in answer_lookup:
                answer_ids.append(answer_lookup[kb_id])
            text = str(answer.get("text", "")).strip()
            if text:
                answer_texts.append(text)
        edges = tuple((int(h), int(r), int(t)) for h, r, t in row["subgraph"]["tuples"])
        samples.append(
            GraphSample(
                sample_id=str(row["id"]),
                question=str(row["question"]),
                topics=tuple(int(entity) for entity in row["entities"]),
                answer_ids=tuple(dict.fromkeys(answer_ids)),
                answer_texts=tuple(dict.fromkeys(answer_texts)),
                edges=edges,
            )
        )
    return samples


def load_relations(path: Path) -> list[str]:
    return [line.strip() for line in path.open(encoding="utf-8")]


def resolve_entity_names(
    entity_file: Path,
    entity_names_file: Path,
    entity_ids: set[int],
) -> dict[int, str]:
    id_to_kb: dict[int, str] = {}
    max_needed = max(entity_ids, default=-1)
    with entity_file.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index in entity_ids:
                id_to_kb[index] = line.strip()
            if index >= max_needed:
                break
    names_by_kb = json.loads(entity_names_file.read_text(encoding="utf-8"))
    return {entity_id: names_by_kb.get(kb_id, kb_id) for entity_id, kb_id in id_to_kb.items()}

