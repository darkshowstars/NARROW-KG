from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .data import GraphSample, load_relations, resolve_entity_names
from .features import hash_text, localize_edges, relation_matrix, structural_features
from .models import GGRControlledRetriever, NarrowRetriever
from .openrouter_client import parse_answers
from .paths import (
    beam_candidates,
    build_gold_targets,
    controller_action,
    select_narrow_paths,
)


def validate_config(config: dict) -> None:
    serialized = json.dumps(config).lower()
    if "sk-or-" in serialized or "api_key\":" in serialized:
        raise AssertionError("configuration must not contain an API credential")
    if config["data"]["dataset"].lower() != "webqsp":
        raise AssertionError("this pilot only supports WebQSP")
    if config["openrouter"]["api_key_env"] != "OPENROUTER_API_KEY":
        raise AssertionError("OpenRouter key must be read from OPENROUTER_API_KEY")
    if int(config["retrieval"]["edge_budget"]) <= 0:
        raise AssertionError("edge budget must be positive")
    for key in ("positive_floor", "coverage_aux_weight"):
        if key not in config["training"]:
            raise AssertionError(f"missing training setting: {key}")
    if not 0.0 < float(config["training"]["positive_floor"]) <= 1.0:
        raise AssertionError("positive_floor must be in (0, 1]")
    if float(config["training"]["coverage_aux_weight"]) < 0.0:
        raise AssertionError("coverage_aux_weight must be non-negative")
    if not config.get("selector_tuning"):
        raise AssertionError("selector_tuning grid is required")


def validate_dataset_contract(project_dir: Path, config: dict) -> None:
    data_dir = (project_dir / config["data"]["data_dir"]).resolve()
    required = [data_dir / name for name in ("train.json", "dev.json", "test.json", "entities.txt", "relations.txt")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise AssertionError("missing WebQSP files: " + ", ".join(missing))
    row = json.loads((data_dir / "train.json").open(encoding="utf-8").readline())
    if not {"id", "question", "entities", "answers", "subgraph"} <= set(row):
        raise AssertionError("unexpected WebQSP row schema")
    if not row["subgraph"].get("tuples"):
        raise AssertionError("first WebQSP graph is empty")
    relation_count = sum(1 for _ in (data_dir / "relations.txt").open(encoding="utf-8"))
    if max(int(edge[1]) for edge in row["subgraph"]["tuples"]) >= relation_count:
        raise AssertionError("edge relation id exceeds relations.txt")


def validate_path_logic() -> None:
    edges = (
        (0, 0, 1),
        (1, 1, 3),
        (1, 2, 2),
        (2, 3, 3),
        (4, 4, 0),  # must be traversable in reverse while retaining direction=-1
    )
    similarities = np.asarray([0.8, 0.9, 0.4, 0.5, 0.1], dtype=np.float32)
    targets = build_gold_targets(
        edges,
        topics=(0,),
        answers=(3,),
        relation_similarity=similarities,
        max_hops=3,
        max_paths_per_answer=16,
        eta_path=0.7,
        positive_floor=0.25,
        length_penalty=0.45,
        semantic_weight=1.0,
        direction_weight=0.25,
    )
    assert len(targets.paths) == 2
    assert targets.binary[0] == 1.0
    assert targets.counterfactual[0] == 1.0, "shared bridge edge must be indispensable"
    assert targets.necessity[0] > targets.necessity[2]
    assert np.all(targets.necessity[targets.binary > 0.0] >= 0.25)
    assert np.isclose(targets.necessity.max(), 1.0)
    probabilities = np.asarray([0.95, 0.92, 0.70, 0.69, 0.2], dtype=np.float32)
    candidates = beam_candidates(edges, (0,), probabilities, max_hops=3, beam_size=8, per_node_candidates=5)
    selected_edges, selected_paths = select_narrow_paths(
        candidates, 3, coverage_weight=0.15, redundancy_weight=0.2, cost_weight=0.02
    )
    assert selected_paths and 0 in selected_edges
    assert controller_action(0.9, 0.1, 0.0, 2, stop_threshold=0.82, repair_threshold=0.62, max_hops=3) == "stop"
    assert controller_action(0.4, 0.0, 0.8, 1, stop_threshold=0.82, repair_threshold=0.62, max_hops=3) == "repair"


def validate_model_logic(config: dict) -> None:
    text_dim = int(config["model"]["text_dim"])
    relations = ["people.person.sibling_s", "people.person.parents", "type.object.name", "location.country.capital"]
    relation_features = relation_matrix(relations, text_dim)
    edge_global = ((0, 0, 1), (1, 1, 2), (0, 3, 3))
    edge_index, edge_type, mapping, _ = localize_edges(edge_global)
    node_features, edge_struct = structural_features(edge_index, [mapping[0]], max_hops=3)
    tensors = {
        "node_features": torch.from_numpy(node_features),
        "edge_index": torch.from_numpy(edge_index),
        "edge_type": torch.from_numpy(edge_type),
        "question_features": torch.from_numpy(hash_text("who is the sibling", text_dim).reshape(1, -1)),
        "edge_struct": torch.from_numpy(edge_struct),
        "graph_stats": torch.tensor([[0.2, 0.2, 0.2, 0.25]], dtype=torch.float32),
    }
    models = (
        GGRControlledRetriever(torch.from_numpy(relation_features), 16, 2, 0.0),
        NarrowRetriever(torch.from_numpy(relation_features), 16, 2, 0.0),
    )
    for model in models:
        output = model(**tensors)
        assert output.edge_logits.shape == (3,)
        if isinstance(model, NarrowRetriever):
            assert 0.75 < float(output.gate) < 0.85
        loss = output.edge_logits.sum()
        loss.backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def validate_answer_parser() -> None:
    assert parse_answers('{"answers":["Jaxon Bieber"]}') == ["Jaxon Bieber"]
    assert parse_answers('```json\n{"answers": []}\n```') == []


def _jsonl_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def validate_output_contract(project_dir: Path, config: dict) -> str:
    output_dir = (project_dir / config["output_dir"]).resolve()
    retrieval_paths = [output_dir / f"{method}_retrieval.jsonl" for method in ("ggr_controlled", "narrow_kg")]
    if not any(path.exists() for path in retrieval_paths):
        return "not_present"
    if not all(path.exists() for path in retrieval_paths):
        raise AssertionError("only one retrieval arm is present")
    retrieval_rows = [_jsonl_rows(path) for path in retrieval_paths]
    retrieval_ids = [[str(row["id"]) for row in rows] for rows in retrieval_rows]
    if not retrieval_ids[0] or retrieval_ids[0] != retrieval_ids[1]:
        raise AssertionError("retrieval arms must contain the same non-empty ordered IDs")
    answer_paths = [output_dir / f"{method}_answers.jsonl" for method in ("ggr_controlled", "narrow_kg")]
    if any(path.exists() for path in answer_paths):
        if not all(path.exists() for path in answer_paths):
            raise AssertionError("only one answer arm is present")
        answer_rows = [_jsonl_rows(path) for path in answer_paths]
        answer_ids = [[str(row["id"]) for row in rows] for rows in answer_rows]
        if not answer_ids[0] or answer_ids[0] != answer_ids[1]:
            raise AssertionError("answer arms must contain the same non-empty ordered IDs")
        if answer_ids[0] != retrieval_ids[0][: len(answer_ids[0])]:
            raise AssertionError("answer rows must be an ordered prefix of retrieval rows")
        data_dir = (project_dir / config["data"]["data_dir"]).resolve()
        needed_ids = {
            int(node)
            for rows in retrieval_rows
            for row in rows[: len(answer_ids[0])]
            for triple in row["selected_triples"]
            for node in (triple[0], triple[2])
        }
        entity_names = resolve_entity_names(
            data_dir / "entities.txt",
            (project_dir / config["data"]["entity_names"]).resolve(),
            needed_ids,
        )
        relation_names = load_relations(data_dir / "relations.txt")
        stale_evidence = 0
        for method_index in range(2):
            for retrieval_row, answer_row in zip(retrieval_rows[method_index], answer_rows[method_index]):
                expected = [
                    f"{entity_names.get(int(head), str(head))} -- {relation_names[int(relation)]} --> "
                    f"{entity_names.get(int(tail), str(tail))}"
                    for head, relation, tail in retrieval_row["selected_triples"]
                ]
                if answer_row.get("evidence") != expected:
                    stale_evidence += 1
        if stale_evidence:
            return f"stale_answer_evidence:{stale_evidence}"
    return "ok"


def validate_all(project_dir: Path, config: dict) -> dict:
    validate_config(config)
    validate_dataset_contract(project_dir, config)
    validate_path_logic()
    validate_model_logic(config)
    validate_answer_parser()
    output_contract = validate_output_contract(project_dir, config)
    return {
        "config": "ok",
        "dataset_contract": "ok",
        "path_targets_and_direction": "ok",
        "model_shapes_and_gradients": "ok",
        "answer_parser": "ok",
        "output_pairing": output_contract,
    }
