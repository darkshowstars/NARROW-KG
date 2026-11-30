from __future__ import annotations

import json
import itertools
import math
import re
import unicodedata
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .data import load_relations, resolve_entity_names
from .openrouter_client import OpenRouterAnswerer
from .paths import (
    beam_candidates,
    controller_action,
    retrieval_metrics,
    select_baseline_paths,
    select_narrow_paths,
)
from .training import PreparedGraph, load_model, model_probabilities


def _mean_metrics(rows: Sequence[dict], prefix: str = "") -> dict[str, float]:
    keys = [
        "answer_hit",
        "answer_recall",
        "reachable_answer_fraction",
        "proof_edge_recall",
        "proof_complete",
        "selected_edges",
        "selected_paths",
    ]
    return {prefix + key: float(np.mean([float(row[key]) for row in rows])) for key in keys}


def paired_bootstrap(rows_a: Sequence[dict], rows_b: Sequence[dict], metric: str, seed: int, rounds: int = 2000) -> dict:
    if len(rows_a) != len(rows_b):
        raise ValueError("paired bootstrap requires equal row counts")
    differences = np.asarray([float(b[metric]) - float(a[metric]) for a, b in zip(rows_a, rows_b)])
    rng = np.random.default_rng(seed)
    sampled = np.empty(rounds, dtype=np.float64)
    for index in range(rounds):
        sampled[index] = differences[rng.integers(0, len(differences), len(differences))].mean()
    return {
        "metric": metric,
        "n": len(differences),
        "narrow_minus_ggr": float(differences.mean()),
        "ci95_low": float(np.quantile(sampled, 0.025)),
        "ci95_high": float(np.quantile(sampled, 0.975)),
    }


def evaluate_retrieval(
    graphs: Sequence[PreparedGraph],
    relation_matrix: np.ndarray,
    config: dict,
    output_dir: Path,
    device: torch.device,
) -> dict:
    retrieval_cfg = config["retrieval"]
    data_cfg = config["data"]
    controller_cfg = config["controller"]
    tuning_path = output_dir / "selector_tuning.json"
    tuned_selector = (
        json.loads(tuning_path.read_text(encoding="utf-8"))["selected"]
        if tuning_path.exists()
        else {
            "coverage_weight": retrieval_cfg["coverage_weight"],
            "redundancy_weight": retrieval_cfg["redundancy_weight"],
            "cost_weight": retrieval_cfg["cost_weight"],
        }
    )
    all_rows: dict[str, list[dict]] = {"ggr_controlled": [], "narrow_kg": []}

    for method in all_rows:
        model = load_model(method, relation_matrix, config, output_dir / f"{method}.pt", device)
        output_path = output_dir / f"{method}_retrieval.jsonl"
        with output_path.open("w", encoding="utf-8") as handle:
            for graph in graphs:
                probabilities, gate = model_probabilities(model, graph, device)
                candidates = beam_candidates(
                    graph.sample.edges,
                    graph.sample.topics,
                    probabilities,
                    max_hops=int(data_cfg["max_hops"]),
                    beam_size=int(retrieval_cfg["beam_size"]),
                    per_node_candidates=int(retrieval_cfg["per_node_candidates"]),
                )
                if method == "ggr_controlled":
                    selected_edges, selected_paths = select_baseline_paths(candidates, int(retrieval_cfg["edge_budget"]))
                    action = "not-applicable"
                else:
                    selected_edges, selected_paths = select_narrow_paths(
                        candidates,
                        int(retrieval_cfg["edge_budget"]),
                        coverage_weight=float(tuned_selector["coverage_weight"]),
                        redundancy_weight=float(tuned_selector["redundancy_weight"]),
                        cost_weight=float(tuned_selector["cost_weight"]),
                    )
                    path_confidences = [
                        math.exp(path.score / max(1.0, math.sqrt(len(path.edge_indices)))) for path in candidates[:2]
                    ]
                    confidence = path_confidences[0] if path_confidences else 0.0
                    margin = confidence - path_confidences[1] if len(path_confidences) > 1 else confidence
                    action = controller_action(
                        confidence,
                        margin,
                        0.0,
                        int(data_cfg["max_hops"]),
                        stop_threshold=float(controller_cfg["stop_threshold"]),
                        repair_threshold=float(controller_cfg["repair_threshold"]),
                        max_hops=int(controller_cfg["max_hops"]),
                    )
                metrics = retrieval_metrics(
                    selected_edges,
                    selected_paths,
                    graph.sample.edges,
                    graph.targets,
                    graph.sample.answer_ids,
                )
                row = {
                    "id": graph.sample.sample_id,
                    "question": graph.sample.question,
                    "gold_answers": list(graph.sample.answer_texts),
                    "method": method,
                    "gate": gate,
                    # Phase-1 diagnostic only; it does not alter selected evidence.
                    "controller_proxy_action": action,
                    "selected_edge_indices": sorted(selected_edges),
                    "selected_triples": [list(graph.sample.edges[index]) for index in sorted(selected_edges)],
                    **metrics,
                }
                all_rows[method].append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = {
        "scope": "controlled pilot; hashed text features; not the paper's original GGR checkpoint",
        "samples": len(graphs),
        "narrow_selector": tuned_selector,
        "ggr_controlled": _mean_metrics(all_rows["ggr_controlled"]),
        "narrow_kg": _mean_metrics(all_rows["narrow_kg"]),
        "paired_bootstrap": [
            paired_bootstrap(
                all_rows["ggr_controlled"], all_rows["narrow_kg"], metric, int(config["seed"])
            )
            for metric in ("answer_hit", "proof_edge_recall", "proof_complete", "selected_edges")
        ],
    }
    (output_dir / "retrieval_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def tune_narrow_selector(
    graphs: Sequence[PreparedGraph],
    relation_matrix: np.ndarray,
    config: dict,
    output_dir: Path,
    device: torch.device,
) -> dict:
    retrieval_cfg = config["retrieval"]
    data_cfg = config["data"]
    grid = config["selector_tuning"]
    model = load_model("narrow_kg", relation_matrix, config, output_dir / "narrow_kg.pt", device)
    cached = []
    for graph in graphs:
        probabilities, _ = model_probabilities(model, graph, device)
        candidates = beam_candidates(
            graph.sample.edges,
            graph.sample.topics,
            probabilities,
            max_hops=int(data_cfg["max_hops"]),
            beam_size=int(retrieval_cfg["beam_size"]),
            per_node_candidates=int(retrieval_cfg["per_node_candidates"]),
        )
        cached.append((graph, candidates))

    results = []
    for coverage, redundancy, cost in itertools.product(
        grid["coverage_weight"], grid["redundancy_weight"], grid["cost_weight"]
    ):
        rows = []
        for graph, candidates in cached:
            selected_edges, selected_paths = select_narrow_paths(
                candidates,
                int(retrieval_cfg["edge_budget"]),
                coverage_weight=float(coverage),
                redundancy_weight=float(redundancy),
                cost_weight=float(cost),
            )
            rows.append(
                retrieval_metrics(
                    selected_edges,
                    selected_paths,
                    graph.sample.edges,
                    graph.targets,
                    graph.sample.answer_ids,
                )
            )
        means = _mean_metrics(rows)
        objective = (
            0.5 * means["answer_hit"]
            + 0.3 * means["proof_complete"]
            + 0.2 * means["proof_edge_recall"]
            - 0.0001 * means["selected_edges"]
        )
        results.append(
            {
                "coverage_weight": float(coverage),
                "redundancy_weight": float(redundancy),
                "cost_weight": float(cost),
                "objective": float(objective),
                **means,
            }
        )
    results.sort(
        key=lambda row: (row["objective"], row["answer_hit"], row["proof_complete"], -row["selected_edges"]),
        reverse=True,
    )
    output = {
        "selection_scope": "development split only",
        "objective": "0.5*answer_hit + 0.3*proof_complete + 0.2*proof_edge_recall - 0.0001*edges",
        "selected": {
            key: results[0][key] for key in ("coverage_weight", "redundancy_weight", "cost_weight")
        },
        "best_dev_metrics": results[0],
        "grid": results,
    }
    (output_dir / "selector_tuning.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("selector tuning:", json.dumps(output["selected"]))
    return output


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def normalize_answer(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return " ".join(re.findall(r"[a-z0-9]+", normalized))


def answer_set_metrics(predicted: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    predicted_set = {normalize_answer(value) for value in predicted if normalize_answer(value)}
    gold_set = {normalize_answer(value) for value in gold if normalize_answer(value)}
    overlap = predicted_set & gold_set
    precision = len(overlap) / max(1, len(predicted_set))
    recall = len(overlap) / max(1, len(gold_set))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    alias_hit = float(
        any(pred in gold_value or gold_value in pred for pred in predicted_set for gold_value in gold_set)
    )
    return {
        "answer_precision": precision,
        "answer_recall": recall,
        "answer_f1": f1,
        "exact_set": float(predicted_set == gold_set and bool(gold_set)),
        "alias_hit": alias_hit,
    }


def _answer_summary(rows: Sequence[dict]) -> dict:
    keys = ("answer_precision", "answer_recall", "answer_f1", "exact_set", "alias_hit")
    summary = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    summary["api_errors"] = sum(bool(row["error"]) for row in rows)
    summary["samples"] = len(rows)
    summary["usage"] = {
        key: sum(int(row["usage"].get(key) or 0) for row in rows)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    return summary


def summarize_saved_answers(config: dict, output_dir: Path) -> dict:
    rows = {
        method: _read_jsonl(output_dir / f"{method}_answers.jsonl")
        for method in ("ggr_controlled", "narrow_kg")
    }
    ggr_ids = [row["id"] for row in rows["ggr_controlled"]]
    narrow_ids = [row["id"] for row in rows["narrow_kg"]]
    if not ggr_ids or ggr_ids != narrow_ids:
        raise ValueError("answer outputs must contain the same non-empty ordered question IDs")
    result = {
        "scope": "same OpenRouter model and deterministic answer parser for both retrieval arms",
        "model": config["openrouter"]["model"],
        "ggr_controlled": _answer_summary(rows["ggr_controlled"]),
        "narrow_kg": _answer_summary(rows["narrow_kg"]),
        "paired_bootstrap": [
            paired_bootstrap(
                rows["ggr_controlled"], rows["narrow_kg"], metric, int(config["seed"])
            )
            for metric in ("answer_f1", "exact_set", "alias_hit")
        ],
    }
    (output_dir / "answer_metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def evaluate_answers(
    config: dict,
    project_dir: Path,
    output_dir: Path,
    answerer: OpenRouterAnswerer,
) -> dict:
    limit = int(config["data"]["answer_test_samples"])
    data_dir = (project_dir / config["data"]["data_dir"]).resolve()
    entity_names_file = (project_dir / config["data"]["entity_names"]).resolve()
    method_rows = {}
    for method in ("ggr_controlled", "narrow_kg"):
        rows = _read_jsonl(output_dir / f"{method}_retrieval.jsonl")
        method_rows[method] = rows[:limit] if limit > 0 else rows
    needed_ids = {
        int(node)
        for rows in method_rows.values()
        for row in rows
        for triple in row["selected_triples"]
        for node in (triple[0], triple[2])
    }
    entity_names = resolve_entity_names(data_dir / "entities.txt", entity_names_file, needed_ids)
    relation_names = load_relations(data_dir / "relations.txt")
    previous_summary_path = output_dir / "answer_metrics.json"
    previous_model = None
    if previous_summary_path.exists():
        previous_model = json.loads(previous_summary_path.read_text(encoding="utf-8")).get("model")
    for method, rows in method_rows.items():
        predictions = []
        output_path = output_dir / f"{method}_answers.jsonl"
        reusable: dict[tuple[str, tuple[str, ...]], dict] = {}
        if output_path.exists() and previous_model == config["openrouter"]["model"]:
            for old in _read_jsonl(output_path):
                if not old.get("error"):
                    reusable[(str(old["id"]), tuple(old.get("evidence", [])))] = old
        with output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                evidence = [
                    f"{entity_names.get(int(head), str(head))} -- {relation_names[int(relation)]} --> {entity_names.get(int(tail), str(tail))}"
                    for head, relation, tail in row["selected_triples"]
                ]
                cache_key = (str(row["id"]), tuple(evidence))
                if cache_key in reusable:
                    record = dict(reusable[cache_key])
                    record["generator_model"] = config["openrouter"]["model"]
                    predictions.append(record)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    print(f"answer {method} {len(predictions)}/{len(rows)} reused=True")
                    continue
                try:
                    result = answerer.answer(row["question"], evidence)
                    error = None
                    predicted = result.answers
                    raw_content = result.raw_content
                    usage = result.usage
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    predicted = []
                    raw_content = ""
                    usage = {}
                metrics = answer_set_metrics(predicted, row["gold_answers"])
                record = {
                    "id": row["id"],
                    "method": method,
                    "question": row["question"],
                    "evidence": evidence,
                    "gold_answers": row["gold_answers"],
                    "predicted_answers": predicted,
                    "raw_content": raw_content,
                    "generator_model": config["openrouter"]["model"],
                    "usage": usage,
                    "error": error,
                    **metrics,
                }
                predictions.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"answer {method} {len(predictions)}/{len(rows)} f1={metrics['answer_f1']:.3f} error={bool(error)}")
    return summarize_saved_answers(config, output_dir)
