from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CORE_DIR = PROJECT / "experiments" / "narrow_kg_webqsp"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from controlled_baselines import ADVANCED_BASELINES, retrieve_controlled_baseline
from narrow_webqsp.data import load_relations, load_split
from narrow_webqsp.features import relation_matrix
from narrow_webqsp.paths import PathRecord, beam_candidates, retrieval_metrics, select_baseline_paths, select_narrow_paths
from narrow_webqsp.training import PreparedGraph, _to_tensors, load_model, prepare_graphs, seed_everything, train_one


METRICS = ("answer_hit", "answer_recall", "proof_edge_recall", "proof_complete", "selected_edges", "selected_paths")
RATE_METRICS = ("answer_hit", "answer_recall", "reachable_answer_fraction", "proof_edge_recall", "proof_complete")


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(path_text: str) -> Path:
    return (HERE / path_text).resolve()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(requested)


def preflight(config: dict) -> dict:
    forbidden = {key.lower() for key in config if "api" in key.lower() or "secret" in key.lower()}
    serialized = json.dumps(config).lower()
    if forbidden or "sk-or-" in serialized:
        raise ValueError("retrieval configuration must not contain credentials")
    data_dir = resolve(config["data"]["data_dir"])
    required = [data_dir / name for name in ("train.json", "dev.json", "test.json", "entities.txt", "relations.txt")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing dataset files: {missing}")
    seeds = [int(seed) for seed in config["seeds"]]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be non-empty and unique")
    alphas = [float(value) for value in config["calibration"]["alphas"]]
    if not alphas or any(value < 0.0 or value > 1.0 for value in alphas):
        raise ValueError("calibration alphas must lie in [0,1]")
    anchors = [float(value) for value in config["calibration"]["semantic_anchor"]]
    if not anchors or any(value < 0.0 or value > 1.0 for value in anchors):
        raise ValueError("semantic anchors must lie in [0,1]")
    methods = tuple(config["advanced_baselines"])
    if len(methods) < 4 or any(method not in ADVANCED_BASELINES for method in methods):
        raise ValueError("four recognized advanced baseline adapters are required")
    budget = int(config["retrieval"]["edge_budget"])
    if budget <= 0:
        raise ValueError("edge budget must be positive")
    conditions = set(config["robustness"]["conditions"])
    if conditions != {"score_noise", "edge_dropout", "distractor_boost"}:
        raise ValueError("robustness conditions are incomplete")
    levels = [float(value) for value in config["robustness"]["levels"]]
    if not levels or any(value <= 0.0 or value >= 1.0 for value in levels):
        raise ValueError("robustness levels must lie in (0,1)")
    return {
        "dataset_dir": str(data_dir),
        "dataset_files": len(required),
        "seeds": len(seeds),
        "advanced_baselines": len(methods),
        "alphas": len(alphas),
        "semantic_anchors": len(anchors),
        "robustness_cells": len(conditions) * len(levels),
        "credential_scan": "clean",
    }


def prepare_split(split: str, config: dict, relation_features: np.ndarray) -> tuple[list[PreparedGraph], dict]:
    limit_key = {"train": "train_samples", "dev": "dev_samples", "test": "retrieval_test_samples"}[split]
    samples = load_split(
        resolve(config["data"]["data_dir"]),
        split,
        int(config["data"][limit_key]),
        int(config["seed"]) + {"train": 0, "dev": 1, "test": 2}[split],
    )
    graphs, stats = prepare_graphs(
        samples,
        relation_features,
        text_dim=int(config["model"]["text_dim"]),
        max_hops=int(config["data"]["max_hops"]),
        max_paths_per_answer=int(config["data"]["max_gold_paths_per_answer"]),
        target_config=config["training"],
    )
    print(f"prepare {split}: {json.dumps(stats)}", flush=True)
    return graphs, stats


def stable_subset(graphs: Sequence[PreparedGraph], limit: int) -> list[PreparedGraph]:
    if limit <= 0 or len(graphs) <= limit:
        return list(graphs)
    ranked = sorted(
        graphs,
        key=lambda graph: hashlib.sha256(graph.sample.sample_id.encode("utf-8")).digest(),
    )
    return ranked[:limit]


def row_for(graph: PreparedGraph, selected_edges: set[int], selected_paths: Sequence[PathRecord], method: str) -> dict:
    return {
        "id": graph.sample.sample_id,
        "question": graph.sample.question,
        "gold_answers": list(graph.sample.answer_texts),
        "method": method,
        "selected_edge_indices": sorted(selected_edges),
        "selected_triples": [list(graph.sample.edges[index]) for index in sorted(selected_edges)],
        **retrieval_metrics(selected_edges, selected_paths, graph.sample.edges, graph.targets, graph.sample.answer_ids),
    }


def mean_metrics(rows: Sequence[dict]) -> dict[str, float]:
    return {key: float(np.mean([float(row[key]) for row in rows])) for key in METRICS}


def aggregate(seed_rows: Sequence[Sequence[dict]]) -> dict:
    per_seed = [mean_metrics(rows) for rows in seed_rows]
    return {
        metric: {
            "mean": float(np.mean([row[metric] for row in per_seed])),
            "std": float(np.std([row[metric] for row in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
        }
        for metric in METRICS
    }


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def candidate_paths(graph: PreparedGraph, probabilities: np.ndarray, config: dict) -> list[PathRecord]:
    return beam_candidates(
        graph.sample.edges,
        graph.sample.topics,
        probabilities,
        max_hops=int(config["data"]["max_hops"]),
        beam_size=int(config["retrieval"]["beam_size"]),
        per_node_candidates=int(config["retrieval"]["per_node_candidates"]),
    )


def semantic_anchor_probabilities(graph: PreparedGraph, probabilities: np.ndarray, strength: float) -> np.ndarray:
    """Shrink unsupported edge scores toward a query--relation compatibility prior."""
    if strength <= 0.0:
        return probabilities.astype(np.float32, copy=True)
    similarity = graph.relation_similarity[graph.edge_type]
    outward = graph.edge_struct[:, 2] - graph.edge_struct[:, 3]
    logits = np.clip(3.0 * similarity + 0.35 * outward, -20.0, 20.0)
    prior = 1.0 / (1.0 + np.exp(-logits))
    anchored = probabilities * ((1.0 - strength) + strength * prior)
    return np.clip(anchored, 1e-6, 1.0 - 1e-6).astype(np.float32)


def _select(candidates: Sequence[PathRecord], config: dict, weights: dict[str, float]) -> tuple[set[int], list[PathRecord]]:
    return select_narrow_paths(
        candidates,
        int(config["retrieval"]["edge_budget"]),
        coverage_weight=float(weights["coverage_weight"]),
        redundancy_weight=float(weights["redundancy_weight"]),
        cost_weight=float(weights["cost_weight"]),
    )


@torch.no_grad()
def probability_cache(
    checkpoint: Path,
    graphs: Sequence[PreparedGraph],
    relation_features: np.ndarray,
    config: dict,
    device: torch.device,
    alphas: Sequence[float],
) -> dict[float, list[tuple[PreparedGraph, np.ndarray]]]:
    model = load_model("narrow_kg", relation_features, config, checkpoint, device)
    output = {float(alpha): [] for alpha in alphas}
    for index, graph in enumerate(graphs, start=1):
        prediction = model(**_to_tensors(graph, device))
        if prediction.local_logits is None:
            raise RuntimeError("NARROW checkpoint lacks the local branch")
        for alpha in alphas:
            logits = float(alpha) * prediction.global_logits + (1.0 - float(alpha)) * prediction.local_logits
            output[float(alpha)].append((graph, torch.sigmoid(logits).cpu().numpy()))
        if index % 500 == 0 or index == len(graphs):
            print(f"model probabilities {index}/{len(graphs)}", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return output


def calibrate(
    checkpoint: Path,
    dev_graphs: Sequence[PreparedGraph],
    relation_features: np.ndarray,
    config: dict,
    device: torch.device,
) -> dict:
    alphas = [float(value) for value in config["calibration"]["alphas"]]
    cache = probability_cache(checkpoint, dev_graphs, relation_features, config, device, alphas)
    candidates = {
        alpha: [(graph, candidate_paths(graph, probabilities, config)) for graph, probabilities in rows]
        for alpha, rows in cache.items()
    }
    grid_rows = []
    best_by_alpha = {}
    for alpha in alphas:
        alpha_rows = []
        for coverage, redundancy, cost in itertools.product(
            config["calibration"]["coverage_weight"],
            config["calibration"]["redundancy_weight"],
            config["calibration"]["cost_weight"],
        ):
            weights = {
                "coverage_weight": float(coverage),
                "redundancy_weight": float(redundancy),
                "cost_weight": float(cost),
            }
            rows = []
            for graph, paths in candidates[alpha]:
                selected_edges, selected_paths = _select(paths, config, weights)
                rows.append(row_for(graph, selected_edges, selected_paths, "narrow_kg"))
            means = mean_metrics(rows)
            objective = 0.5 * means["answer_hit"] + 0.3 * means["proof_complete"] + 0.2 * means["proof_edge_recall"]
            record = {"alpha_global": alpha, **weights, "objective": objective, **means}
            alpha_rows.append(record)
            grid_rows.append(record)
        best_by_alpha[str(alpha)] = max(alpha_rows, key=lambda row: (row["objective"], row["answer_hit"], row["proof_complete"]))
    selected = max(grid_rows, key=lambda row: (row["objective"], row["answer_hit"], row["proof_complete"]))
    selected_alpha = float(selected["alpha_global"])
    weights = {key: float(selected[key]) for key in ("coverage_weight", "redundancy_weight", "cost_weight")}
    anchor_grid = []
    distractor_level = float(config["robustness"]["dev_distractor_level"])
    for strength in config["calibration"]["semantic_anchor"]:
        strength = float(strength)
        clean_rows = []
        stressed_rows = []
        for graph, raw_probabilities in cache[selected_alpha]:
            clean = semantic_anchor_probabilities(graph, raw_probabilities, strength)
            clean_edges, clean_paths = _select(candidate_paths(graph, clean, config), config, weights)
            clean_rows.append(row_for(graph, clean_edges, clean_paths, "narrow_kg"))
            perturbed = perturb_probabilities(
                graph, raw_probabilities, "distractor_boost", distractor_level, int(config["seed"])
            )
            stressed = semantic_anchor_probabilities(graph, perturbed, strength)
            stressed_edges, stressed_paths = _select(candidate_paths(graph, stressed, config), config, weights)
            stressed_rows.append(row_for(graph, stressed_edges, stressed_paths, "narrow_kg"))
        clean_metrics = mean_metrics(clean_rows)
        stressed_metrics = mean_metrics(stressed_rows)
        clean_objective = 0.5 * clean_metrics["answer_hit"] + 0.3 * clean_metrics["proof_complete"] + 0.2 * clean_metrics["proof_edge_recall"]
        stressed_objective = 0.5 * stressed_metrics["answer_hit"] + 0.3 * stressed_metrics["proof_complete"] + 0.2 * stressed_metrics["proof_edge_recall"]
        anchor_grid.append(
            {
                "semantic_anchor": strength,
                "clean_objective": clean_objective,
                "stressed_objective": stressed_objective,
                "robust_objective": 0.65 * clean_objective + 0.35 * stressed_objective,
                "clean": clean_metrics,
                "stressed": stressed_metrics,
            }
        )
    best_anchor = max(
        anchor_grid,
        key=lambda row: (row["robust_objective"], row["clean_objective"], row["stressed_objective"]),
    )
    selected = dict(selected)
    selected["semantic_anchor"] = float(best_anchor["semantic_anchor"])
    return {
        "selection_scope": "development split only",
        "dev_graphs": len(dev_graphs),
        "objective": "0.5*answer_hit + 0.3*proof_complete + 0.2*proof_edge_recall",
        "selected": {key: selected[key] for key in ("alpha_global", "semantic_anchor", "coverage_weight", "redundancy_weight", "cost_weight")},
        "best_by_alpha": best_by_alpha,
        "semantic_anchor_grid": anchor_grid,
        "grid": sorted(grid_rows, key=lambda row: row["objective"], reverse=True),
    }


def perturb_probabilities(
    graph: PreparedGraph,
    probabilities: np.ndarray,
    condition: str,
    level: float,
    seed: int,
) -> np.ndarray:
    digest = hashlib.sha256(f"{seed}:{graph.sample.sample_id}:{condition}:{level}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    output = probabilities.astype(np.float64, copy=True)
    count = max(1, int(math.ceil(level * len(output))))
    if condition == "score_noise":
        logits = np.log(np.clip(output, 1e-6, 1 - 1e-6) / np.clip(1 - output, 1e-6, 1.0))
        output = 1.0 / (1.0 + np.exp(-(logits + rng.normal(0.0, 2.0 * level, len(output)))))
    elif condition == "edge_dropout":
        indices = rng.choice(len(output), size=min(count, len(output)), replace=False)
        output[indices] = 1e-6
    elif condition == "distractor_boost":
        distractors = np.flatnonzero(graph.targets.binary <= 0.0)
        if len(distractors):
            indices = rng.choice(distractors, size=min(count, len(distractors)), replace=False)
            output[indices] = np.maximum(output[indices], 0.95)
    else:
        raise ValueError(f"unknown perturbation: {condition}")
    return output.astype(np.float32)


def evaluate_narrow_seed(
    checkpoint: Path,
    dev_graphs: Sequence[PreparedGraph],
    test_graphs: Sequence[PreparedGraph],
    relation_features: np.ndarray,
    config: dict,
    device: torch.device,
    seed: int,
    seed_dir: Path,
) -> dict:
    calibration_limit = int(config["calibration"].get("max_dev_graphs", 0))
    calibration_graphs = stable_subset(dev_graphs, calibration_limit)
    tuning = calibrate(checkpoint, calibration_graphs, relation_features, config, device)
    (seed_dir / "calibration.json").write_text(json.dumps(tuning, indent=2) + "\n", encoding="utf-8")
    alphas = [float(value) for value in config["calibration"]["alphas"]]
    selected = tuning["selected"]
    alpha = float(selected["alpha_global"])
    anchor = float(selected["semantic_anchor"])
    weights = {key: float(selected[key]) for key in ("coverage_weight", "redundancy_weight", "cost_weight")}
    evaluation_cfg = config.get("evaluation", {})
    evaluated_alphas = alphas if bool(evaluation_cfg.get("run_alpha_sensitivity", True)) else [alpha]
    cache = probability_cache(checkpoint, test_graphs, relation_features, config, device, evaluated_alphas)
    sensitivity_rows = {}
    for current_alpha in evaluated_alphas:
        rows = []
        for graph, probabilities in cache[current_alpha]:
            anchored = semantic_anchor_probabilities(graph, probabilities, anchor)
            selected_edges, selected_paths = _select(candidate_paths(graph, anchored, config), config, weights)
            rows.append(row_for(graph, selected_edges, selected_paths, "narrow_kg"))
        sensitivity_rows[str(current_alpha)] = rows
    main_rows = sensitivity_rows[str(alpha)]
    write_jsonl(seed_dir / "narrow_kg_retrieval.jsonl", main_rows)

    robustness = {}
    conditions = config["robustness"]["conditions"] if bool(evaluation_cfg.get("run_robustness", True)) else []
    for condition in conditions:
        for raw_level in config["robustness"]["levels"]:
            level = float(raw_level)
            rows = []
            for graph, probabilities in cache[alpha]:
                perturbed = perturb_probabilities(graph, probabilities, condition, level, seed)
                anchored = semantic_anchor_probabilities(graph, perturbed, anchor)
                selected_edges, selected_paths = _select(candidate_paths(graph, anchored, config), config, weights)
                rows.append(row_for(graph, selected_edges, selected_paths, f"narrow_kg_{condition}_{level}"))
            key = f"{condition}@{level:.2f}"
            robustness[key] = rows
            write_jsonl(seed_dir / "robustness" / f"{condition}_{level:.2f}.jsonl", rows)
    for alpha_key, rows in sensitivity_rows.items():
        write_jsonl(seed_dir / "alpha_sensitivity" / f"alpha_{float(alpha_key):.2f}.jsonl", rows)
    return {"main": main_rows, "sensitivity": sensitivity_rows, "robustness": robustness, "calibration": tuning}


@torch.no_grad()
def evaluate_ggr_seed(
    checkpoint: Path,
    test_graphs: Sequence[PreparedGraph],
    relation_features: np.ndarray,
    config: dict,
    device: torch.device,
) -> list[dict]:
    model = load_model("ggr_controlled", relation_features, config, checkpoint, device)
    rows = []
    for index, graph in enumerate(test_graphs, start=1):
        output = model(**_to_tensors(graph, device))
        probabilities = torch.sigmoid(output.edge_logits).cpu().numpy()
        paths = candidate_paths(graph, probabilities, config)
        selected_edges, selected_paths = select_baseline_paths(paths, int(config["retrieval"]["edge_budget"]))
        rows.append(row_for(graph, selected_edges, selected_paths, "binarypath_gnn"))
        if index % 500 == 0 or index == len(test_graphs):
            print(f"BinaryPath-GNN {index}/{len(test_graphs)}", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def evaluate_advanced_baselines(
    test_graphs: Sequence[PreparedGraph], relation_features: np.ndarray, config: dict, output_dir: Path
) -> dict[str, list[dict]]:
    rows_by_method = {}
    for method in config["advanced_baselines"]:
        saved_path = output_dir / f"{method}_retrieval.jsonl"
        if saved_path.exists():
            saved = read_jsonl(saved_path)
            if [row["id"] for row in saved] == [graph.sample.sample_id for graph in test_graphs]:
                rows_by_method[method] = saved
                print(f"{method} reused {len(saved)}/{len(test_graphs)}", flush=True)
                continue
        rows = []
        for index, graph in enumerate(test_graphs, start=1):
            selected_edges, selected_paths = retrieve_controlled_baseline(
                method,
                graph,
                relation_features,
                max_hops=int(config["data"]["max_hops"]),
                beam_size=int(config["retrieval"]["beam_size"]),
                per_node_candidates=int(config["retrieval"]["per_node_candidates"]),
                edge_budget=int(config["retrieval"]["edge_budget"]),
            )
            rows.append(row_for(graph, selected_edges, selected_paths, method))
            if index % 500 == 0 or index == len(test_graphs):
                print(f"{method} {index}/{len(test_graphs)}", flush=True)
        rows_by_method[method] = rows
        write_jsonl(saved_path, rows)
    return rows_by_method


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def audit_rows(rows_by_name: dict[str, Sequence[dict]], budget: int) -> dict:
    if not rows_by_name:
        raise ValueError("no evaluation rows")
    reference_ids = None
    checks = {}
    for name, rows in rows_by_name.items():
        ids = [row["id"] for row in rows]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"{name}: IDs are empty or duplicated")
        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise ValueError(f"{name}: ordered IDs do not match")
        for row in rows:
            for metric in METRICS:
                if not math.isfinite(float(row[metric])):
                    raise ValueError(f"{name}: non-finite {metric}")
            for metric in RATE_METRICS:
                if not 0.0 <= float(row[metric]) <= 1.0:
                    raise ValueError(f"{name}: {metric} outside [0,1]")
            if float(row["selected_edges"]) > budget:
                raise ValueError(f"{name}: edge budget exceeded")
        checks[name] = {"rows": len(rows), "metrics": "finite", "rates": "bounded", "budget": "satisfied"}
    return {"ordered_id_pairing": "passed", "methods": checks}


def file_manifest(root: Path) -> dict:
    files = [path for path in root.rglob("*") if path.is_file() and path.name != "artifact_manifest.json"]
    return {
        "algorithm": "sha256",
        "files": {
            str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files)
        },
    }


def run(config: dict, device: torch.device) -> Path:
    review = preflight(config)
    print("preflight:", json.dumps(review), flush=True)
    output_dir = resolve(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen = copy.deepcopy(config)
    (output_dir / "frozen_config.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")

    relations = load_relations(resolve(config["data"]["data_dir"]) / "relations.txt")
    relation_features = relation_matrix(relations, int(config["model"]["text_dim"]))
    train_graphs, train_stats = prepare_split("train", config, relation_features)
    dev_graphs, dev_stats = prepare_split("dev", config, relation_features)
    test_graphs, test_stats = prepare_split("test", config, relation_features)
    usable_train = [graph for graph in train_graphs if graph.targets.reachable_answers]
    usable_dev = [graph for graph in dev_graphs if graph.targets.reachable_answers]
    if not usable_train or not usable_dev or not test_graphs:
        raise RuntimeError("empty prepared split")

    evaluation_cfg = config.get("evaluation", {})
    if bool(evaluation_cfg.get("run_advanced_baselines", True)):
        advanced_rows = evaluate_advanced_baselines(test_graphs, relation_features, config, output_dir)
    else:
        advanced_rows = {}
    narrow_runs = []
    ggr_runs = []
    calibrations = []
    sensitivity_by_alpha: dict[str, list[list[dict]]] = {}
    robustness_runs: dict[str, list[list[dict]]] = {}
    for index, seed in enumerate(config["seeds"], start=1):
        seed = int(seed)
        print(f"seed {index}/{len(config['seeds'])}", flush=True)
        seed_config = copy.deepcopy(config)
        seed_config["seed"] = seed
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_pattern = config.get("checkpoint_pattern")
        if checkpoint_pattern:
            checkpoint = resolve(str(checkpoint_pattern).format(seed=seed))
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
        else:
            seed_everything(seed)
            train_one("narrow_kg", usable_train, usable_dev, relation_features, seed_config, seed_dir, device)
            checkpoint = seed_dir / "narrow_kg.pt"
        result = evaluate_narrow_seed(
            checkpoint, usable_dev, test_graphs, relation_features, seed_config, device, seed, seed_dir
        )
        narrow_runs.append(result["main"])
        calibrations.append(result["calibration"]["selected"])
        for alpha, rows in result["sensitivity"].items():
            sensitivity_by_alpha.setdefault(alpha, []).append(rows)
        for key, rows in result["robustness"].items():
            robustness_runs.setdefault(key, []).append(rows)
        current_audit = audit_rows({"narrow_kg": result["main"], **result["robustness"]}, int(config["retrieval"]["edge_budget"]))
        (seed_dir / "post_run_audit.json").write_text(json.dumps(current_audit, indent=2) + "\n", encoding="utf-8")
        print(f"post-run audit seed {index}: passed", flush=True)

        if config.get("ggr_checkpoint_pattern"):
            ggr_checkpoint = resolve(str(config["ggr_checkpoint_pattern"]).format(seed=seed))
            ggr_path = seed_dir / "binarypath_gnn_retrieval.jsonl"
            if ggr_path.exists():
                candidate_rows = read_jsonl(ggr_path)
            else:
                candidate_rows = []
            if [row["id"] for row in candidate_rows] == [graph.sample.sample_id for graph in test_graphs]:
                ggr_rows = candidate_rows
                print(f"BinaryPath-GNN reused {len(ggr_rows)}/{len(test_graphs)}", flush=True)
            else:
                ggr_rows = evaluate_ggr_seed(ggr_checkpoint, test_graphs, relation_features, seed_config, device)
            ggr_runs.append(ggr_rows)
            write_jsonl(ggr_path, ggr_rows)
            audit_rows({"narrow_kg": result["main"], "binarypath_gnn": ggr_rows}, int(config["retrieval"]["edge_budget"]))
            print(f"post-run baseline pairing seed {index}: passed", flush=True)

    all_for_pairing = {**advanced_rows, "narrow_kg": narrow_runs[0]}
    if ggr_runs:
        all_for_pairing["binarypath_gnn"] = ggr_runs[0]
    final_audit = audit_rows(all_for_pairing, int(config["retrieval"]["edge_budget"]))
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "dataset": config["data"]["dataset"],
            "seeds": [int(seed) for seed in config["seeds"]],
            "edge_budget": int(config["retrieval"]["edge_budget"]),
            "baseline_scope": "controlled mechanism adapters on shared local subgraphs",
            "calibration_scope": "development split only",
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        },
        "preflight": review,
        "data_preparation": {"train": train_stats, "dev": dev_stats, "test": test_stats},
        "main": {
            "narrow_kg": aggregate(narrow_runs),
            **({"binarypath_gnn": aggregate(ggr_runs)} if ggr_runs else {}),
            **{name: aggregate([rows]) for name, rows in advanced_rows.items()},
        },
        "calibration_by_seed": calibrations,
        "alpha_sensitivity": {alpha: aggregate(rows) for alpha, rows in sensitivity_by_alpha.items()},
        "robustness": {key: aggregate(rows) for key, rows in robustness_runs.items()},
        "post_run_audit": final_audit,
    }
    result_path = output_dir / "extended_retrieval_results.json"
    result_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "artifact_manifest.json").write_text(json.dumps(file_manifest(output_dir), indent=2) + "\n", encoding="utf-8")
    print("final audit: passed", flush=True)
    print(result_path, flush=True)
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "config.smoke.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    if args.preflight_only:
        print(json.dumps(preflight(config), indent=2))
        return
    run(config, choose_device(args.device))


if __name__ == "__main__":
    main()
