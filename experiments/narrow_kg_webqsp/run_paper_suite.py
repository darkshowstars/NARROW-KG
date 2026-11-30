from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from narrow_webqsp.data import load_relations, load_split
from narrow_webqsp.evaluation import tune_narrow_selector
from narrow_webqsp.features import relation_matrix
from narrow_webqsp.models import NarrowRetriever
from narrow_webqsp.paths import (
    GoldTargets,
    PathRecord,
    beam_candidates,
    retrieval_metrics,
    select_baseline_paths,
    select_narrow_paths,
)
from narrow_webqsp.training import (
    PreparedGraph,
    _to_tensors,
    load_model,
    prepare_graphs,
    seed_everything,
    train_one,
)
from narrow_webqsp.validation import validate_all


PROJECT_DIR = Path(__file__).resolve().parent
METRICS = (
    "answer_hit",
    "answer_recall",
    "proof_edge_recall",
    "proof_complete",
    "selected_edges",
    "selected_paths",
)


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_data_dir(config: dict) -> Path:
    return (PROJECT_DIR / config["data"]["data_dir"]).resolve()


def resolve_suite_dir(config: dict) -> Path:
    return (PROJECT_DIR / config["paper_suite"]["output_dir"]).resolve()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(requested)


def mean_metrics(rows: Sequence[dict]) -> dict[str, float]:
    return {key: float(np.mean([float(row[key]) for row in rows])) for key in METRICS}


def retarget(graphs: Sequence[PreparedGraph], eta: float, floor: float) -> list[PreparedGraph]:
    output: list[PreparedGraph] = []
    for graph in graphs:
        old = graph.targets
        peak = float(old.path_mass.max())
        normalized = old.path_mass / peak if peak > 0.0 else old.path_mass
        necessity = eta * np.minimum(normalized, 1.0) + (1.0 - eta) * np.minimum(old.counterfactual, 1.0)
        necessity = np.maximum(necessity, floor * old.binary).astype(np.float32)
        targets = GoldTargets(
            old.binary,
            necessity,
            old.path_mass,
            old.counterfactual,
            old.paths,
            old.reachable_answers,
        )
        output.append(replace(graph, targets=targets))
    return output


def prepare_split_once(
    split: str,
    config: dict,
    data_dir: Path,
    relation_features: np.ndarray,
) -> tuple[list[PreparedGraph], dict]:
    limit_key = {"train": "train_samples", "dev": "dev_samples", "test": "retrieval_test_samples"}[split]
    limit = int(config["data"][limit_key])
    seed_offset = {"train": 0, "dev": 1, "test": 2}[split]
    print(f"prepare {split}: loading limit={limit or 'all'}", flush=True)
    samples = load_split(data_dir, split, limit, int(config["seed"]) + seed_offset)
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


@torch.no_grad()
def candidate_caches(
    method: str,
    checkpoint: Path,
    graphs: Sequence[PreparedGraph],
    relation_features: np.ndarray,
    config: dict,
    device: torch.device,
    branches: Sequence[str],
) -> dict[str, list[tuple[PreparedGraph, list[PathRecord]]]]:
    model = load_model(method, relation_features, config, checkpoint, device)
    caches = {branch: [] for branch in branches}
    data_cfg = config["data"]
    retrieval_cfg = config["retrieval"]
    for index, graph in enumerate(graphs, start=1):
        output = model(**_to_tensors(graph, device))
        logits_by_branch = {"fused": output.edge_logits, "global": output.global_logits}
        if output.local_logits is not None:
            logits_by_branch["local"] = output.local_logits
        for branch in branches:
            probabilities = torch.sigmoid(logits_by_branch[branch]).cpu().numpy()
            candidates = beam_candidates(
                graph.sample.edges,
                graph.sample.topics,
                probabilities,
                max_hops=int(data_cfg["max_hops"]),
                beam_size=int(retrieval_cfg["beam_size"]),
                per_node_candidates=int(retrieval_cfg["per_node_candidates"]),
            )
            caches[branch].append((graph, candidates))
        if index % 250 == 0 or index == len(graphs):
            print(f"cache {method} {index}/{len(graphs)} branches={','.join(branches)}", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return caches


def rows_from_cache(
    cache: Sequence[tuple[PreparedGraph, list[PathRecord]]],
    budget: int,
    selector: str,
    selector_weights: dict[str, float] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    for graph, candidates in cache:
        if selector == "ggr":
            selected_edges, selected_paths = select_baseline_paths(candidates, budget)
        elif selector == "topk":
            selected_edges, selected_paths = select_baseline_paths(candidates, budget)
        elif selector == "narrow":
            weights = selector_weights or {}
            selected_edges, selected_paths = select_narrow_paths(
                candidates,
                budget,
                coverage_weight=float(weights.get("coverage_weight", 0.0)),
                redundancy_weight=float(weights.get("redundancy_weight", 0.0)),
                cost_weight=float(weights.get("cost_weight", 0.0)),
            )
        else:
            raise ValueError(f"unknown selector: {selector}")
        rows.append(
            {
                "id": graph.sample.sample_id,
                **retrieval_metrics(
                    selected_edges,
                    selected_paths,
                    graph.sample.edges,
                    graph.targets,
                    graph.sample.answer_ids,
                ),
            }
        )
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def aggregate_method(seed_rows: Sequence[Sequence[dict]]) -> dict:
    per_seed = [mean_metrics(rows) for rows in seed_rows]
    return {
        key: {
            "mean": float(np.mean([row[key] for row in per_seed])),
            "std": float(np.std([row[key] for row in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
        }
        for key in METRICS
    }


def paired_question_bootstrap(
    ggr_seed_rows: Sequence[Sequence[dict]],
    narrow_seed_rows: Sequence[Sequence[dict]],
    rounds: int,
    seed: int,
) -> dict[str, dict]:
    if len(ggr_seed_rows) != len(narrow_seed_rows):
        raise ValueError("seed counts differ")
    reference_ids = [row["id"] for row in ggr_seed_rows[0]]
    for rows in list(ggr_seed_rows) + list(narrow_seed_rows):
        if [row["id"] for row in rows] != reference_ids:
            raise ValueError("paired rows have different question IDs")
    rng = np.random.default_rng(seed)
    result: dict[str, dict] = {}
    for metric in METRICS:
        differences = np.asarray(
            [
                [float(narrow[index][metric]) - float(ggr[index][metric]) for index in range(len(reference_ids))]
                for ggr, narrow in zip(ggr_seed_rows, narrow_seed_rows)
            ],
            dtype=np.float64,
        )
        question_delta = differences.mean(axis=0)
        draws = np.empty(rounds, dtype=np.float64)
        for draw in range(rounds):
            sampled_ids = rng.integers(0, len(reference_ids), len(reference_ids))
            draws[draw] = question_delta[sampled_ids].mean()
        seed_deltas = differences.mean(axis=1)
        result[metric] = {
            "narrow_minus_ggr": float(question_delta.mean()),
            "ci95_low": float(np.quantile(draws, 0.025)),
            "ci95_high": float(np.quantile(draws, 0.975)),
            "seed_delta_mean": float(seed_deltas.mean()),
            "seed_delta_std": float(seed_deltas.std(ddof=1)) if len(seed_deltas) > 1 else 0.0,
        }
    return result


def failure_attribution(rows_by_seed: Sequence[Sequence[dict]], preparation: dict) -> dict:
    categories = {
        "empty_or_unlinked_graph": 0,
        "answer_unreachable": 0,
        "retriever_miss": 0,
        "incomplete_selected_proof": 0,
        "complete_proof": 0,
    }
    dropped = int(preparation.get("no_edges", 0)) + int(preparation.get("topic_missing", 0))
    categories["empty_or_unlinked_graph"] = dropped * len(rows_by_seed)
    for rows in rows_by_seed:
        for row in rows:
            if float(row["reachable_answer_fraction"]) == 0.0:
                categories["answer_unreachable"] += 1
            elif float(row["proof_complete"]) > 0.0:
                categories["complete_proof"] += 1
            elif float(row["proof_edge_recall"]) > 0.0:
                categories["incomplete_selected_proof"] += 1
            else:
                categories["retriever_miss"] += 1
    denominator = int(preparation["input"]) * len(rows_by_seed)
    return {
        "denominator": denominator,
        "counts": categories,
        "rates": {key: value / denominator for key, value in categories.items()},
    }


def file_manifest(root: Path) -> dict:
    files = [path for path in root.rglob("*") if path.is_file() and path.name != "artifact_manifest.json"]
    return {
        "algorithm": "sha256",
        "files": {
            str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files)
        },
    }


def run_suite(config: dict, device: torch.device) -> Path:
    validation = validate_all(PROJECT_DIR, config)
    print("logic validation:", json.dumps(validation), flush=True)
    seeds = [int(seed) for seed in config["seeds"]]
    budgets = [int(value) for value in config["paper_suite"]["budgets"]]
    default_budget = int(config["retrieval"]["edge_budget"])
    if default_budget not in budgets:
        raise ValueError("paper_suite budgets must contain retrieval.edge_budget")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    suite_dir = resolve_suite_dir(config)
    suite_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir(config)
    relations = load_relations(data_dir / "relations.txt")
    relation_features = relation_matrix(relations, int(config["model"]["text_dim"]))

    train_graphs, train_stats = prepare_split_once("train", config, data_dir, relation_features)
    dev_graphs, dev_stats = prepare_split_once("dev", config, data_dir, relation_features)
    test_graphs, test_stats = prepare_split_once("test", config, data_dir, relation_features)
    usable_train = [graph for graph in train_graphs if graph.targets.reachable_answers]
    usable_dev = [graph for graph in dev_graphs if graph.targets.reachable_answers]
    if not usable_train or not usable_dev or not test_graphs:
        raise RuntimeError("prepared graph set is empty")

    target_variants = {
        "no_counterfactual": (retarget(usable_train, 1.0, float(config["training"]["positive_floor"])),
                              retarget(usable_dev, 1.0, float(config["training"]["positive_floor"]))),
        "no_path_posterior": (retarget(usable_train, 0.0, float(config["training"]["positive_floor"])),
                              retarget(usable_dev, 0.0, float(config["training"]["positive_floor"]))),
        "no_positive_floor": (retarget(usable_train, float(config["training"]["eta_path"]), 0.0),
                              retarget(usable_dev, float(config["training"]["eta_path"]), 0.0)),
    }

    ggr_seed_rows: list[list[dict]] = []
    narrow_seed_rows: list[list[dict]] = []
    sensitivity: dict[str, dict[int, list[list[dict]]]] = {
        "ggr_controlled": {budget: [] for budget in budgets},
        "narrow_kg": {budget: [] for budget in budgets},
    }
    ablation_rows: dict[str, list[list[dict]]] = {
        name: []
        for name in (
            "no_counterfactual",
            "no_path_posterior",
            "no_positive_floor",
            "no_coverage_auxiliary",
            "local_branch_only",
            "global_branch_only",
            "topk_path_selection",
        )
    }
    selected_weights: list[dict] = []

    for seed_index, seed in enumerate(seeds, start=1):
        print(f"seed {seed_index}/{len(seeds)}: {seed}", flush=True)
        seed_config = copy.deepcopy(config)
        seed_config["seed"] = seed
        seed_dir = suite_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_everything(seed)
        train_one("ggr_controlled", usable_train, usable_dev, relation_features, seed_config, seed_dir, device)
        seed_everything(seed)
        train_one("narrow_kg", usable_train, usable_dev, relation_features, seed_config, seed_dir, device)
        tuning = tune_narrow_selector(usable_dev, relation_features, seed_config, seed_dir, device)
        weights = tuning["selected"]
        selected_weights.append(weights)

        ggr_cache = candidate_caches(
            "ggr_controlled",
            seed_dir / "ggr_controlled.pt",
            test_graphs,
            relation_features,
            seed_config,
            device,
            ("fused",),
        )["fused"]
        narrow_caches = candidate_caches(
            "narrow_kg",
            seed_dir / "narrow_kg.pt",
            test_graphs,
            relation_features,
            seed_config,
            device,
            ("fused", "local", "global"),
        )
        for budget in budgets:
            sensitivity["ggr_controlled"][budget].append(rows_from_cache(ggr_cache, budget, "ggr"))
            sensitivity["narrow_kg"][budget].append(
                rows_from_cache(narrow_caches["fused"], budget, "narrow", weights)
            )
        ggr_rows = sensitivity["ggr_controlled"][default_budget][-1]
        narrow_rows = sensitivity["narrow_kg"][default_budget][-1]
        ggr_seed_rows.append(ggr_rows)
        narrow_seed_rows.append(narrow_rows)
        write_jsonl(seed_dir / "ggr_controlled_retrieval.jsonl", ggr_rows)
        write_jsonl(seed_dir / "narrow_kg_retrieval.jsonl", narrow_rows)

        ablation_rows["local_branch_only"].append(
            rows_from_cache(narrow_caches["local"], default_budget, "narrow", weights)
        )
        ablation_rows["global_branch_only"].append(
            rows_from_cache(narrow_caches["global"], default_budget, "narrow", weights)
        )
        ablation_rows["topk_path_selection"].append(
            rows_from_cache(narrow_caches["fused"], default_budget, "topk")
        )

        for variant, (variant_train, variant_dev) in target_variants.items():
            print(f"seed {seed}: train ablation {variant}", flush=True)
            variant_dir = seed_dir / "ablations" / variant
            variant_dir.mkdir(parents=True, exist_ok=True)
            seed_everything(seed)
            train_one("narrow_kg", variant_train, variant_dev, relation_features, seed_config, variant_dir, device)
            variant_tuning = tune_narrow_selector(
                variant_dev, relation_features, seed_config, variant_dir, device
            )["selected"]
            cache = candidate_caches(
                "narrow_kg",
                variant_dir / "narrow_kg.pt",
                test_graphs,
                relation_features,
                seed_config,
                device,
                ("fused",),
            )["fused"]
            rows = rows_from_cache(cache, default_budget, "narrow", variant_tuning)
            ablation_rows[variant].append(rows)
            write_jsonl(variant_dir / "retrieval.jsonl", rows)

        print(f"seed {seed}: train ablation no_coverage_auxiliary", flush=True)
        no_aux_config = copy.deepcopy(seed_config)
        no_aux_config["training"]["coverage_aux_weight"] = 0.0
        no_aux_dir = seed_dir / "ablations" / "no_coverage_auxiliary"
        no_aux_dir.mkdir(parents=True, exist_ok=True)
        seed_everything(seed)
        train_one("narrow_kg", usable_train, usable_dev, relation_features, no_aux_config, no_aux_dir, device)
        no_aux_weights = tune_narrow_selector(
            usable_dev, relation_features, no_aux_config, no_aux_dir, device
        )["selected"]
        no_aux_cache = candidate_caches(
            "narrow_kg",
            no_aux_dir / "narrow_kg.pt",
            test_graphs,
            relation_features,
            no_aux_config,
            device,
            ("fused",),
        )["fused"]
        no_aux_rows = rows_from_cache(no_aux_cache, default_budget, "narrow", no_aux_weights)
        ablation_rows["no_coverage_auxiliary"].append(no_aux_rows)
        write_jsonl(no_aux_dir / "retrieval.jsonl", no_aux_rows)

    sensitivity_summary = {
        method: {
            str(budget): aggregate_method(rows_by_seed)
            for budget, rows_by_seed in budget_rows.items()
        }
        for method, budget_rows in sensitivity.items()
    }
    main = {
        "ggr_controlled": aggregate_method(ggr_seed_rows),
        "narrow_kg": aggregate_method(narrow_seed_rows),
        "paired_question_bootstrap": paired_question_bootstrap(
            ggr_seed_rows,
            narrow_seed_rows,
            int(config["paper_suite"]["bootstrap_rounds"]),
            int(config["seed"]),
        ),
    }
    ablations = {"full_narrow_kg": aggregate_method(narrow_seed_rows)}
    for name, rows in ablation_rows.items():
        summary = aggregate_method(rows)
        summary["delta_vs_full"] = {
            metric: summary[metric]["mean"] - main["narrow_kg"][metric]["mean"]
            for metric in METRICS
        }
        ablations[name] = summary

    results = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "dataset": config["data"]["dataset"],
            "seeds": seeds,
            "budgets": budgets,
            "default_budget": default_budget,
            "bootstrap_rounds": int(config["paper_suite"]["bootstrap_rounds"]),
            "baseline_scope": "controlled GGR reproduction with shared hashed features",
            "architecture_branch_ablations": "inference-time branch isolation from each trained fused model",
            "generator_evaluation": "not rerun by this retrieval suite",
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        },
        "data_preparation": {"train": train_stats, "dev": dev_stats, "test": test_stats},
        "selector_weights_by_seed": selected_weights,
        "main": main,
        "sensitivity": sensitivity_summary,
        "ablations": ablations,
        "failure_attribution": {
            "ggr_controlled": failure_attribution(ggr_seed_rows, test_stats),
            "narrow_kg": failure_attribution(narrow_seed_rows, test_stats),
        },
    }
    result_path = suite_dir / "paper_suite_results.json"
    result_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (suite_dir / "frozen_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (suite_dir / "artifact_manifest.json").write_text(
        json.dumps(file_manifest(suite_dir), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"results: {result_path}", flush=True)
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.paper.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    run_suite(load_config(args.config.resolve()), choose_device(args.device))


if __name__ == "__main__":
    main()
