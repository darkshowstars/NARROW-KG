from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CORE_DIR = PROJECT / "experiments" / "narrow_kg_webqsp"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from narrow_webqsp.data import load_relations, load_split
from narrow_webqsp.features import relation_matrix
from narrow_webqsp.paths import select_narrow_paths
from narrow_webqsp.training import prepare_graphs
from run_retrieval_suite import (
    aggregate,
    calibrate,
    candidate_paths,
    probability_cache,
    read_jsonl,
    row_for,
    semantic_anchor_probabilities,
    write_jsonl,
)


VARIANTS = (
    "no_path_posterior",
    "no_counterfactual",
    "no_coverage_auxiliary",
)
METRICS = (
    "answer_hit",
    "answer_recall",
    "proof_edge_recall",
    "proof_complete",
    "selected_edges",
    "selected_paths",
)


def resolve(text: str) -> Path:
    return (HERE / text).resolve()


def checkpoint_for(config: dict, seed: int, variant: str) -> Path:
    full = resolve(config["checkpoint_pattern"].format(seed=seed))
    return full.parent.parent / variant / "narrow_kg.pt"


def preflight(config: dict) -> dict:
    if "sk-or-" in json.dumps(config).lower():
        raise ValueError("credentials are forbidden")
    output_dir = resolve(config["output_dir"])
    existing = output_dir / "additional_analysis" / "additional_analysis.json"
    if not existing.exists():
        raise FileNotFoundError("run_additional_analysis.py first")
    missing = [
        str(checkpoint_for(config, int(seed), variant))
        for seed in config["seeds"]
        for variant in VARIANTS
        if not checkpoint_for(config, int(seed), variant).exists()
    ]
    if missing:
        raise FileNotFoundError(f"missing training-ablation checkpoints: {missing}")
    return {
        "variants": len(VARIANTS),
        "checkpoints": len(VARIANTS) * len(config["seeds"]),
        "output": str(output_dir / "additional_analysis"),
        "credential_scan": "clean",
    }


def choose_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def selected_rows(graphs, cached, calibration: dict, config: dict) -> list[dict]:
    chosen = calibration["selected"]
    anchor = float(chosen["semantic_anchor"])
    weights = {
        key: float(chosen[key])
        for key in ("coverage_weight", "redundancy_weight", "cost_weight")
    }
    rows = []
    budget = int(config["retrieval"]["edge_budget"])
    for graph, probabilities in cached:
        anchored = semantic_anchor_probabilities(graph, probabilities, anchor)
        paths = candidate_paths(graph, anchored, config)
        edges, selected = select_narrow_paths(
            paths,
            budget,
            coverage_weight=weights["coverage_weight"],
            redundancy_weight=weights["redundancy_weight"],
            cost_weight=weights["cost_weight"],
        )
        rows.append(row_for(graph, edges, selected, "narrow_kg"))
    return rows


@torch.no_grad()
def run(config: dict, device: torch.device) -> Path:
    review = preflight(config)
    print("preflight:", json.dumps(review), flush=True)
    output_dir = resolve(config["output_dir"])
    analysis_dir = output_dir / "additional_analysis"
    data_dir = resolve(config["data"]["data_dir"])
    relations = load_relations(data_dir / "relations.txt")
    relation_features = relation_matrix(relations, int(config["model"]["text_dim"]))
    dev_samples = load_split(data_dir, "dev", int(config["data"]["dev_samples"]), int(config["seed"]) + 1)
    test_samples = load_split(
        data_dir, "test", int(config["data"]["retrieval_test_samples"]), int(config["seed"]) + 2
    )
    dev_graphs, dev_prep = prepare_graphs(
        dev_samples,
        relation_features,
        text_dim=int(config["model"]["text_dim"]),
        max_hops=int(config["data"]["max_hops"]),
        max_paths_per_answer=int(config["data"]["max_gold_paths_per_answer"]),
        target_config=config["training"],
    )
    test_graphs, test_prep = prepare_graphs(
        test_samples,
        relation_features,
        text_dim=int(config["model"]["text_dim"]),
        max_hops=int(config["data"]["max_hops"]),
        max_paths_per_answer=int(config["data"]["max_gold_paths_per_answer"]),
        target_config=config["training"],
    )
    usable_dev_graphs = [graph for graph in dev_graphs if graph.targets.reachable_answers]
    if not usable_dev_graphs:
        raise RuntimeError("no development graph has a reachable labeled answer")
    expected_ids = [graph.sample.sample_id for graph in test_graphs]
    variant_runs = {variant: [] for variant in VARIANTS}
    for variant in VARIANTS:
        for seed_index, raw_seed in enumerate(config["seeds"], start=1):
            seed = int(raw_seed)
            seed_config = copy.deepcopy(config)
            seed_config["seed"] = seed
            checkpoint = checkpoint_for(config, seed, variant)
            variant_dir = analysis_dir / f"seed_{seed}" / f"training_{variant}"
            variant_dir.mkdir(parents=True, exist_ok=True)
            calibration_path = variant_dir / "calibration.json"
            rows_path = variant_dir / "retrieval.jsonl"
            if calibration_path.exists() and rows_path.exists():
                calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
                rows = read_jsonl(rows_path)
                if [row["id"] for row in rows] == expected_ids:
                    variant_runs[variant].append(rows)
                    print(f"{variant} seed {seed_index}: reused {len(rows)} rows", flush=True)
                    continue
            calibration = calibrate(
                checkpoint, usable_dev_graphs, relation_features, seed_config, device
            )
            calibration_path.write_text(
                json.dumps(calibration, indent=2) + "\n", encoding="utf-8"
            )
            alpha = float(calibration["selected"]["alpha_global"])
            cache = probability_cache(
                checkpoint, test_graphs, relation_features, seed_config, device, [alpha]
            )
            rows = selected_rows(test_graphs, cache[alpha], calibration, seed_config)
            write_jsonl(rows_path, rows)
            if [row["id"] for row in rows] != expected_ids:
                raise ValueError(f"{variant} seed {seed}: ordered IDs differ")
            for row in rows:
                if int(row["selected_edges"]) > int(config["retrieval"]["edge_budget"]):
                    raise ValueError(f"{variant} seed {seed}: budget exceeded")
                for metric in METRICS:
                    value = float(row[metric])
                    if not math.isfinite(value):
                        raise ValueError(f"{variant} seed {seed}: non-finite {metric}")
            variant_runs[variant].append(rows)
            print(f"post-run audit {variant} seed {seed_index}: passed", flush=True)

    result_path = analysis_dir / "additional_analysis.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))
    results["training_ablation_preparation"] = {
        "dev": dev_prep,
        "calibration_graphs": len(usable_dev_graphs),
        "test": test_prep,
    }
    results["training_ablations"] = {
        variant: aggregate(runs) for variant, runs in variant_runs.items()
    }
    result_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest = {
        str(path.relative_to(analysis_dir)).replace("\\", "/"):
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(analysis_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    (analysis_dir / "manifest.json").write_text(
        json.dumps({"algorithm": "sha256", "files": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("final training-ablation audit: passed", flush=True)
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "config.webqsp.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.resolve().read_text(encoding="utf-8"))
    if args.preflight_only:
        print(json.dumps(preflight(config), indent=2))
        return
    print(run(config, choose_device(args.device)))


if __name__ == "__main__":
    main()
