from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy import stats


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CORE_DIR = PROJECT / "experiments" / "narrow_kg_webqsp"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from narrow_webqsp.data import load_relations, load_split
from narrow_webqsp.features import relation_matrix
from narrow_webqsp.paths import beam_candidates, retrieval_metrics, select_baseline_paths, select_narrow_paths
from narrow_webqsp.training import _to_tensors, load_model, prepare_graphs
from run_retrieval_suite import aggregate, read_jsonl, row_for, semantic_anchor_probabilities, write_jsonl


METRICS = ("answer_hit", "answer_recall", "proof_edge_recall", "proof_complete", "selected_edges", "selected_paths")


def resolve(text: str) -> Path:
    return (HERE / text).resolve()


def preflight(config: dict) -> dict:
    if "sk-or-" in json.dumps(config).lower():
        raise ValueError("credentials are forbidden")
    output_dir = resolve(config["output_dir"])
    if not (output_dir / "extended_retrieval_results.json").is_file():
        raise FileNotFoundError("run the WebQSP extended suite first")
    missing = []
    for seed in config["seeds"]:
        for path in (
            resolve(config["checkpoint_pattern"].format(seed=seed)),
            output_dir / f"seed_{seed}" / "calibration.json",
            output_dir / f"seed_{seed}" / "narrow_kg_retrieval.jsonl",
            output_dir / f"seed_{seed}" / "binarypath_gnn_retrieval.jsonl",
        ):
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(missing)
    budgets = [int(value) for value in config["analysis"]["budgets"]]
    if int(config["retrieval"]["edge_budget"]) not in budgets or any(value <= 0 for value in budgets):
        raise ValueError("budget grid must be positive and contain the main budget")
    return {"checkpoints": len(config["seeds"]), "budgets": budgets, "output": str(output_dir), "credential_scan": "clean"}


def candidates(graph, probabilities: np.ndarray, config: dict):
    return beam_candidates(
        graph.sample.edges,
        graph.sample.topics,
        probabilities,
        max_hops=int(config["data"]["max_hops"]),
        beam_size=int(config["retrieval"]["beam_size"]),
        per_node_candidates=int(config["retrieval"]["per_node_candidates"]),
    )


def select(paths, budget: int, weights: dict):
    return select_narrow_paths(
        paths,
        budget,
        coverage_weight=float(weights["coverage_weight"]),
        redundancy_weight=float(weights["redundancy_weight"]),
        cost_weight=float(weights["cost_weight"]),
    )


def paired_statistics(left_runs: Sequence[Sequence[dict]], right_runs: Sequence[Sequence[dict]], rounds: int, seed: int) -> dict:
    ids = [row["id"] for row in left_runs[0]]
    if any([row["id"] for row in rows] != ids for rows in list(left_runs) + list(right_runs)):
        raise ValueError("paired statistics require identical ordered IDs")
    rng = np.random.default_rng(seed)
    output = {}
    for metric in METRICS:
        differences = np.asarray(
            [[float(right[i][metric]) - float(left[i][metric]) for i in range(len(ids))] for left, right in zip(left_runs, right_runs)],
            dtype=np.float64,
        )
        question_differences = differences.mean(axis=0)
        draws = np.empty(rounds, dtype=np.float64)
        for index in range(rounds):
            sample = rng.integers(0, len(ids), len(ids))
            draws[index] = question_differences[sample].mean()
        run_differences = differences.mean(axis=1)
        sem = stats.sem(run_differences)
        t_interval = stats.t.interval(0.95, len(run_differences) - 1, loc=run_differences.mean(), scale=sem)
        test = stats.ttest_rel(
            [np.mean([float(row[metric]) for row in rows]) for rows in right_runs],
            [np.mean([float(row[metric]) for row in rows]) for rows in left_runs],
        )
        output[metric] = {
            "right_minus_left": float(question_differences.mean()),
            "question_bootstrap_ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
            "run_t_ci95": [float(t_interval[0]), float(t_interval[1])],
            "paired_t_p": float(test.pvalue),
        }
    return output


def deterministic_baseline_bootstrap(narrow_runs: Sequence[Sequence[dict]], baseline: Sequence[dict], rounds: int, seed: int) -> dict:
    ids = [row["id"] for row in baseline]
    if any([row["id"] for row in rows] != ids for rows in narrow_runs):
        raise ValueError("baseline bootstrap IDs differ")
    rng = np.random.default_rng(seed)
    output = {}
    for metric in METRICS:
        differences = np.asarray(
            [np.mean([float(rows[i][metric]) for rows in narrow_runs]) - float(baseline[i][metric]) for i in range(len(ids))]
        )
        draws = np.empty(rounds)
        for index in range(rounds):
            sample = rng.integers(0, len(ids), len(ids))
            draws[index] = differences[sample].mean()
        output[metric] = {
            "narrow_minus_baseline": float(differences.mean()),
            "question_bootstrap_ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        }
    return output


@torch.no_grad()
def run(config: dict, device: torch.device) -> Path:
    review = preflight(config)
    print("preflight:", json.dumps(review), flush=True)
    output_dir = resolve(config["output_dir"])
    analysis_dir = output_dir / "additional_analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve(config["data"]["data_dir"])
    relations = load_relations(data_dir / "relations.txt")
    relation_features = relation_matrix(relations, int(config["model"]["text_dim"]))
    samples = load_split(data_dir, "test", int(config["data"]["retrieval_test_samples"]), int(config["seed"]) + 2)
    graphs, preparation = prepare_graphs(
        samples,
        relation_features,
        text_dim=int(config["model"]["text_dim"]),
        max_hops=int(config["data"]["max_hops"]),
        max_paths_per_answer=int(config["data"]["max_gold_paths_per_answer"]),
        target_config=config["training"],
    )
    budgets = [int(value) for value in config["analysis"]["budgets"]]
    main_budget = int(config["retrieval"]["edge_budget"])
    budget_runs = {str(value): [] for value in budgets}
    ablation_runs = {name: [] for name in ("no_semantic_anchor", "learned_gate_fusion", "no_relation_coverage", "no_overlap_penalty", "score_ordered_selection")}

    for seed_index, seed in enumerate(config["seeds"], start=1):
        seed = int(seed)
        seed_config = copy.deepcopy(config)
        seed_config["seed"] = seed
        checkpoint = resolve(config["checkpoint_pattern"].format(seed=seed))
        calibration = json.loads((output_dir / f"seed_{seed}" / "calibration.json").read_text())
        chosen = calibration["selected"]
        alpha = float(chosen["alpha_global"])
        anchor = float(chosen["semantic_anchor"])
        weights = {key: float(chosen[key]) for key in ("coverage_weight", "redundancy_weight", "cost_weight")}
        model = load_model("narrow_kg", relation_features, seed_config, checkpoint, device)
        per_budget = {str(value): [] for value in budgets}
        per_ablation = {name: [] for name in ablation_runs}
        for index, graph in enumerate(graphs, start=1):
            output = model(**_to_tensors(graph, device))
            raw_logits = alpha * output.global_logits + (1.0 - alpha) * output.local_logits
            raw_probabilities = torch.sigmoid(raw_logits).cpu().numpy()
            main_probabilities = semantic_anchor_probabilities(graph, raw_probabilities, anchor)
            main_candidates = candidates(graph, main_probabilities, config)
            for budget in budgets:
                selected_edges, selected_paths = select(main_candidates, budget, weights)
                per_budget[str(budget)].append(row_for(graph, selected_edges, selected_paths, "narrow_kg"))

            no_anchor_candidates = candidates(graph, raw_probabilities, config)
            selected_edges, selected_paths = select(no_anchor_candidates, main_budget, weights)
            per_ablation["no_semantic_anchor"].append(row_for(graph, selected_edges, selected_paths, "no_semantic_anchor"))

            learned_probabilities = semantic_anchor_probabilities(graph, torch.sigmoid(output.edge_logits).cpu().numpy(), anchor)
            learned_candidates = candidates(graph, learned_probabilities, config)
            selected_edges, selected_paths = select(learned_candidates, main_budget, weights)
            per_ablation["learned_gate_fusion"].append(row_for(graph, selected_edges, selected_paths, "learned_gate_fusion"))

            coverage_weights = {**weights, "coverage_weight": 0.0}
            selected_edges, selected_paths = select(main_candidates, main_budget, coverage_weights)
            per_ablation["no_relation_coverage"].append(row_for(graph, selected_edges, selected_paths, "no_relation_coverage"))

            overlap_weights = {**weights, "redundancy_weight": 0.0}
            selected_edges, selected_paths = select(main_candidates, main_budget, overlap_weights)
            per_ablation["no_overlap_penalty"].append(row_for(graph, selected_edges, selected_paths, "no_overlap_penalty"))

            selected_edges, selected_paths = select_baseline_paths(main_candidates, main_budget)
            per_ablation["score_ordered_selection"].append(row_for(graph, selected_edges, selected_paths, "score_ordered_selection"))
            if index % 500 == 0 or index == len(graphs):
                print(f"additional seed {seed_index}/{len(config['seeds'])}: {index}/{len(graphs)}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        for budget, rows in per_budget.items():
            if int(budget) == main_budget:
                canonical = read_jsonl(output_dir / f"seed_{seed}" / "narrow_kg_retrieval.jsonl")
                if [row["id"] for row in canonical] != [row["id"] for row in rows]:
                    raise ValueError("canonical main-budget IDs differ")
                rows = canonical
                per_budget[budget] = rows
            budget_runs[budget].append(rows)
            write_jsonl(analysis_dir / f"seed_{seed}" / f"budget_{budget}.jsonl", rows)
        for name, rows in per_ablation.items():
            ablation_runs[name].append(rows)
            write_jsonl(analysis_dir / f"seed_{seed}" / f"ablation_{name}.jsonl", rows)
        expected_ids = [graph.sample.sample_id for graph in graphs]
        for name, rows in {**per_budget, **per_ablation}.items():
            if [row["id"] for row in rows] != expected_ids:
                raise ValueError(f"{name}: ID mismatch")
            if any(row["selected_edges"] > (int(name) if str(name).isdigit() else main_budget) for row in rows):
                raise ValueError(f"{name}: budget exceeded")
        print(f"post-run additional audit seed {seed_index}: passed", flush=True)

    narrow_runs = [read_jsonl(output_dir / f"seed_{seed}" / "narrow_kg_retrieval.jsonl") for seed in config["seeds"]]
    binary_runs = [read_jsonl(output_dir / f"seed_{seed}" / "binarypath_gnn_retrieval.jsonl") for seed in config["seeds"]]
    rounds = int(config["analysis"]["bootstrap_rounds"])
    advanced = {
        name: read_jsonl(output_dir / f"{name}_retrieval.jsonl")
        for name in config["advanced_baselines"]
    }
    results = {
        "data_preparation": preparation,
        "budget_sensitivity": {budget: aggregate(rows) for budget, rows in budget_runs.items()},
        "inference_ablations": {
            "full_narrow_kg": aggregate(narrow_runs),
            **{name: aggregate(rows) for name, rows in ablation_runs.items()},
        },
        "paired_binarypath": paired_statistics(binary_runs, narrow_runs, rounds, int(config["seed"])),
        "advanced_baseline_bootstrap": {
            name: deterministic_baseline_bootstrap(narrow_runs, rows, rounds, int(config["seed"]) + index)
            for index, (name, rows) in enumerate(advanced.items())
        },
    }
    result_path = analysis_dir / "additional_analysis.json"
    result_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {
        str(path.relative_to(analysis_dir)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(analysis_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    (analysis_dir / "manifest.json").write_text(json.dumps({"algorithm": "sha256", "files": manifest}, indent=2) + "\n")
    print("final additional audit: passed", flush=True)
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "config.webqsp.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.resolve().read_text())
    config.setdefault("analysis", {"budgets": [4, 8, 12, 16, 24], "bootstrap_rounds": 10000})
    if args.preflight_only:
        print(json.dumps(preflight(config), indent=2))
        return
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(run(config, device))


if __name__ == "__main__":
    main()
