"""Select the global evidence budget on WebQSP development data.

The learned checkpoints and their existing development-calibrated fusion and
selector weights are frozen.  Only the unique-edge cap changes.  A normalized
Kneedle rule is applied to the development objective; the test curve is
reported only after the budget has been selected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CORE_DIR = PROJECT / "experiments" / "narrow_kg_webqsp"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from narrow_webqsp.data import load_relations, load_split
from narrow_webqsp.features import relation_matrix
from narrow_webqsp.paths import beam_candidates, select_narrow_paths
from narrow_webqsp.training import _to_tensors, load_model, prepare_graphs
from run_retrieval_suite import aggregate, row_for, semantic_anchor_probabilities, write_jsonl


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


def preflight(config: dict) -> dict:
    if "sk-" in json.dumps(config).lower():
        raise ValueError("credentials are forbidden in retrieval configuration")
    budgets = [int(value) for value in config["budget_selection"]["budgets"]]
    if budgets != sorted(set(budgets)) or len(budgets) < 5 or budgets[0] <= 0:
        raise ValueError("budget grid must contain at least five unique positive values in ascending order")
    if int(config["retrieval"]["edge_budget"]) not in budgets:
        raise ValueError("pilot grid must include the current evidence budget")
    data_dir = resolve(config["data"]["data_dir"])
    required = [data_dir / name for name in ("dev.json", "test.json", "entities.txt", "relations.txt")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    output_root = resolve(config["output_dir"])
    checkpoint_paths = [resolve(config["checkpoint_pattern"].format(seed=seed)) for seed in config["seeds"]]
    calibration_paths = [output_root / f"seed_{seed}" / "calibration.json" for seed in config["seeds"]]
    missing = [str(path) for path in checkpoint_paths + calibration_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return {
        "selection_split": "development only",
        "report_split": "test only",
        "budgets": budgets,
        "checkpoints": len(checkpoint_paths),
        "credential_scan": "clean",
    }


def prepare_split(name: str, config: dict, relation_features: np.ndarray):
    data_dir = resolve(config["data"]["data_dir"])
    limit_key = "dev_samples" if name == "dev" else "retrieval_test_samples"
    offset = 1 if name == "dev" else 2
    samples = load_split(data_dir, name, int(config["data"][limit_key]), int(config["seed"]) + offset)
    return prepare_graphs(
        samples,
        relation_features,
        text_dim=int(config["model"]["text_dim"]),
        max_hops=int(config["data"]["max_hops"]),
        max_paths_per_answer=int(config["data"]["max_gold_paths_per_answer"]),
        target_config=config["training"],
    )


def candidate_paths(graph, probabilities: np.ndarray, config: dict):
    return beam_candidates(
        graph.sample.edges,
        graph.sample.topics,
        probabilities,
        max_hops=int(config["data"]["max_hops"]),
        beam_size=int(config["retrieval"]["beam_size"]),
        per_node_candidates=int(config["retrieval"]["per_node_candidates"]),
    )


def selector(paths, budget: int, selected: dict):
    return select_narrow_paths(
        paths,
        budget,
        coverage_weight=float(selected["coverage_weight"]),
        redundancy_weight=float(selected["redundancy_weight"]),
        cost_weight=float(selected["cost_weight"]),
    )


def objective(aggregate_row: dict) -> float:
    return (
        0.5 * float(aggregate_row["answer_hit"]["mean"])
        + 0.3 * float(aggregate_row["proof_complete"]["mean"])
        + 0.2 * float(aggregate_row["proof_edge_recall"]["mean"])
    )


def select_budget(curve: dict[str, dict], config: dict) -> dict:
    budgets = sorted(int(value) for value in curve)
    actual_edges = np.asarray([curve[str(value)]["selected_edges"]["mean"] for value in budgets], dtype=float)
    utilities = np.asarray([objective(curve[str(value)]) for value in budgets], dtype=float)
    x_span = float(actual_edges[-1] - actual_edges[0])
    y_span = float(utilities[-1] - utilities[0])
    if x_span <= 0.0 or y_span <= 0.0:
        raise ValueError("development curve does not have a positive span")
    x_norm = (actual_edges - actual_edges[0]) / x_span
    y_norm = (utilities - utilities[0]) / y_span
    knee_scores = y_norm - x_norm
    geometric_knee_index = int(np.argmax(knee_scores))
    marginal = [None]
    for index in range(1, len(budgets)):
        edge_delta = actual_edges[index] - actual_edges[index - 1]
        utility_delta = utilities[index] - utilities[index - 1]
        marginal.append(float(utility_delta / edge_delta) if edge_delta > 0 else 0.0)
    plateau_fraction = float(config["budget_selection"].get("plateau_fraction", 0.95))
    marginal_threshold = float(config["budget_selection"].get("marginal_objective_per_edge", 0.005))
    if not 0.0 < plateau_fraction <= 1.0 or marginal_threshold <= 0.0:
        raise ValueError("invalid plateau budget-selection thresholds")
    eligible = [
        index
        for index in range(1, len(budgets))
        if utilities[index] >= plateau_fraction * utilities.max()
        and marginal[index] is not None
        and marginal[index] < marginal_threshold
    ]
    best_index = eligible[0] if eligible else geometric_knee_index
    return {
        "rule": (
            "smallest development budget reaching the configured fraction of maximum utility "
            "with marginal objective gain below the configured per-edge threshold"
        ),
        "objective": "0.5*answer_hit + 0.3*proof_complete + 0.2*proof_edge_recall",
        "plateau_fraction": plateau_fraction,
        "marginal_objective_per_edge_threshold": marginal_threshold,
        "geometric_knee_budget": budgets[geometric_knee_index],
        "selected_budget": budgets[best_index],
        "selected_index": best_index,
        "points": [
            {
                "budget": budget,
                "actual_edges": float(actual_edges[index]),
                "objective": float(utilities[index]),
                "normalized_edges": float(x_norm[index]),
                "normalized_objective": float(y_norm[index]),
                "knee_score": float(knee_scores[index]),
                "marginal_objective_per_edge": marginal[index],
            }
            for index, budget in enumerate(budgets)
        ],
    }


def audit(rows_by_budget: dict[str, Sequence[dict]], expected_ids: Sequence[str]) -> None:
    for budget_text, rows in rows_by_budget.items():
        budget = int(budget_text)
        ids = [str(row["id"]) for row in rows]
        if ids != list(expected_ids) or len(ids) != len(set(ids)):
            raise ValueError(f"budget {budget}: incomplete, duplicate, or reordered IDs")
        for row in rows:
            if int(row["selected_edges"]) > budget:
                raise ValueError(f"budget {budget}: edge cap exceeded")
            for metric in METRICS:
                value = float(row[metric])
                if not math.isfinite(value):
                    raise ValueError(f"budget {budget}: non-finite {metric}")
            for metric in METRICS[:4]:
                if not 0.0 <= float(row[metric]) <= 1.0:
                    raise ValueError(f"budget {budget}: out-of-range {metric}")


@torch.no_grad()
def evaluate_split(name: str, graphs, relation_features: np.ndarray, config: dict, device: torch.device, artifact_dir: Path):
    budgets = [int(value) for value in config["budget_selection"]["budgets"]]
    all_runs = {str(budget): [] for budget in budgets}
    expected_ids = [str(graph.sample.sample_id) for graph in graphs]
    output_root = resolve(config["output_dir"])
    for run_index, raw_seed in enumerate(config["seeds"], start=1):
        seed = int(raw_seed)
        calibration = json.loads((output_root / f"seed_{seed}" / "calibration.json").read_text(encoding="utf-8"))
        selected = calibration["selected"]
        model = load_model(
            "narrow_kg",
            relation_features,
            config,
            resolve(config["checkpoint_pattern"].format(seed=seed)),
            device,
        )
        run_rows = {str(budget): [] for budget in budgets}
        for index, graph in enumerate(graphs, start=1):
            prediction = model(**_to_tensors(graph, device))
            alpha = float(selected["alpha_global"])
            logits = alpha * prediction.global_logits + (1.0 - alpha) * prediction.local_logits
            probabilities = torch.sigmoid(logits).cpu().numpy()
            anchored = semantic_anchor_probabilities(graph, probabilities, float(selected["semantic_anchor"]))
            paths = candidate_paths(graph, anchored, config)
            for budget in budgets:
                edges, chosen_paths = selector(paths, budget, selected)
                run_rows[str(budget)].append(row_for(graph, edges, chosen_paths, "narrow_kg"))
            if index % 500 == 0 or index == len(graphs):
                print(f"{name} run {run_index}/{len(config['seeds'])}: {index}/{len(graphs)}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        audit(run_rows, expected_ids)
        for budget_text, rows in run_rows.items():
            all_runs[budget_text].append(rows)
            write_jsonl(artifact_dir / name / f"seed_{seed}" / f"budget_{budget_text}.jsonl", rows)
        print(f"post-run budget audit {name} run {run_index}: passed", flush=True)
    return {budget: aggregate(runs) for budget, runs in all_runs.items()}


def run(config: dict, device: torch.device) -> Path:
    review = preflight(config)
    print("preflight:", json.dumps(review), flush=True)
    data_dir = resolve(config["data"]["data_dir"])
    relations = load_relations(data_dir / "relations.txt")
    relation_features = relation_matrix(relations, int(config["model"]["text_dim"]))
    dev_graphs, dev_stats = prepare_split("dev", config, relation_features)
    test_graphs, test_stats = prepare_split("test", config, relation_features)
    artifact_dir = resolve(config["output_dir"]) / "budget_selection"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    dev_curve = evaluate_split("dev", dev_graphs, relation_features, config, device, artifact_dir)
    selection = select_budget(dev_curve, config)
    print("development selection:", json.dumps(selection, indent=2), flush=True)
    test_curve = evaluate_split("test", test_graphs, relation_features, config, device, artifact_dir)
    payload = {
        "protocol": review,
        "data_preparation": {"dev": dev_stats, "test": test_stats},
        "development_curve": dev_curve,
        "selection": selection,
        "test_curve": test_curve,
    }
    result_path = artifact_dir / "budget_selection.json"
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    files = {
        path.relative_to(artifact_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(artifact_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    (artifact_dir / "manifest.json").write_text(json.dumps({"algorithm": "sha256", "files": files}, indent=2) + "\n")
    print("final budget audit: passed", flush=True)
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "config.webqsp.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.resolve().read_text(encoding="utf-8"))
    if args.preflight_only:
        print(json.dumps(preflight(config), indent=2))
        return
    if args.finalize_existing:
        review = preflight(config)
        artifact_dir = resolve(config["output_dir"]) / "budget_selection"
        result_path = artifact_dir / "budget_selection.json"
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        payload["protocol"] = review
        payload["selection"] = select_budget(payload["development_curve"], config)
        result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        files = {
            path.relative_to(artifact_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(artifact_dir.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        }
        (artifact_dir / "manifest.json").write_text(
            json.dumps({"algorithm": "sha256", "files": files}, indent=2) + "\n"
        )
        print(json.dumps(payload["selection"], indent=2))
        return
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    print(run(config, device))


if __name__ == "__main__":
    main()
