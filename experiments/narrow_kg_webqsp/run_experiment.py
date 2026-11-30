from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from narrow_webqsp.data import load_relations, load_split
from narrow_webqsp.evaluation import (
    evaluate_answers,
    evaluate_retrieval,
    summarize_saved_answers,
    tune_narrow_selector,
)
from narrow_webqsp.features import relation_matrix
from narrow_webqsp.openrouter_client import OpenRouterAnswerer, get_api_key
from narrow_webqsp.training import prepare_graphs, seed_everything, train_one
from narrow_webqsp.validation import validate_all


PROJECT_DIR = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_paths(config: dict) -> tuple[Path, Path]:
    data_dir = (PROJECT_DIR / config["data"]["data_dir"]).resolve()
    output_dir = (PROJECT_DIR / config["output_dir"]).resolve()
    return data_dir, output_dir


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return torch.device(requested)


def frozen_metadata(config: dict, device: torch.device) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "config": config,
    }


def prepare_split(split: str, limit: int, config: dict, data_dir: Path, relations: list[str]):
    split_seed_offset = {"train": 0, "dev": 1, "test": 2}[split]
    samples = load_split(data_dir, split, limit, int(config["seed"]) + split_seed_offset)
    matrix = relation_matrix(relations, int(config["model"]["text_dim"]))
    graphs, stats = prepare_graphs(
        samples,
        matrix,
        text_dim=int(config["model"]["text_dim"]),
        max_hops=int(config["data"]["max_hops"]),
        max_paths_per_answer=int(config["data"]["max_gold_paths_per_answer"]),
        target_config=config["training"],
    )
    return graphs, stats, matrix


def run_train(config: dict, device: torch.device) -> None:
    data_dir, output_dir = resolve_paths(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    relations = load_relations(data_dir / "relations.txt")
    train_graphs, train_stats, matrix = prepare_split(
        "train", int(config["data"]["train_samples"]), config, data_dir, relations
    )
    dev_graphs, dev_stats, _ = prepare_split(
        "dev", int(config["data"]["dev_samples"]), config, data_dir, relations
    )
    usable_train = [graph for graph in train_graphs if graph.targets.reachable_answers]
    usable_dev = [graph for graph in dev_graphs if graph.targets.reachable_answers]
    if not usable_train or not usable_dev:
        raise RuntimeError("no answer-reachable graphs were prepared")
    (output_dir / "frozen_run.json").write_text(
        json.dumps(frozen_metadata(config, device), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "train_ids": [graph.sample.sample_id for graph in usable_train],
                "dev_ids": [graph.sample.sample_id for graph in usable_dev],
                "train_preparation": train_stats,
                "dev_preparation": dev_stats,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    for method in ("ggr_controlled", "narrow_kg"):
        seed_everything(int(config["seed"]))
        train_one(method, usable_train, usable_dev, matrix, config, output_dir, device)
    tune_narrow_selector(usable_dev, matrix, config, output_dir, device)


def run_retrieval(config: dict, device: torch.device) -> dict:
    data_dir, output_dir = resolve_paths(config)
    for method in ("ggr_controlled", "narrow_kg"):
        if not (output_dir / f"{method}.pt").exists():
            raise RuntimeError(f"missing checkpoint: {output_dir / f'{method}.pt'}")
    relations = load_relations(data_dir / "relations.txt")
    graphs, stats, matrix = prepare_split(
        "test", int(config["data"]["retrieval_test_samples"]), config, data_dir, relations
    )
    metrics = evaluate_retrieval(graphs, matrix, config, output_dir, device)
    metrics["test_preparation"] = stats
    (output_dir / "retrieval_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def run_answer(config: dict, prompt_api_key: bool) -> dict:
    _, output_dir = resolve_paths(config)
    for method in ("ggr_controlled", "narrow_kg"):
        if not (output_dir / f"{method}_retrieval.jsonl").exists():
            raise RuntimeError("run evaluate-retrieval before answer evaluation")
    key = get_api_key(config["openrouter"], prompt_api_key)
    answerer = OpenRouterAnswerer(config["openrouter"], key)
    return evaluate_answers(config, PROJECT_DIR, output_dir, answerer)


def fmt(value: float | None) -> str:
    return "pending" if value is None else f"{value:.4f}"


def run_report(config: dict) -> Path:
    _, output_dir = resolve_paths(config)
    retrieval_path = output_dir / "retrieval_metrics.json"
    if not retrieval_path.exists():
        raise RuntimeError("retrieval metrics are missing")
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    answer_path = output_dir / "answer_metrics.json"
    answer_files = [output_dir / f"{method}_answers.jsonl" for method in ("ggr_controlled", "narrow_kg")]
    answers = summarize_saved_answers(config, output_dir) if all(path.exists() for path in answer_files) else {}
    lines = [
        "# WebQSP controlled pilot: GGR vs NARROW-KG",
        "",
        "> This is a controlled reproduction with shared hashed text features. It is not a reproduction of the published GGR absolute score.",
        "",
        f"- Retrieval questions: {retrieval['samples']}",
        f"- Answer questions: {answers.get('ggr_controlled', {}).get('samples', 'pending')}",
        f"- Generator: `{config['openrouter']['model']}`",
        f"- NARROW selector (dev only): `{retrieval['narrow_selector']}`",
        "",
        "| Method | Retrieval hit | Proof edge recall | Complete proof | Mean edges | Answer set-F1 | Exact set |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("ggr_controlled", "narrow_kg"):
        r = retrieval[method]
        a = answers.get(method, {})
        lines.append(
            f"| {method} | {fmt(r['answer_hit'])} | {fmt(r['proof_edge_recall'])} | "
            f"{fmt(r['proof_complete'])} | {fmt(r['selected_edges'])} | "
            f"{fmt(a.get('answer_f1'))} | {fmt(a.get('exact_set'))} |"
        )
    lines.extend(
        [
            "",
            "## Paired uncertainty",
            "",
        ]
    )
    for row in retrieval["paired_bootstrap"]:
        lines.append(
            f"- Retrieval `{row['metric']}` delta: {row['narrow_minus_ggr']:.4f}, "
            f"95% bootstrap CI [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]."
        )
    for row in answers.get("paired_bootstrap", []):
        lines.append(
            f"- Answer `{row['metric']}` delta: {row['narrow_minus_ggr']:.4f}, "
            f"95% bootstrap CI [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]."
        )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- Retrieval and answer samples are stable-hash selections from the official local WebQSP split, not hand-picked cases.",
            "- The original GGR artifacts are absent, so only within-pilot differences are valid.",
            "- The main research claim requires a later full-data, five-seed experiment with the published GGR feature pipeline.",
            "- LLM-judge scoring is not used; answer scores are deterministic normalized entity-name set metrics.",
            "- The phase-1 controller value is a diagnostic proxy and does not change evidence selection.",
        ]
    )
    output = output_dir / "COMPARISON_REPORT.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest_files = [
        output_dir / name
        for name in (
            "frozen_run.json",
            "split_manifest.json",
            "ggr_controlled.pt",
            "narrow_kg.pt",
            "selector_tuning.json",
            "ggr_controlled_retrieval.jsonl",
            "narrow_kg_retrieval.jsonl",
            "retrieval_metrics.json",
            "ggr_controlled_answers.jsonl",
            "narrow_kg_answers.jsonl",
            "answer_metrics.json",
            "COMPARISON_REPORT.md",
        )
    ]
    manifest = {
        "algorithm": "sha256",
        "files": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in manifest_files
            if path.exists()
        },
    }
    (output_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("validate", "train", "evaluate-retrieval", "evaluate-answer", "report", "all"))
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--prompt-api-key", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    device = choose_device(args.device)

    validation = validate_all(PROJECT_DIR, config)
    print("logic validation:", json.dumps(validation, ensure_ascii=False))
    if args.command == "report" and str(validation["output_pairing"]).startswith("stale_"):
        raise RuntimeError("answer outputs are stale; rerun evaluate-answer before report")
    if args.command == "validate":
        return
    if args.command in ("train", "all"):
        run_train(config, device)
    if args.command in ("evaluate-retrieval", "all"):
        metrics = run_retrieval(config, device)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.command == "evaluate-answer":
        metrics = run_answer(config, args.prompt_api_key)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.command in ("report", "all"):
        print("report:", run_report(config))


if __name__ == "__main__":
    main()
