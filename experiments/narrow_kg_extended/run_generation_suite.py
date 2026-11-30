from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
from openai import OpenAI


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CORE_DIR = PROJECT / "experiments" / "narrow_kg_webqsp"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from narrow_webqsp.data import load_relations, resolve_entity_names
from narrow_webqsp.evaluation import answer_set_metrics
from narrow_webqsp.openrouter_client import parse_answers


BASIC_ARMS = ("io_prompt", "cot_prompt", "self_consistency")
ADVANCED_FILES = {
    "parog_adapter": "parog_adapter_retrieval.jsonl",
    "mobilekgqa_adapter": "mobilekgqa_adapter_retrieval.jsonl",
    "toporag_adapter": "toporag_adapter_retrieval.jsonl",
    "vog_adapter": "vog_adapter_retrieval.jsonl",
}


def resolve(text: str) -> Path:
    return (HERE / text).resolve()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def safe_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def usage_dict(response) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    return {
        key: int(getattr(usage, key, 0) or 0)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }


def add_usage(total: dict[str, int], current: dict[str, int]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[key] = int(total.get(key, 0)) + int(current.get(key, 0))


def call_model(client: OpenAI, model: str, prompt: str, config: dict, temperature: float) -> tuple[str, dict]:
    error = None
    attempts = int(config.get("max_attempts", 5))
    if attempts < 1:
        raise ValueError("max_attempts must be positive")
    for attempt in range(attempts):
        try:
            request = dict(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=int(config["max_tokens"]),
            )
            if model not in set(config.get("omit_temperature_models", [])):
                request["temperature"] = temperature
            model_options = config.get("model_options", {}).get(model)
            if model_options:
                request["extra_body"] = model_options
            response = client.chat.completions.create(**request)
            return response.choices[0].message.content or "", usage_dict(response)
        except Exception as exc:
            error = exc
            if attempt + 1 < attempts:
                delay = min(
                    float(config.get("maximum_backoff_seconds", 30)),
                    float(config.get("initial_backoff_seconds", 2)) * (2 ** attempt),
                )
                time.sleep(delay)
    raise RuntimeError(f"{type(error).__name__}: {error}")


def prompt_for(arm: str, question: str, evidence: Sequence[str]) -> str:
    if arm == "io_prompt":
        return (
            "Answer the question directly. Return valid JSON with one field named answers containing a list "
            f"of short entity names. Question: {question}"
        )
    if arm in {"cot_prompt", "self_consistency"}:
        return (
            "Reason step by step, then answer the question. Return valid JSON with fields reasoning and answers; "
            f"answers must be a list of short entity names. Question: {question}"
        )
    evidence_text = "\n".join(f"- {triple}" for triple in evidence) or "- No triple was retrieved."
    return (
        "Use the supplied knowledge-graph triples to answer the question. Return valid JSON with one field "
        "named answers containing a list of short entity names. Return an empty list when the evidence does not "
        f"support an answer.\nQuestion: {question}\nKnowledge-graph triples:\n{evidence_text}"
    )


def self_consistent_answer(
    client: OpenAI, model: str, prompt: str, config: dict, samples: int
) -> tuple[list[str], str, dict]:
    candidates = []
    raw = []
    total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for _ in range(samples):
        content, usage = call_model(client, model, prompt, config, 0.7)
        answers = parse_answers(content)
        canonical = tuple(sorted({" ".join(re.findall(r"[a-z0-9]+", answer.lower())) for answer in answers}))
        candidates.append((canonical, answers))
        raw.append(content)
        add_usage(total, usage)
    votes = Counter(key for key, _ in candidates)
    winner = max(votes, key=lambda key: (votes[key], key))
    selected = next(answers for key, answers in candidates if key == winner)
    return selected, json.dumps(raw, ensure_ascii=False), total


def stable_ids(rows: Sequence[dict], limit: int, seed: int) -> list[str]:
    eligible = [row for row in rows if row.get("gold_answers")]
    ranked = sorted(
        eligible,
        key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode("utf-8")).digest(),
    )
    return [str(row["id"]) for row in ranked[:limit]]


def load_dataset_arms(name: str, dataset_cfg: dict) -> tuple[dict[str, list[dict]], Path]:
    root = resolve(dataset_cfg["retrieval_root"])
    seed_dir = root / dataset_cfg["seed_dir"]
    if bool(dataset_cfg.get("run_advanced_baselines", True)):
        arms = {method: read_jsonl(root / filename) for method, filename in ADVANCED_FILES.items()}
    else:
        arms = {}
    arms["narrow_kg"] = read_jsonl(seed_dir / "narrow_kg_retrieval.jsonl")
    if bool(dataset_cfg.get("include_binarypath", False)):
        arms["binarypath_gnn"] = read_jsonl(seed_dir / "binarypath_gnn_retrieval.jsonl")
    for method, path_text in dataset_cfg.get("extra_arms", {}).items():
        if method in arms:
            raise ValueError(f"{name}: duplicate retrieval arm {method}")
        arms[method] = read_jsonl((root / path_text).resolve())
    reference = [row["id"] for row in arms["narrow_kg"]]
    if any([row["id"] for row in rows] != reference for rows in arms.values()):
        raise ValueError(f"{name}: retrieval arms do not share ordered IDs")
    return arms, resolve(dataset_cfg["data_dir"])


def preflight(config: dict, require_key: bool) -> dict:
    def contains_credential(value) -> bool:
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in {"api_key", "secret", "access_token"}:
                    return True
                if contains_credential(item):
                    return True
            return False
        if isinstance(value, list):
            return any(contains_credential(item) for item in value)
        if isinstance(value, str):
            return value.strip().lower().startswith(("sk-", "bearer "))
        return False

    if contains_credential(config):
        raise ValueError("configuration must reference an environment variable, never a credential")
    if len(config["model_ablation"]) != 3 or len(set(config["model_ablation"])) != 3:
        raise ValueError("model ablation requires three unique model IDs")
    if config["primary_model"] not in config["model_ablation"]:
        raise ValueError("the three-model ablation must include the primary model")
    if int(config["self_consistency_samples"]) < 3:
        raise ValueError("self-consistency requires at least three samples")
    if int(config.get("bootstrap_rounds", 10000)) < 1000:
        raise ValueError("at least 1000 bootstrap rounds are required")
    if int(config.get("max_attempts", 5)) < 1:
        raise ValueError("max_attempts must be positive")
    sample_limit = int(config["answer_samples_per_dataset"])
    if sample_limit <= 0:
        raise ValueError("answer sample count must be positive")
    entity_names = resolve(config["entity_names"])
    if not entity_names.exists():
        raise FileNotFoundError(f"missing entity-name file: {entity_names}")
    rows = {}
    estimated_calls = 0
    for name, dataset_cfg in config["datasets"].items():
        arms, _ = load_dataset_arms(name, dataset_cfg)
        rows[name] = {method: len(values) for method, values in arms.items()}
        eligible = sum(bool(row.get("gold_answers")) for row in arms["narrow_kg"])
        if eligible < sample_limit:
            raise ValueError(f"{name}: only {eligible} answerable rows for {sample_limit} requested")
        if bool(dataset_cfg.get("run_basic_prompts", True)):
            estimated_calls += sample_limit * (2 + int(config["self_consistency_samples"]))
        estimated_calls += sample_limit * len(arms)
        estimated_calls += sample_limit * (len(config["model_ablation"]) - 1)
    key_present = bool(os.getenv(config["api_key_env"], "").strip())
    if require_key and not key_present:
        raise RuntimeError(f"set {config['api_key_env']} in the current process")
    return {
        "datasets": rows,
        "basic_arms": len(BASIC_ARMS),
        "advanced_arms": len(ADVANCED_FILES),
        "model_ablation": len(config["model_ablation"]),
        "answer_samples_per_dataset": sample_limit,
        "estimated_requests": estimated_calls,
        "credential_in_config": False,
        "environment_key_present": key_present,
    }


def evidence_lookup(rows: Sequence[dict], data_dir: Path, entity_names_file: Path) -> dict[str, list[str]]:
    relations = load_relations(data_dir / "relations.txt")
    needed = {
        int(node)
        for row in rows
        for triple in row["selected_triples"]
        for node in (triple[0], triple[2])
    }
    names = resolve_entity_names(data_dir / "entities.txt", entity_names_file, needed)
    return {
        str(row["id"]): [
            f"{names.get(int(head), str(head))} -- {relations[int(relation)]} --> {names.get(int(tail), str(tail))}"
            for head, relation, tail in row["selected_triples"]
        ]
        for row in rows
    }


def evaluate_arm(
    client: OpenAI,
    model: str,
    arm: str,
    source_rows: Sequence[dict],
    selected_ids: Sequence[str],
    evidence_by_id: dict[str, list[str]],
    config: dict,
    output_path: Path,
) -> list[dict]:
    source = {str(row["id"]): row for row in source_rows}
    saved = {str(row["id"]): row for row in read_jsonl(output_path)} if output_path.exists() else {}
    rows = []
    for index, sample_id in enumerate(selected_ids, start=1):
        if sample_id in saved and not saved[sample_id].get("error"):
            rows.append(saved[sample_id])
            continue
        item = source[sample_id]
        prompt = prompt_for(arm, item["question"], evidence_by_id.get(sample_id, []))
        try:
            if arm == "self_consistency":
                predicted, raw, usage = self_consistent_answer(
                    client, model, prompt, config, int(config["self_consistency_samples"])
                )
            else:
                raw, usage = call_model(client, model, prompt, config, 0.0)
                predicted = parse_answers(raw)
            error = None
        except Exception as exc:
            predicted, raw, usage, error = [], "", {}, f"{type(exc).__name__}: {exc}"
        record = {
            "id": sample_id,
            "dataset": item.get("dataset"),
            "arm": arm,
            "model": model,
            "question": item["question"],
            "gold_answers": item["gold_answers"],
            "predicted_answers": predicted,
            "evidence_triples": len(evidence_by_id.get(sample_id, [])),
            "usage": usage,
            "error": error,
            **answer_set_metrics(predicted, item["gold_answers"]),
        }
        saved[sample_id] = record
        rows.append(record)
        write_jsonl(output_path, [saved[key] for key in selected_ids if key in saved])
        print(f"{output_path.stem} {index}/{len(selected_ids)}", flush=True)
    return rows


def summarize(rows: Sequence[dict]) -> dict:
    metrics = ("answer_precision", "answer_recall", "answer_f1", "exact_set", "alias_hit")
    usage = {
        key: sum(int(row.get("usage", {}).get(key, 0) or 0) for row in rows)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    per_question_tokens = np.asarray(
        [int(row.get("usage", {}).get("total_tokens", 0) or 0) for row in rows], dtype=np.float64
    )
    mean_tokens = float(per_question_tokens.mean())
    mean_f1 = float(np.mean([float(row["answer_f1"]) for row in rows]))
    return {
        "samples": len(rows),
        "complete_records": sum(not row.get("error") for row in rows),
        **{metric: float(np.mean([float(row[metric]) for row in rows])) for metric in metrics},
        "usage": usage,
        "tokens_per_question": {
            "mean": mean_tokens,
            "median": float(np.median(per_question_tokens)),
            "p95": float(np.quantile(per_question_tokens, 0.95)),
        },
        "answer_f1_per_1k_tokens": float(mean_f1 / (mean_tokens / 1000.0)) if mean_tokens > 0 else 0.0,
    }


def paired_bootstrap(reference: Sequence[dict], comparison: Sequence[dict], rounds: int, seed: int) -> dict:
    if [row["id"] for row in reference] != [row["id"] for row in comparison]:
        raise ValueError("paired bootstrap requires identical ordered IDs")
    rng = np.random.default_rng(seed)
    output = {}
    for metric in ("answer_f1", "exact_set", "alias_hit"):
        differences = np.asarray(
            [float(left[metric]) - float(right[metric]) for left, right in zip(reference, comparison)],
            dtype=np.float64,
        )
        draws = np.empty(rounds, dtype=np.float64)
        for index in range(rounds):
            sampled = rng.integers(0, len(differences), len(differences))
            draws[index] = differences[sampled].mean()
        output[metric] = {
            "reference_minus_comparison": float(differences.mean()),
            "question_bootstrap_ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        }
    return output


def audit(results: dict[str, Sequence[dict]], expected: int) -> dict:
    reference = None
    checks = {}
    for name, rows in results.items():
        ids = [row["id"] for row in rows]
        if len(rows) != expected or len(set(ids)) != expected:
            raise ValueError(f"{name}: incomplete or duplicate rows")
        if reference is None:
            reference = ids
        elif ids != reference:
            raise ValueError(f"{name}: ordered IDs differ")
        for row in rows:
            if row.get("error"):
                raise ValueError(f"{name}: incomplete model response for {row['id']}")
            for metric in ("answer_precision", "answer_recall", "answer_f1", "exact_set", "alias_hit"):
                value = float(row[metric])
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError(f"{name}: invalid {metric}")
        checks[name] = {"rows": len(rows), "ordered_ids": "paired", "metrics": "bounded"}
    return checks


def audit_arm(rows: Sequence[dict], expected_ids: Sequence[str], name: str) -> dict:
    ids = [str(row["id"]) for row in rows]
    if ids != list(expected_ids) or len(set(ids)) != len(expected_ids):
        raise ValueError(f"{name}: incomplete, duplicate, or unordered IDs")
    for row in rows:
        if row.get("error"):
            raise ValueError(f"{name}: incomplete model response for {row['id']}")
        if not isinstance(row.get("predicted_answers"), list):
            raise ValueError(f"{name}: predicted_answers must be a list")
        for metric in ("answer_precision", "answer_recall", "answer_f1", "exact_set", "alias_hit"):
            value = float(row[metric])
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name}: invalid {metric}")
        usage = row.get("usage", {})
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = int(usage.get(key, 0) or 0)
            if value < 0:
                raise ValueError(f"{name}: negative {key}")
    return {
        "rows": len(rows),
        "ordered_ids": "paired",
        "metrics": "bounded",
        "model_errors": 0,
        "token_counts": "nonnegative",
    }


def run(config: dict) -> Path:
    review = preflight(config, require_key=True)
    print("preflight:", json.dumps(review), flush=True)
    key = os.getenv(config["api_key_env"], "").strip()
    client = OpenAI(base_url=config["base_url"], api_key=key, timeout=float(config["timeout_seconds"]))
    output_dir = resolve(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    entity_names_file = resolve(config["entity_names"])
    all_summary = {}
    for dataset_index, (dataset, dataset_cfg) in enumerate(config["datasets"].items()):
        arms, data_dir = load_dataset_arms(dataset, dataset_cfg)
        source_rows = arms["narrow_kg"]
        selected_ids = stable_ids(
            source_rows, int(config["answer_samples_per_dataset"]), int(config["sample_seed"]) + dataset_index
        )
        source = {str(row["id"]): {**row, "dataset": dataset} for row in source_rows}
        dataset_results = {}
        arm_checks = {}
        if bool(dataset_cfg.get("run_basic_prompts", True)):
            for arm in BASIC_ARMS:
                path = output_dir / f"{dataset}__{arm}__{safe_slug(config['primary_model'])}.jsonl"
                dataset_results[arm] = evaluate_arm(
                    client, config["primary_model"], arm, list(source.values()), selected_ids, {}, config, path
                )
                arm_checks[arm] = audit_arm(dataset_results[arm], selected_ids, f"{dataset}.{arm}")
                (output_dir / f"{path.stem}_audit.json").write_text(
                    json.dumps(arm_checks[arm], indent=2) + "\n", encoding="utf-8"
                )
                print(f"post-arm audit {dataset}.{arm}: passed", flush=True)
        for arm, method_rows in arms.items():
            lookup = evidence_lookup(method_rows, data_dir, entity_names_file)
            path = output_dir / f"{dataset}__{arm}__{safe_slug(config['primary_model'])}.jsonl"
            dataset_results[arm] = evaluate_arm(
                client, config["primary_model"], arm, list(source.values()), selected_ids, lookup, config, path
            )
            arm_checks[arm] = audit_arm(dataset_results[arm], selected_ids, f"{dataset}.{arm}")
            (output_dir / f"{path.stem}_audit.json").write_text(
                json.dumps(arm_checks[arm], indent=2) + "\n", encoding="utf-8"
            )
            print(f"post-arm audit {dataset}.{arm}: passed", flush=True)
        for model in config["model_ablation"]:
            if model == config["primary_model"]:
                continue
            lookup = evidence_lookup(arms["narrow_kg"], data_dir, entity_names_file)
            name = f"narrow_kg@{model}"
            path = output_dir / f"{dataset}__narrow_kg__{safe_slug(model)}.jsonl"
            dataset_results[name] = evaluate_arm(
                client, model, "narrow_kg", list(source.values()), selected_ids, lookup, config, path
            )
            arm_checks[name] = audit_arm(dataset_results[name], selected_ids, f"{dataset}.{name}")
            (output_dir / f"{path.stem}_audit.json").write_text(
                json.dumps(arm_checks[name], indent=2) + "\n", encoding="utf-8"
            )
            print(f"post-arm audit {dataset}.{name}: passed", flush=True)
        checks = audit(dataset_results, len(selected_ids))
        reference = dataset_results["narrow_kg"]
        paired = {
            name: paired_bootstrap(
                reference,
                rows,
                int(config.get("bootstrap_rounds", 10000)),
                int(config["sample_seed"]) + dataset_index * 100 + index,
            )
            for index, (name, rows) in enumerate(dataset_results.items())
            if name != "narrow_kg"
        }
        all_summary[dataset] = {
            "sample_ids_sha256": hashlib.sha256("\n".join(selected_ids).encode("utf-8")).hexdigest(),
            "results": {name: summarize(rows) for name, rows in dataset_results.items()},
            "paired_narrow_minus_comparison": paired,
            "audit": checks,
            "arm_audits": arm_checks,
        }
        (output_dir / f"{dataset}_post_run_audit.json").write_text(json.dumps(checks, indent=2) + "\n")
        print(f"post-run audit {dataset}: passed", flush=True)
    result_path = output_dir / "generation_results.json"
    result_path.write_text(json.dumps(all_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "resolved_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    artifact_paths = sorted(output_dir.glob("*.jsonl"))
    artifact_paths.extend(sorted(output_dir.glob("*_audit.json")))
    artifact_paths.append(result_path)
    artifact_paths.append(output_dir / "resolved_config.json")
    manifest = {
        "files": {
            path.relative_to(output_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in artifact_paths
        }
    }
    (output_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "config.generation.json")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.resolve().read_text(encoding="utf-8"))
    if args.preflight_only:
        print(json.dumps(preflight(config, require_key=False), indent=2))
        return
    print(run(config))


if __name__ == "__main__":
    main()
