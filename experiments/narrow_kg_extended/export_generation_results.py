"""Export audited answer-generation results as an IEEE-ready LaTeX section."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DEFAULT_OUTPUT = HERE / "outputs" / "generation_b24"
DEFAULT_TARGET = (
    PROJECT / "outputs" / "reports" / "sections" / "generated_generation_results.tex"
)


WEB_ORDER = [
    ("io_prompt", "IO prompt"),
    ("cot_prompt", "CoT prompt"),
    ("self_consistency", "Self-consistency"),
    ("parog_adapter", "Relation-plan ranking"),
    ("mobilekgqa_adapter", "Binary-hash ranking"),
    ("toporag_adapter", "Triangle-support ranking"),
    ("vog_adapter", "Semantic-bottleneck reranking"),
    ("binarypath_gnn", r"\baseline{}"),
    ("narrow_kg", r"\method{}"),
]
BUDGET_ORDER = [
    ("narrow_b12", r"$B=12$"),
    ("narrow_kg", r"$B=24$ (selected)"),
    ("narrow_b32", r"$B=32$"),
]
MODELS = [
    ("meta/muse-spark-1.3-contributor", "Muse Spark 1.3 Contributor"),
    ("openai/gpt-5-nano", "GPT-5 Nano"),
    ("anthropic/claude-3-haiku", "Claude 3 Haiku"),
]
ANSWER_METRICS = ("answer_precision", "answer_recall", "answer_f1", "exact_set", "alias_hit")


def check_manifest(output: Path) -> None:
    manifest_path = output / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["files"].items():
        path = output / relative
        if not path.is_file():
            raise FileNotFoundError(f"generation artifact missing: {relative}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"generation artifact hash mismatch: {relative}")


def result_for(data: dict, dataset: str, method: str, model: str | None = None) -> dict:
    key = method if model is None or model == MODELS[0][0] else f"{method}@{model}"
    result = data[dataset]["results"][key]
    if result["samples"] != result["complete_records"]:
        raise ValueError(f"incomplete result: {dataset}.{key}")
    for metric in ANSWER_METRICS:
        value = float(result[metric])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"invalid metric: {dataset}.{key}.{metric}")
    token_mean = float(result["tokens_per_question"]["mean"])
    score_efficiency = float(result["answer_f1_per_1k_tokens"])
    if not math.isfinite(token_mean) or token_mean < 0:
        raise ValueError(f"invalid token mean: {dataset}.{key}")
    if not math.isfinite(score_efficiency) or score_efficiency < 0:
        raise ValueError(f"invalid answer efficiency: {dataset}.{key}")
    return result


def pct(value: float) -> str:
    return f"{100.0 * float(value):.2f}"


def signed_pct(value: float) -> str:
    return f"{100.0 * float(value):+.2f}"


def tokens_per_question(result: dict) -> str:
    return f"{float(result['tokens_per_question']['mean']):.1f}"


def efficiency(result: dict) -> str:
    return f"{float(result['answer_f1_per_1k_tokens']):.2f}"


def bold(value: str, active: bool) -> str:
    return rf"\textbf{{{value}}}" if active else value


def metric_row(
    label: str, result: dict, best_f1: float | None = None, best_em: float | None = None
) -> str:
    f1 = pct(result["answer_f1"])
    em = pct(result["exact_set"])
    if best_f1 is not None:
        f1 = bold(f1, math.isclose(float(result["answer_f1"]), best_f1))
    if best_em is not None:
        em = bold(em, math.isclose(float(result["exact_set"]), best_em))
    return (
        f"{label} & {pct(result['answer_precision'])} & {pct(result['answer_recall'])} & {f1} & "
        f"{em} & {pct(result['alias_hit'])} & {tokens_per_question(result)} & {efficiency(result)}\\\\"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    output = args.output.resolve()
    target = args.target.resolve()
    results_path = output / "generation_results.json"
    manifest_path = output / "artifact_manifest.json"
    if not results_path.exists() or not manifest_path.exists():
        raise FileNotFoundError("run_generation_suite.py before exporting generation tables")
    check_manifest(output)
    data = json.loads(results_path.read_text(encoding="utf-8"))

    web = [(key, label, result_for(data, "webqsp", key)) for key, label in WEB_ORDER]
    best_f1 = max(float(row[2]["answer_f1"]) for row in web)
    best_em = max(float(row[2]["exact_set"]) for row in web)
    lines = [
        r"\subsection{End-to-End Answer Quality and Model Transfer}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{End-to-end answers on the same 100 WebQSP questions. P, R, F1, EM, and AH denote answer-set precision, recall, F1, exact match, and alias hit. Tok./Q counts prompt and completion tokens; F1/1K is answer F1 per 1,000 tokens. Self-consistency includes all sampled traces.}",
        r"\label{tab:generation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Method & P & R & F1 & EM & AH & Tok./Q & F1/1K\\",
        r"\midrule",
    ]
    for key, label, result in web:
        lines.append(metric_row(label, result, best_f1, best_em))
        if key == "self_consistency":
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    ours = result_for(data, "webqsp", "narrow_kg")
    binary = result_for(data, "webqsp", "binarypath_gnn")
    paired = data["webqsp"]["paired_narrow_minus_comparison"]["binarypath_gnn"]
    f1_pair = paired["answer_f1"]
    em_pair = paired["exact_set"]
    lines.append(
        "Table~\\ref{tab:generation} answers the end-to-end part of RQ1. "
        f"With a fixed answer model, \\method{{}} reaches {pct(ours['answer_f1'])}\\% F1 and "
        f"{pct(ours['exact_set'])}\\% exact match, compared with {pct(binary['answer_f1'])}\\% and "
        f"{pct(binary['exact_set'])}\\% for the matched graph baseline. "
        f"The paired F1 difference is {signed_pct(f1_pair['reference_minus_comparison'])} points "
        f"(95\\% question-bootstrap CI [{signed_pct(f1_pair['question_bootstrap_ci95'][0])}, "
        f"{signed_pct(f1_pair['question_bootstrap_ci95'][1])}]); the exact-match difference is "
        f"{signed_pct(em_pair['reference_minus_comparison'])} points "
        f"([{signed_pct(em_pair['question_bootstrap_ci95'][0])}, "
        f"{signed_pct(em_pair['question_bootstrap_ci95'][1])}]). "
        "The token columns report the complete inference footprint rather than the number of successful calls."
    )

    budgets = [(key, label, result_for(data, "webqsp", key)) for key, label in BUDGET_ORDER]
    lines.extend([
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{End-to-end budget sensitivity with fixed WebQSP questions, retriever checkpoints, and answer model. The 24-edge cap is selected on development retrieval utility before answer generation.}",
        r"\label{tab:generation-budget}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Budget & P & R & F1 & EM & AH & Tok./Q & F1/1K\\",
        r"\midrule",
    ])
    for _, label, result in budgets:
        lines.append(metric_row(label, result))
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    b12, b24, b32 = (row[2] for row in budgets)
    lines.append(
        "Table~\\ref{tab:generation-budget} tests whether the retrieval plateau carries to final answers. "
        f"Moving from 12 to 24 edges changes F1 by {signed_pct(b24['answer_f1'] - b12['answer_f1'])} points "
        f"and tokens per question by {float(b24['tokens_per_question']['mean']) - float(b12['tokens_per_question']['mean']):+.1f}. "
        f"Moving from 24 to 32 edges changes F1 by {signed_pct(b32['answer_f1'] - b24['answer_f1'])} points "
        f"and tokens per question by {float(b32['tokens_per_question']['mean']) - float(b24['tokens_per_question']['mean']):+.1f}."
    )

    model_rows = []
    for dataset in ("webqsp", "cwq"):
        for model, label in MODELS:
            model_rows.append((dataset, model, label, result_for(data, dataset, "narrow_kg", model)))
    lines.extend([
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-dataset answer-model ablation using only \method{} evidence. Every row uses the same 100 fixed questions per dataset. Metrics and token accounting follow Table~\ref{tab:generation}.}",
        r"\label{tab:model-ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.3pt}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Dataset & Answer model & P & R & F1 & EM & AH & Tok./Q & F1/1K\\",
        r"\midrule",
    ])
    for index, (dataset, _, label, result) in enumerate(model_rows):
        if index == len(MODELS):
            lines.append(r"\midrule")
        lines.append(metric_row(f"{dataset.upper()} & {label}", result))
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    best_web = max(
        (row for row in model_rows if row[0] == "webqsp"), key=lambda row: row[3]["answer_f1"]
    )
    best_cwq = max(
        (row for row in model_rows if row[0] == "cwq"), key=lambda row: row[3]["answer_f1"]
    )
    lines.append(
        "Table~\\ref{tab:model-ablation} completes RQ5 by changing only the downstream answer model. "
        f"{best_web[2]} gives the highest WebQSP F1 ({pct(best_web[3]['answer_f1'])}\\%), and "
        f"{best_cwq[2]} gives the highest CWQ F1 ({pct(best_cwq[3]['answer_f1'])}\\%). "
        "Reporting all five answer metrics prevents a gain in one matching criterion from being mistaken for "
        "a uniform improvement, while Tok./Q and F1/1K expose the quality--cost tradeoff."
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(target)


if __name__ == "__main__":
    main()
