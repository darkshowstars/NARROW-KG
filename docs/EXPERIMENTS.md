# Experiment entry points

Run commands from the repository root after installing dependencies. All dataset paths in the retained JSON configurations are resolved relative to their experiment script folder. Use `--device cpu` for a small check; full graph experiments can be expensive.

## Current signed-hashing retriever

The recommended entry point is `experiments/narrow_kg_extended/run_retrieval_suite.py`.

| Configuration | Purpose | Checkpoint prerequisite |
|---|---|---|
| `config.webqsp.train.json` | Train the no-floor, 24-fact WebQSP retriever, five seeds | None |
| `config.cwq.train.json` | Train the no-floor, 24-fact CWQ retriever, three seeds | None |
| `config.webqsp.final.json` | Re-evaluate historical WebQSP checkpoints and matched control | Historical pilot-suite checkpoints |
| `config.cwq.final.json` | Re-evaluate historical CWQ checkpoints | `outputs/cwq/seed_*/narrow_kg.pt` |
| `config.smoke.json` | Small benchmark-data experiment | Benchmark files, but no pretrained checkpoint |
| `config.toy.json` | Bundled synthetic CPU check | None |

The new `.train.json` files retain the final model/training/budget hyperparameters, remove external checkpoint references and use fresh output directories. Without `ggr_checkpoint_pattern`, this runner does not produce matched binary-path GNN results. It still includes the configured heuristic probes on WebQSP. This is the NARROW-KG training workflow, not a replacement for the full historical matched-control workflow.

## Historical matched-control workflow

```bash
python experiments/narrow_kg_webqsp/run_paper_suite.py --config experiments/narrow_kg_webqsp/config.paper.json --device cuda
python experiments/narrow_kg_extended/run_retrieval_suite.py --config experiments/narrow_kg_extended/config.webqsp.final.json --device cuda
python experiments/narrow_kg_extended/run_additional_analysis.py --config experiments/narrow_kg_extended/config.webqsp.final.json --device cuda
```

The original pilot suite includes training both the global-only binary-path control and the dual-branch model, plus retrained ablations including `no_positive_floor`. Its main historical budget is 12; the extended final runner uses the no-floor checkpoints and evaluates the 24-fact protocol. Do not report the pilot configuration as if it were the final configuration.

For historical CWQ checkpoint generation, first run `config.cwq.json`, then evaluate `config.cwq.final.json` with the same retrieval runner. The final training shortcut `config.cwq.train.json` instead writes fresh runs to a separate directory.

## Objective ablations and diagnostics

```bash
python experiments/narrow_kg_extended/run_revision_ablations.py
python experiments/narrow_kg_extended/run_revision_binary_control.py
```

These two retained scripts are CUDA-only and use the WebQSP final configuration. The binary-control script selects a same-architecture binary-target ablation. `run_training_ablations.py` evaluates ablation checkpoints created by the pilot suite; it does not train missing weights. `run_budget_selection.py` likewise expects the configured historical checkpoints and calibration files. Inspect each runner's preflight before using it where provided.

After the required result files have been generated, the retained exporters can write LaTeX numbers and plots under `outputs/reports/`, independently of any manuscript directory:

```bash
python experiments/narrow_kg_webqsp/export_paper_results.py
python experiments/narrow_kg_extended/export_paper_results.py
python experiments/narrow_kg_extended/analyze_revision.py
```

`analyze_revision.py` requires the original paired WebQSP/CWQ run files, trained objective ablations and inference-only ablations under its documented output directories. These result records are not included in the code snapshot.

## Optional answer generation

`run_generation_suite.py` is the retained legacy API runner. Configure `experiments/narrow_kg_extended/config.generation.json` with accessible model IDs, the intended sample size and the correct entity-name map. It reads existing retrieval outputs, so generate those prerequisite files first. Its historical default is **100 questions per dataset** and its models differ from the later manuscript's three-backbone table.

```bash
python experiments/narrow_kg_extended/run_generation_suite.py --config experiments/narrow_kg_extended/config.generation.json --preflight-only
# Set OPENROUTER_API_KEY in this process, using your preferred secret manager.
python experiments/narrow_kg_extended/run_generation_suite.py --config experiments/narrow_kg_extended/config.generation.json
python experiments/narrow_kg_extended/export_generation_results.py
```

The preflight does not call the API. Starting the actual generation command makes external model requests. No credential is included in this release.

## Interpretation

Retriever `answer_hit` is answer exposure (AE), not downstream generated-answer accuracy. `proof_complete` is witness completion (WC). The heuristic adapter names in source are historical names for relation-plan ranking, binary hashing, triangle support and semantic-bottleneck reranking. They must not be presented as official external method reproductions.
