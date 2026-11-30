<div align="center">

# NARROW-KG

### Necessity-Aware Evidence Selection for Knowledge Graph Question Answering

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Journal](https://img.shields.io/badge/Journal-KAIS_(Under_Review)-0055A4?style=flat-square)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F?style=flat-square)](LICENSE)

*Official implementation of **NARROW-KG**, a necessity-aware graph retrieval framework for budgeted Knowledge Graph Question Answering (KGQA).*

[Overview](#overview) · [Method](#method) · [Main Results](#main-results) · [Quick Start](#quick-start) · [Repository Structure](#repository-structure) · [Documentation](#documentation) · [Citation](#citation)

</div>

---

## Highlights

- **Strict Budget Compliance & Connector Reuse**: Strictly enforces a unique-fact cap $|E(S)| \le B$ (`B = 24`), preserving complete topic-rooted reasoning chains while charging shared prefix triples only once.
- **Controlled Retrieval Gains**: Achieves **67.54% AE / 52.59% WC** on WebQSP and **42.45% AE / 28.86% WC** on CWQ, surpassing a matched binary-path GNN control by **+5.98 pp AE** and **+9.61 pp WC** on WebQSP (Holm-adjusted $p < 0.001$) and outperforming GNN-RAG and SubgraphRAG under the same budget.
- **Strong End-to-End QA**: Ranks **1st in 5 of 6** LLM backbone × dataset evaluations (GPT-3.5, Claude-3-haiku, GPT-4), reaching **91.89%** on WebQSP and **78.11%** on CWQ with GPT-4.
- **Encoder-Agnostic Supervision**: Graded necessity targets transfer seamlessly from lightweight 64-d signed hashing to frozen pretrained sentence embeddings (`BAAI/bge-small-en-v1.5`), lifting WebQSP AE to **69.60%** and WC to **55.46%**.
- **Zero-Download Verification**: Includes an offline synthetic CPU smoke test (`python scripts/smoke_test.py`) that validates targets, gradients, calibration, decoding, and budget constraints in seconds.

---

## Overview

Single-pass graph retrievers ground LLMs with compact relational evidence without iterative LLM graph traversal. However, under tight unique-fact budgets ($B = 24$), conventional neural retrievers suffer from two structural mismatches:

1. **Supervision Mismatch** — Binary path reachability labels treat indispensable shared connectors and optional multi-hop detours equally, diluting gradient signals as contextual graphs grow.
2. **Selection Mismatch** — Independent edge or path ranking ignores already admitted triples, breaking multi-hop connectivity and wasting fact budget on non-overlapping routes.

<div align="center">
  <img src="assets/fig1.svg" width="92%" alt="Supervision and Selection Mismatches in Budgeted Graph Retrieval"/>
  <p><sub><b>Figure 1.</b> Supervision and selection mismatches under a strict unique-fact budget. Graded necessity targets and set-aware path admission prioritize reusable connectors to expose complementary answers within the same fact cap.</sub></p>
</div>

**NARROW-KG** resolves both mismatches by deriving continuous edge necessity targets from bounded answer-conditioned path distributions, training a local–global graph neural retriever with a coverage auxiliary loss, refining scores through perturbation-calibrated semantic anchoring, and assembling complete topic-rooted paths via set-aware admission.

---

## Method

<div align="center">
  <img src="assets/fig2.svg" width="95%" alt="NARROW-KG Architecture"/>
  <p><sub><b>Figure 2.</b> Architecture of NARROW-KG, coupling offline answer-conditioned necessity estimation (training layer) with development-calibrated fusion, semantic anchoring, and set-aware budgeted decoding (retrieval layer).</sub></p>
</div>

### Core Components

| Component | Mechanism | Controlled Ablation Impact (WebQSP, $B=24$) |
| :--- | :--- | :--- |
| **Graded Necessity Supervision** | Offline bounded witness enumeration ($H=3, K=32$) induces answer-conditioned path posteriors $\pi(p \mid a)$ and continuous targets $\widetilde{y}_e = \eta\, m_e / m_{\max} + (1-\eta)c_e$ with bounded total mass $\sum_e m_e \le H$. | **+4.17 pp AE** over binary targets with fixed architecture (95% CI `[1.68, 6.72]`), nearly 3× lower run-to-run std (`0.73` vs `2.06`) |
| **Local–Global Retriever + Coverage Loss** | Dual-branch local MLP + 2-layer bidirectional message-passing GNN trained with weighted BCE on $\widetilde{y}_e$, pairwise margin ranking, and a global binary witness-union coverage auxiliary. | **+4.87 pp AE**, **+4.49 pp WC** over removing $\mathcal{L}_{\text{cov}}$ (`λ_cov = 0`) |
| **Semantic Anchoring** | Multiplicative query–relation directional prior $\widehat{s}_e = s_e(\alpha)[(1-\tau) + \tau a_e]$ calibrated jointly on clean and distractor-promoted development utility. | **+3.46 pp AE**, **+6.66 pp WC** over disabling anchoring (`τ = 0`) |
| **Set-Aware Path Admission** | Greedy structured decoder over topic-rooted beam candidates enforcing $|E(S)| \le B$, unbroken topic-to-answer chains, and single-charge shared connector reuse. | Packs **29.63 paths into 23.31 facts** (WebQSP) and **28.95 paths into 22.37 facts** (CWQ) |

---

## Main Results

### 1. End-to-End Question Answering (Answer-Hit, %, $B=24$)

| Method | Category | GPT-3.5 (WebQSP) | GPT-3.5 (CWQ) | Claude-3-haiku (WebQSP) | Claude-3-haiku (CWQ) | GPT-4 (WebQSP) | GPT-4 (CWQ) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct Answer | Prompting | 61.72 | 36.22 | 73.57 | 32.85 | 63.64 | 38.46 |
| Chain-of-Thought | Prompting | 62.09 | 38.01 | 76.39 | 35.97 | 63.58 | 38.54 |
| Consistency Voting | Prompting | 60.46 | 46.81 | 70.16 | 43.50 | 61.32 | 47.75 |
| Similarity Retrieval | Retrieval | 46.55 | 32.54 | 29.24 | 20.14 | 48.53 | 32.00 |
| ReKnoS | LLM-Planning | 80.84 | 58.06 | 80.59 | 62.25 | 83.65 | 65.90 |
| MobileKGQA | On-Device | 78.69 | 53.75 | 80.54 | 58.51 | 82.73 | 62.87 |
| VoG (Local Repro.) | LLM-Verify | 84.14 | 69.81 | 84.98 | 73.01 | 87.80 | 76.92 |
| PARoG (Local Repro.) | LLM-Planning | <u>87.74</u> | <u>71.40</u> | <u>90.17</u> | <u>73.27</u> | 90.11 | **79.38** |
| GGR | GNN-Retriever | 83.15 | 62.79 | 89.93 | 65.14 | <u>91.21</u> | 69.70 |
| GNN-RAG ($B=24$) | GNN-Retriever | 84.80 | 62.19 | 86.94 | 65.14 | 87.97 | 67.01 |
| SubgraphRAG ($B=24$) | MLP-Retriever | 80.89 | 51.35 | 84.08 | 56.19 | 87.12 | 62.31 |
| **NARROW-KG (Ours, $B=24$)** | **GNN-Retriever** | **89.02** | **72.61** | **90.66** | **74.43** | **91.89** | <u>78.11</u> |

<sub><b>Bold</b> and <u>underlined</u> values denote the best and second-best results in each column, respectively. Controlled learned retrievers are trained strictly per dataset and capped at $B=24$ unique triples.</sub>

### 2. Controlled Budgeted Retrieval ($B=24$)

| Dataset | Method | AE ($\uparrow$) | AR ($\uparrow$) | WER ($\uparrow$) | WC ($\uparrow$) | Edges ($\le 24$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **WebQSP** | Triangle-support (Best Probe) | 44.57 | 33.23 | 9.98 | 33.33 | 23.56 |
| **WebQSP** | Binary-path GNN (Control) | 61.56 | 48.93 | 15.50 | 42.98 | 22.69 |
| **WebQSP** | GNN-RAG ($B=24$) | <u>64.04</u> | <u>50.03</u> | <u>16.42</u> | <u>44.60</u> | 22.17 |
| **WebQSP** | SubgraphRAG ($B=24$) | 59.37 | 45.36 | 14.00 | 39.38 | 23.62 |
| **WebQSP** | **NARROW-KG (Ours)** | **67.54** | **55.39** | **17.90** | **52.59** | 23.31 |
| **CWQ** | Triangle-support (Best Probe) | 25.60 | 21.56 | 7.98 | 16.88 | 22.87 |
| **CWQ** | Binary-path GNN (Control) | 38.66 | 33.44 | 11.98 | 22.46 | 21.47 |
| **CWQ** | GNN-RAG ($B=24$) | <u>38.77</u> | <u>34.73</u> | <u>12.58</u> | <u>24.81</u> | 20.45 |
| **CWQ** | SubgraphRAG ($B=24$) | 34.95 | 30.09 | 10.44 | 20.67 | 23.74 |
| **CWQ** | **NARROW-KG (Ours)** | **42.45** | **38.63** | **14.02** | **28.86** | 22.37 |

### 3. Generalization Across Text Encoders (WebQSP, $B=24$)

| Text Encoder Backbone | Supervision Objective | AE ($\uparrow$) | AR ($\uparrow$) | WER ($\uparrow$) | WC ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 64-d Signed Hashing (Original) | Binary Targets (Same Arch) | 63.37 | 51.07 | 16.58 | 52.90 |
| 64-d Signed Hashing (Original) | Necessity Targets (Ours) | 67.54 | 55.39 | 17.90 | 52.59 |
| Pretrained (`BAAI/bge-small-en-v1.5`) | Binary Targets (Same Arch) | 65.69 | 52.49 | 16.84 | 53.81 |
| Pretrained (`BAAI/bge-small-en-v1.5`) | **Necessity Targets (Ours)** | **69.60** | **57.01** | **18.53** | **55.46** |

<details>
<summary><b>Default Hyperparameters (Click to expand)</b></summary>

| Parameter | Value | Description |
| :--- | :---: | :--- |
| $H, K$ | `3, 32` | Max witness hop horizon & max simple paths per answer |
| $\eta$ | `0.7` | Balance between path participation $m_e$ and bridge support $c_e$ |
| $(\lambda_\ell, \lambda_s, \lambda_d)$ | `(0.45, 1.0, 0.25)` | Path utility weights (length, alignment, forward direction) |
| $d, L, \text{dropout}$ | `64, 2, 0.1` | Hidden dimension, bidirectional GNN layers, dropout |
| $\lambda_{\text{rank}}, \lambda_{\text{cov}}$ | `0.15, 0.25` | Pairwise margin ranking and global coverage auxiliary weights |
| Optimizer | `AdamW` | `lr=1e-3`, `weight_decay=1e-4`, grad accum `8`, grad clip `1.0` |
| $b, c, B^\star$ | `12, 12, 24` | Beam width, per-state fan-out, shared unique-fact budget cap |

</details>

---

## Quick Start

### 1. Environment Setup

Tested on **Python 3.11**, **PyTorch 2.7.1**, and **CUDA 12.8** (NVIDIA RTX 5080).

```bash
git clone https://github.com/darkshowstars/NARROW-KG.git
cd NARROW-KG

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
# Editable package install is also supported:
# python -m pip install -e .
```

> **CUDA note**: Install the matching PyTorch 2.7.1 CUDA build from [pytorch.org](https://pytorch.org/) for your GPU before installing the remaining dependencies.

### 2. Offline CPU Smoke Test (No Data or API Key Required)

Verify the full pipeline (path targets, bidirectional GNN gradients, calibration, semantic anchoring, budget enforcement, and heuristic probes) on the bundled synthetic fixture under `examples/toy_data/`:

```bash
python scripts/smoke_test.py
```

Expected output: `SMOKE TEST PASSED: CPU, synthetic data, no external API calls.`

### 3. Prepare Benchmark Contextual Graphs

NARROW-KG consumes pre-extracted GNN-RAG-compatible contextual graphs. Place the five required files (`train.json`, `dev.json`, `test.json`, `entities.txt`, `relations.txt`) for each benchmark under:

```text
scripts/data/webqsp/   # 2,848 train / 250 dev / 1,639 test
scripts/data/CWQ/      # 2,000 train / 500 dev / 3,531 test (case-sensitive on Linux)
```

See [docs/DATA.md](docs/DATA.md) for download links, JSONL schema details, and optional entity-name maps.

### 4. Train & Evaluate NARROW-KG ($B = 24$)

Run preflight validation first, then train and evaluate from scratch on WebQSP (5 seeds) or CWQ (3 seeds):

```bash
# WebQSP (5 seeds, B=24)
python experiments/narrow_kg_extended/run_retrieval_suite.py \
  --config experiments/narrow_kg_extended/config.webqsp.train.json \
  --preflight-only
python experiments/narrow_kg_extended/run_retrieval_suite.py \
  --config experiments/narrow_kg_extended/config.webqsp.train.json \
  --device cuda

# CWQ (3 seeds, B=24)
python experiments/narrow_kg_extended/run_retrieval_suite.py \
  --config experiments/narrow_kg_extended/config.cwq.train.json \
  --preflight-only
python experiments/narrow_kg_extended/run_retrieval_suite.py \
  --config experiments/narrow_kg_extended/config.cwq.train.json \
  --device cuda
```

### 5. Matched Control, Ablations & Optional Answer Generation

- **Matched Binary-Path Control & Pilot Suite**: See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for `run_paper_suite.py`, `run_revision_ablations.py`, `run_additional_analysis.py`, and report exporters.
- **Optional LLM Answer Generation**: Copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, configure `experiments/narrow_kg_extended/config.generation.json`, and run:

```bash
python experiments/narrow_kg_extended/run_generation_suite.py \
  --config experiments/narrow_kg_extended/config.generation.json \
  --preflight-only
```

---

## Repository Structure

```text
NARROW-KG/
├── assets/
│   ├── fig1.svg                          # Supervision & selection mismatches diagram
│   └── fig2.svg                          # NARROW-KG training & retrieval architecture
├── docs/
│   ├── DATA.md                           # Dataset download, directory layout & JSONL schema
│   └── EXPERIMENTS.md                    # Full training, matched-control, ablation & export commands
├── examples/
│   └── toy_data/                         # Tiny synthetic fixture for offline CPU smoke testing
├── experiments/
│   ├── narrow_kg_webqsp/
│   │   ├── narrow_webqsp/                # Core package: features, paths, models, training, evaluation, validation
│   │   ├── config*.json                  # Pilot & paper-suite configurations
│   │   ├── run_experiment.py             # Single-run pilot & binary-path control
│   │   ├── run_paper_suite.py            # Multi-seed suite & objective ablations
│   │   └── export_paper_results.py       # Summary exporter
│   └── narrow_kg_extended/
│       ├── config.webqsp.train.json      # Train WebQSP NARROW-KG from scratch (5 seeds, B=24)
│       ├── config.cwq.train.json         # Train CWQ NARROW-KG from scratch (3 seeds, B=24)
│       ├── config.*.json                 # Evaluation, smoke, toy, and generation configs
│       ├── run_retrieval_suite.py        # Main budgeted retrieval, calibration & robustness runner
│       ├── controlled_baselines.py       # Four deterministic mechanism-level heuristic probes
│       ├── run_revision_ablations.py     # Objective & same-architecture binary-target ablations
│       ├── run_budget_selection.py       # Fact budget sweep (B = 4..64)
│       ├── run_additional_analysis.py    # Paired significance, strata & error decomposition
│       ├── run_generation_suite.py       # Optional OpenRouter LLM answer-generation runner
│       └── export_*.py / analyze_revision.py
├── scripts/
│   ├── smoke_test.py                     # Offline CPU end-to-end verification script
│   └── data/                             # User-supplied WebQSP & CWQ contextual graphs (gitignored)
├── .env.example                          # Environment variable template for optional LLM calls
├── .gitignore
├── .python-version                       # Python 3.11
├── ACKNOWLEDGMENTS.md                    # Upstream data format & baseline acknowledgments
├── CITATION.cff                          # Machine-readable citation metadata
├── LICENSE                               # MIT License
├── pyproject.toml                        # Package & dependency specification
├── requirements.txt                      # Pinned core dependencies
└── README.md
```

> **Scope Note**: This repository distributes the standalone signed-hashing **NARROW-KG** implementation, matched binary-path GNN control, deterministic mechanism-level heuristic probes (`controlled_baselines.py`), ablation/robustness/budget analysis scripts, and an optional OpenRouter answer-generation runner. Preprocessed Freebase contextual graphs, trained checkpoints, and third-party baseline repositories (GNN-RAG, SubgraphRAG, VoG, PARoG) are not redistributed here; please obtain them from their respective upstream sources.

---

## Documentation

- [docs/DATA.md](docs/DATA.md) — Contextual-graph schema, download pointers, and entity-name maps
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — Detailed commands for fresh training, matched-control runs, ablations, diagnostics, and answer generation
- [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) — Attribution for GNN-RAG data format, GGR research context, and upstream libraries

---

## Citation

If you find **NARROW-KG** useful in your research, please consider citing our paper (also available via [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{luo2026narrowkg,
  author  = {Ming Luo and Yuan Tian and Jingwei Tian and Bo Wu},
  title   = {{NARROW-KG}: Necessity-Aware Evidence Selection for Knowledge Graph Question Answering},
  journal = {Knowledge and Information Systems},
  year    = {2026},
  note    = {Under review}
}
```

---

## Contact & License

- **Corresponding Author**: Bo Wu (`19940004@swatmb.cn`)
- **License**: Released under the [MIT License](LICENSE). Upstream datasets and dependencies remain governed by their respective licenses.
