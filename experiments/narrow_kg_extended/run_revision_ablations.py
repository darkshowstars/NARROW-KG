"""Clean objective ablations against the final no-floor model; isolated outputs."""
from __future__ import annotations
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from run_retrieval_suite import (
    HERE, load_config, prepare_split, calibrate, probability_cache, candidate_paths,
    semantic_anchor_probabilities, _select, row_for, write_jsonl, audit_rows, aggregate,
)
from narrow_webqsp.data import load_relations
from narrow_webqsp.features import relation_matrix
from narrow_webqsp.training import seed_everything, train_one
from narrow_webqsp.paths import GoldTargets

OUT = HERE / 'outputs' / 'review_revision'
VARIANTS = ('uniform_posterior', 'no_counterfactual', 'no_coverage_auxiliary')

def retarget(graph, variant):
    old = graph.targets
    mass = old.path_mass.copy()
    if variant == 'uniform_posterior':
        mass[:] = 0
        by_answer = {}
        for path in old.paths:
            by_answer.setdefault(path.nodes[-1], []).append(path)
        for paths in by_answer.values():
            for path in paths:
                mass[list(path.edge_indices)] += 1 / (len(by_answer) * len(paths))
    eta = 1.0 if variant == 'no_counterfactual' else 0.7
    normalized = mass / mass.max() if mass.max() > 0 else mass
    target = eta * normalized + (1 - eta) * old.counterfactual
    if variant == 'binary_supervision':
        target = old.binary.copy()
    assert np.isfinite(target).all() and target.min() >= 0 and target.max() <= 1.000001
    assert np.array_equal(target > 0, old.necessity > 0), 'positive support changed'
    targets = GoldTargets(old.binary, target.astype(np.float32), mass, old.counterfactual, old.paths, old.reachable_answers)
    return replace(graph, targets=targets)

def main():
    config = load_config(HERE / 'config.webqsp.final.json')
    assert config['training']['positive_floor'] == 0
    assert config['training']['eta_path'] == 0.7
    assert config['retrieval']['edge_budget'] == 24
    assert torch.cuda.is_available()
    device = torch.device('cuda')
    relations = load_relations((HERE / config['data']['data_dir']).resolve() / 'relations.txt')
    features = relation_matrix(relations, config['model']['text_dim'])
    prepared, prep = {}, {}
    for split in ('train', 'dev', 'test'):
        prepared[split], prep[split] = prepare_split(split, config, features)
    usable = [g for g in prepared['train'] if g.targets.reachable_answers]
    print('Reviewed preflight: final no-floor target, common positive support, dev-only selection; prepared', prep, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    all_runs = {v: [] for v in VARIANTS}
    for variant in VARIANTS:
        train_graphs = [retarget(g, variant) for g in usable]
        dev_graphs = [retarget(g, variant) for g in prepared['dev']]
        for seed in config['seeds']:
            run_dir = OUT / variant / f'seed_{seed}'
            run_dir.mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(config)
            cfg['seed'] = seed
            if variant == 'no_coverage_auxiliary':
                cfg['training']['coverage_aux_weight'] = 0.0
            cfg['training']['eta_path'] = 1.0 if variant == 'no_counterfactual' else 0.7
            cfg['revision_variant'] = variant
            (run_dir / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
            result = run_dir / 'retrieval.jsonl'
            if not result.exists():
                if not (run_dir / 'narrow_kg.pt').exists():
                    seed_everything(seed)
                    print('Train', variant, 'run', config['seeds'].index(seed)+1, flush=True)
                    train_one('narrow_kg', train_graphs, dev_graphs, features, cfg, run_dir, device)
                tuning = calibrate(run_dir / 'narrow_kg.pt', prepared['dev'], features, cfg, device)
                (run_dir / 'calibration.json').write_text(json.dumps(tuning, indent=2), encoding='utf-8')
                chosen = tuning['selected']
                alpha = chosen['alpha_global']
                cache = probability_cache(run_dir / 'narrow_kg.pt', prepared['test'], features, cfg, device, [alpha])[alpha]
                rows = []
                for graph, probability in cache:
                    scores = semantic_anchor_probabilities(graph, probability, chosen['semantic_anchor'])
                    selected, paths = _select(candidate_paths(graph, scores, cfg), cfg, chosen)
                    rows.append(row_for(graph, selected, paths, variant))
                write_jsonl(result, rows)
            rows = [json.loads(line) for line in result.open(encoding='utf-8')]
            assert [r['id'] for r in rows] == [g.sample.sample_id for g in prepared['test']]
            audit = audit_rows({variant: rows}, 24)
            (run_dir / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
            all_runs[variant].append(rows)
            print('Completed and audited', variant, len(all_runs[variant]), len(rows), flush=True)
            partial = {'data_preparation': prep, 'variants': {v: aggregate(r) for v, r in all_runs.items() if r},
                       'completed_runs': {v: len(r) for v, r in all_runs.items()}}
            (OUT / 'clean_ablation_results.json').write_text(json.dumps(partial, indent=2), encoding='utf-8')
    manifest = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in OUT.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    (OUT / 'manifest.json').write_text(json.dumps({'files': manifest}, indent=2), encoding='utf-8')
    print('All clean ablations complete', flush=True)

if __name__ == '__main__':
    main()
