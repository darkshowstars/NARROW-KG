"""Exercise the extracted NARROW-KG pipeline on CPU with synthetic inputs only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import socket
import sys
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / 'experiments' / 'narrow_kg_webqsp'
EXTENDED = ROOT / 'experiments' / 'narrow_kg_extended'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'smoke_test')
    args = parser.parse_args()
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    sys.path.insert(0, str(CORE))
    sys.path.insert(0, str(EXTENDED))

    import torch
    from narrow_webqsp.validation import (
        validate_answer_parser,
        validate_model_logic,
        validate_path_logic,
    )
    torch.set_num_threads(1)
    config = json.loads((EXTENDED / 'config.toy.json').read_text(encoding='utf-8'))
    validate_path_logic()
    validate_model_logic(config)
    validate_answer_parser()
    for name, module in list(sys.modules.items()):
        if name == 'narrow_webqsp' or name.startswith('narrow_webqsp.'):
            assert Path(module.__file__).resolve().is_relative_to(ROOT), name

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config['output_dir'] = str(output / 'retrieval')
    runtime_config = output / 'runtime_config.json'
    runtime_config.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')

    def offline(*_args, **_kwargs):
        raise RuntimeError('The synthetic smoke test does not allow network connections.')

    old_connect = socket.socket.connect
    old_connection = socket.create_connection
    old_argv = sys.argv[:]
    try:
        socket.socket.connect = offline
        socket.create_connection = offline
        sys.argv = [str(EXTENDED / 'run_retrieval_suite.py'), '--config', str(runtime_config), '--device', 'cpu']
        runpy.run_path(str(EXTENDED / 'run_retrieval_suite.py'), run_name='__main__')
    finally:
        socket.socket.connect = old_connect
        socket.create_connection = old_connection
        sys.argv = old_argv

    result_dir = output / 'retrieval'
    summary = json.loads((result_dir / 'extended_retrieval_results.json').read_text(encoding='utf-8'))
    assert summary['post_run_audit']['ordered_id_pairing'] == 'passed'
    assert summary['protocol']['device'] == 'cpu'
    rows = [json.loads(x) for x in (result_dir / 'seed_1729' / 'narrow_kg_retrieval.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    assert len(rows) == 3 and len({r['id'] for r in rows}) == 3
    for row in rows:
        assert row['selected_edges'] <= 4
        assert len({tuple(t) for t in row['selected_triples']}) == row['selected_edges']
        assert 0 <= row['proof_complete'] <= row['answer_hit'] <= 1
    report = {
        'status': 'passed',
        'scope': 'synthetic software smoke test; not benchmark evidence',
        'device': 'cpu',
        'network': 'blocked during training and retrieval',
        'external_api_calls': 0,
        'questions': len(rows),
        'fact_budget': 4,
        'core_imports': 'inside this source checkout',
        'logic': ['path targets and directions', 'model shapes and finite gradients', 'answer parser', 'training', 'calibration', 'retrieval', 'controlled probes', 'robustness', 'paired output IDs'],
        'python': sys.version.split()[0],
        'dependencies': {n: version(n) for n in ['numpy', 'torch', 'scipy', 'matplotlib', 'openai']},
    }
    target = output / 'smoke_report.json'
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('SMOKE TEST PASSED: CPU, synthetic data, no external API calls.')
    print(target)


if __name__ == '__main__':
    main()
