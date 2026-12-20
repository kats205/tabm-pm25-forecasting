"""Rebuild the House row of the TabM paper from 15 completed runs.

Run with the training environment from the repository root. Training and
authors' directories stay untouched. The default output is git-ignored.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import statistics as st
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tomli

import reproduce_house as base

PAPER = base.PAPER
REF = base.REF
RUNS = base.RUNS
PARTS = ('train', 'val', 'test')
# ICLR proceedings, p. 27, house. Published RMSEs are scaled by 1e4.
PAPER_ROW = {'single': (3.0038, .0097), 'ensemble': (2.9906, .0026),
             'greedy': (3.0082, .0184)}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seconds(s):
    h, m, sec = s.split(':')
    return 3600 * int(h) + 60 * int(m) + float(sec)


def environment():
    config = tomli.loads((PAPER / 'pixi.toml').read_text(encoding='utf-8'))
    versions = {}
    for key in ('loguru', 'numpy', 'optuna', 'pandas', 'polars', 'pytorch',
                'scikit-learn', 'scipy', 'tensorboard', 'tomli', 'tomli-w',
                'tqdm', 'typing-extensions'):
        versions[key] = config['dependencies'][key]
    versions.update(config['pypi-dependencies'])
    rows = []
    for key, value in versions.items():
        expected = (value['version'] if isinstance(value, dict) else value).removeprefix('==')
        installed = metadata.version('torch' if key == 'pytorch' else key)
        rows.append(dict(package=key, expected=expected, actual=installed,
                         matches=installed.split('+')[0] == expected))
    return dict(python=platform.python_version(), system=platform.system(),
                reference_python=config['dependencies']['python'], packages=rows)


def one(seed, out):
    run = RUNS / str(seed)
    local, original = base.verify(seed)
    tuned = base.read(REF.parent / '0-tuning')['best']['config']
    check(local['config'] == dict(tuned, seed=seed), 'Config differs from best tuning trial')
    toml = RUNS / f'{seed}.toml'
    check(toml.read_bytes() == (REF / toml.name).read_bytes(), f'TOML mismatch: {seed}')
    log = (RUNS / f'{seed}.log').read_text(encoding='utf-8')
    metrics = re.findall(r'\(val\) -([\d.]+) \(test\) -([\d.]+) \(loss\) ([\d.]+)', log)
    best, remainder = divmod(local['best_step'], local['epoch_size'])
    check(not remainder and 1 <= best <= len(metrics), f'Bad step: {seed}')
    val = [float(x[0]) for x in metrics]
    check(val[best - 1] == min(val), f'Not minimum validation RMSE: {seed}')
    check(len(val) - best == local['config']['patience'], f'Early stopping: {seed}')
    for j, part in enumerate(('val', 'test')):
        check(abs(float(metrics[best-1][j]) - local['metrics'][part]['rmse']) <= .00051,
              f'Log mismatch: {seed}/{part}')
    stamps = re.findall(r'\[(?:>>>|<<<)\].*? \| (\d{4}-\d\d-\d\d [\d:.]+)', log)
    elapsed = (datetime.fromisoformat(stamps[-1]) - datetime.fromisoformat(stamps[0])).total_seconds()
    greedy = base.read(RUNS / f'{seed}-greedy-heads')
    check(greedy['config'] == local['config'], 'Wrong greedy config')
    # The upstream mask only excludes the initial head. Later picks can repeat.
    # Preserve the original greedy metric instead of silently deduplicating.
    heads = greedy['heads']
    check(heads and len(heads) <= 32 and set(heads) <= set(range(32)),
          f'Bad heads: {seed}')
    dest = out / f'seed-{seed}'
    dest.mkdir(exist_ok=True)
    for source, name in ((toml, 'config.toml'), (run / 'report.json', 'report.json'),
                         (RUNS / f'{seed}-greedy-heads/report.json', 'greedy.json')):
        shutil.copyfile(source, dest / name)
    (dest / 'train.txt').write_text(log, encoding='utf-8')
    score, ref = base.rmse(local), base.rmse(original)
    row = dict(seed=seed, reported=ref, reproduced=score, diff_pct=100*abs(score/ref-1),
               best_epoch=best, epochs=len(val), model_s=seconds(local['time']),
               log_s=elapsed, greedy_picks=len(heads),
               greedy_unique=len(set(heads)), greedy_rmse=base.rmse(greedy),
               predictions_sha256=digest(run / 'predictions.npz'),
               checkpoint_sha256=digest(run / 'checkpoint.pt'))
    curve = [dict(seed=seed, epoch=i, train_loss=float(x[2]), val_rmse=float(x[0]),
                  selected=int(i == best)) for i, x in enumerate(metrics, 1)]
    return row, curve


def ensemble(out):
    """Call the original CLI on isolated copies and check all nine split scores."""
    scores = []
    with TemporaryDirectory(dir=RUNS) as tmp:
        folder = Path(tmp) / '0-evaluation'
        for seed in range(15):
            target = folder / str(seed)
            target.mkdir(parents=True)
            for name in ('DONE', 'predictions.npz', 'report.json'):
                shutil.copyfile(RUNS / str(seed) / name, target / name)
        subprocess.run([sys.executable, 'bin/ensemble.py', str(folder.relative_to(PAPER))],
                       cwd=PAPER, check=True,
                       env=dict(os.environ, PYTHONPATH=str(PAPER), PYTHONUTF8='1'))
        for i in range(3):
            group = Path(tmp) / '0-ensemble-5' / str(i)
            report = base.read(group)
            seeds = list(range(i*5, (i+1)*5))
            check(report['config']['seeds'] == seeds, 'Wrong seed group')
            for part in PARTS:
                preds = []
                for seed in seeds:
                    with np.load(RUNS / str(seed) / 'predictions.npz') as data:
                        preds.append(data[part])
                y = np.load(PAPER / f'data/house/Y_{part}.npy').astype(float)
                score = np.sqrt(np.mean((y - np.stack(preds).mean(0))**2))
                np.testing.assert_allclose(score, report['metrics'][part]['rmse'], rtol=1e-6)
            scores.append(base.rmse(report))
            write_json(out / f'ensemble-{i}.json', report)
    return scores


def compare(name, observed, upstream=None):
    quoted, spread = PAPER_ROW[name]
    m = st.mean(observed)
    row = dict(n=len(observed), paper_mean=quoted, paper_sd=spread,
               mean=m, sd=st.stdev(observed), delta_pct=100*abs(m/(quoted*10000)-1))
    if upstream is not None:
        ref = st.mean(upstream)
        check(round(ref/10000, 4) == quoted and round(st.stdev(upstream)/10000, 4) == spread,
              f'Upstream JSON differs from paper: {name}')
        row.update(upstream_mean=ref, upstream_sd=st.stdev(upstream),
                   delta_json_pct=100*abs(m/ref-1))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUNS / 'audit')
    args = parser.parse_args()
    out = args.out.resolve()
    check(not out.exists() or not any(out.iterdir()), 'Choose a new or empty output folder')
    manifest = json.loads((base.ROOT / 'docs/evidence/upstream.json').read_text())
    for file, sha in manifest['sha256'].items():
        check(digest(PAPER.parent / file) == sha, f'Changed upstream file: {file}')
    base.prepare()
    out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    for seed in range(15):
        row, curve = one(seed, out)
        rows.append(row)
        curves.extend(curve)
    table(out / 'seeds.csv', rows)
    table(out / 'curves.csv', curves)
    write_json(out / 'environment.json', environment())
    scores = ensemble(out)
    ref_ens = [base.rmse(base.read(REF.parent / '0-ensemble-5' / str(i))) for i in range(3)]
    results = dict(
        single=compare('single', [r['reproduced'] for r in rows], [r['reported'] for r in rows]),
        ensemble=compare('ensemble', scores, ref_ens),
        greedy=compare('greedy', [r['greedy_rmse'] for r in rows]),
        model_seconds=sum(r['model_s'] for r in rows),
        logged_seconds=sum(r['log_s'] for r in rows),
        archive_sha256=base.SHA256)
    write_json(out / 'summary.json', results)
    print(json.dumps(results, indent=2))
    base.write_summary([(r['seed'], r['reported'], r['reproduced'],
                         base.read(RUNS / str(r['seed']))['time']) for r in rows],
                       [r['reported'] for r in rows])
    shutil.copyfile(RUNS / 'comparison.md', out / 'comparison.md')
    check(results['single']['delta_pct'] <= 5, 'Investigate >5% difference vs published row')


if __name__ == '__main__':
    main()
