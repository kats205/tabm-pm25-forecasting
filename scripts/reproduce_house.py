"""Run the published TabM House 16H configs without touching authors' reports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tarfile
from urllib.request import urlretrieve

import numpy as np
import tomli

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'vendor/tabm/paper'
REF = PAPER / 'exp/tabm/house/0-evaluation'
RUNS = PAPER / 'exp/reproduce/house'
REV = 'c2d6629df1192e714e2b35ac4c6df925d938adb0'
URL = f'https://huggingface.co/datasets/rototoHF/tabm-data/resolve/{REV}/data.tar'
SHA256 = 'd8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d'


def prepare():
    archive = PAPER / 'local/data.tar'
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        print('Downloading the original archive (1.03 GB)', flush=True)
        urlretrieve(URL, archive.with_suffix('.part'))
        archive.with_suffix('.part').replace(archive)
    sha = hashlib.sha256()
    with archive.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            sha.update(chunk)
    if sha.hexdigest() != SHA256:
        raise ValueError(f'Invalid archive. Check {archive} before retrying.')
    data = PAPER / 'data/house'
    data.mkdir(parents=True, exist_ok=True)
    sizes = {'train': 14581, 'val': 3646, 'test': 4557}
    names = ['READY', 'info.json'] + [
        f'{key}_{split}.npy' for split in sizes for key in ('X_num', 'Y')
    ]
    with tarfile.open(archive) as tar:
        for name in names:
            member = tar.getmember(f'house/{name}')
            if not member.isfile():
                raise ValueError(name)
            content = tar.extractfile(member).read()
            target = data / name
            if target.exists():
                if target.read_bytes() != content:
                    raise ValueError(f'Local data differs: {target}')
            else:
                target.write_bytes(content)
    for part, size in sizes.items():
        x = np.load(data / f'X_num_{part}.npy')
        y = np.load(data / f'Y_{part}.npy')
        if x.shape != (size, 16) or y.shape != (size,):
            raise ValueError(f'Unexpected {part} split: {x.shape}, {y.shape}')


def train(seed):
    path = RUNS / f'{seed}.toml'
    run = RUNS / str(seed)
    original = REF / path.name
    if path.exists() and path.read_bytes() != original.read_bytes():
        raise ValueError(f'Config differs from upstream: {path}')
    if (run / 'DONE').exists():
        print(f'Reusing completed seed {seed}')
        return
    if run.exists():
        raise RuntimeError(f'Incomplete run. Inspect and move aside {run} first.')
    shutil.copyfile(original, path)
    print(f'Training seed {seed}. See {path.with_suffix(".log")}', flush=True)
    with path.with_suffix('.log').open('wb') as log:
        subprocess.run(
            [sys.executable, '-u', 'bin/model.py', str(path.relative_to(PAPER))],
            cwd=PAPER, check=True, stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONPATH=str(PAPER), PYTHONUTF8='1'),
        )


def read(path):
    return json.loads((path / 'report.json').read_text(encoding='utf-8'))


def rmse(report):
    return report['metrics']['test']['rmse']


def verify(seed):
    run = RUNS / str(seed)
    if not (run / 'DONE').exists():
        raise RuntimeError(f'Seed {seed} not finished')
    result, ref = read(run), read(REF / str(seed))
    with (REF / f'{seed}.toml').open('rb') as f:
        config = tomli.load(f)
    if result['config'] != config or ref['config'] != config or config['seed'] != seed:
        raise ValueError(f'Seed {seed}: unexpected config')
    with np.load(run / 'predictions.npz') as predictions:
        for part in ('train', 'val', 'test'):
            target = np.load(PAPER / f'data/house/Y_{part}.npy')
            pred = predictions[part]
            if pred.shape != target.shape or not np.isfinite(pred).all():
                raise ValueError(f'Invalid predictions for {part}')
            actual = np.sqrt(np.mean((target.astype(float) - pred) ** 2))
            np.testing.assert_allclose(actual, result['metrics'][part]['rmse'], rtol=1e-6)
    return result, ref


def write_summary(records, published):
    # Keep re-runs separate from the committed evidence.
    mean = statistics.mean
    sd = statistics.stdev
    observed = [r[2] for r in records]
    matched = [r[1] for r in records]
    def delta(actual, reference):
        return 100 * abs(actual / reference - 1)

    def summary(xs):
        return f'{mean(xs):,.3f}' + (f' ± {sd(xs):,.3f}' if len(xs) > 1 else '')

    rows = [
        '# House 16H · TabM-32',
        '',
        'Test RMSE (lower is better). Each row uses the same seed and tuned config as upstream.',
        '',
        '| Seed | Upstream RMSE | Reproduced RMSE | Relative difference | Model timer |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ]
    for seed, ref, score, time in records:
        rows.append(f'| {seed} | {ref:,.3f} | {score:,.3f} | {delta(score, ref):.3f}% | {time} |')
    rows.extend([
        '',
        f'- Local runs (n={len(records)}): {summary(observed)}.',
        f'- Same seeds upstream: {summary(matched)}. Difference of means: {delta(mean(observed), mean(matched)):.3f}%.',
        f'- All upstream seeds (n=15): {summary(published)}. Difference of means: {delta(mean(observed), mean(published)):.3f}%.',
        '- Spread is sample standard deviation. The timer is the time field in report.json.',
        '- All local RMSE values were checked against saved predictions for train, validation and test.',
    ])
    (RUNS / 'comparison.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, choices=range(15), default=[0, 1, 2])
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Duplicate seed')
    prepare()
    RUNS.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in args.seeds:
        if not args.verify_only:
            train(seed)
        result, ref = verify(seed)
        records.append((seed, rmse(ref), rmse(result), result['time']))
        print(records[-1], flush=True)
    published = [rmse(read(REF / str(i))) for i in range(15)]
    observed = [row[2] for row in records]
    mean = statistics.mean(observed)
    print('Reference (15):', statistics.mean(published), statistics.stdev(published))
    print('Reproduced:', mean, statistics.stdev(observed) if len(observed) > 1 else 'n/a')
    print('Relative difference (%):', 100 * abs(mean / statistics.mean(published) - 1))
    print('Per-seed predictions verified against all splits.')
    write_summary(records, published)


if __name__ == '__main__':
    main()
