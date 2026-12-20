"""Check the archived N16 evidence offline, with the Python standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/house'
VENDOR = ROOT / 'vendor/tabm'
HOUSE = VENDOR / 'paper/exp/tabm/house'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def score(report):
    return report['metrics']['test']['rmse']


def main():
    manifest = read(ROOT / 'docs/evidence/upstream.json')
    for file, expected in manifest['sha256'].items():
        check(hashlib.sha256((VENDOR / file).read_bytes()).hexdigest() == expected, file)
    summary = read(OUT / 'summary.json')
    with (OUT / 'seeds.csv').open(encoding='utf-8') as f:
        runs = list(csv.DictReader(f))
    with (OUT / 'curves.csv').open(encoding='utf-8') as f:
        curves = list(csv.DictReader(f))
    tuned = read(HOUSE / '0-tuning/report.json')['best']['config']
    check([int(r['seed']) for r in runs] == list(range(15)), 'Expected seeds 0..14')
    single, greedy, ensemble = [], [], []
    for seed, row in enumerate(runs):
        dest = OUT / f'seed-{seed}'
        ref = HOUSE / '0-evaluation'
        a = read(ref / str(seed) / 'report.json')
        b = read(dest / 'report.json')
        g = read(dest / 'greedy.json')
        check(a['config'] == b['config'] == g['config'] == dict(tuned, seed=seed), dest)
        check((ref / f'{seed}.toml').read_text() == (dest / 'config.toml').read_text(), dest)
        check(score(a) == float(row['reported']) and score(b) == float(row['reproduced']), dest)
        check(len(g['heads']) == int(row['greedy_picks']), dest)
        check(len(set(g['heads'])) == int(row['greedy_unique']), dest)
        check(score(g) == float(row['greedy_rmse']), dest)
        curve = [x for x in curves if int(x['seed']) == seed]
        check(len(curve) == int(row['epochs']), dest)
        chosen = [x for x in curve if int(x['selected'])]
        check(len(chosen) == 1, dest)
        epoch = int(chosen[0]['epoch'])
        check(epoch * b['epoch_size'] == b['best_step'], dest)
        check(epoch + tuned['patience'] == len(curve), dest)
        check(float(chosen[0]['val_rmse']) == min(float(x['val_rmse']) for x in curve), dest)
        log = (dest / 'train.txt').read_text(encoding='utf-8')
        lines = [s for s in log.splitlines() if s.startswith('(val)')]
        check(len(lines) == len(curve), dest)
        for x, line in zip(curve, lines):
            check(float(x['val_rmse']) == -float(line.split()[1]), dest)
            check(float(x['train_loss']) == float(line.split()[-1]), dest)
        check(abs(-float(lines[epoch-1].split()[3])-score(b)) < .00051, dest)
        single.append(score(b))
        greedy.append(score(g))
    for i in range(3):
        report = read(OUT / f'ensemble-{i}.json')
        check(report['config']['seeds'] == list(range(i*5, i*5+5)), 'Ensemble seeds')
        ensemble.append(score(report))
    for name, data, paper in [('single', single, 3.0038), ('ensemble', ensemble, 2.9906),
                              ('greedy', greedy, 3.0082)]:
        reported = summary[name]
        delta = 100*abs(mean(data)/10000/paper-1)
        check(math.isclose(mean(data), reported['mean']), name)
        check(math.isclose(stdev(data), reported['sd']), name)
        check(math.isclose(delta, reported['delta_pct'], abs_tol=1e-10), name)
        print(f'{name}: {mean(data):.4f} +/- {stdev(data):.4f}, delta vs paper {delta:.4f}%')
        check(delta <= 5, f'{name}: >5% vs paper')
    print(f"PASS: {len(manifest['sha256'])} upstream files, 15 seeds, {len(curves)} epochs.")
    print("Archive check only. Use scripts/audit_house.py to recompute from predictions.")


if __name__ == '__main__':
    main()
