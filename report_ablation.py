"""Render learning curves and grouped results from a single formal output tree."""
import argparse
import csv
import json
from html import escape
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def report(root):
    groups = defaultdict(list)
    protocol = None
    curves = []
    for f in sorted(root.glob('*/metrics.json')):
        result = json.loads(f.read_text(encoding='utf8'))
        if result['split'] != 'test' or result['smoke'] or result['n'] != 10000:
            raise ValueError(f'Expected full CIFAR-10 test evaluation in {f}')
        signature = tuple(result[k] for k in (
            'source', 'val_sha256', 'epochs', 'batch', 'workers', 'torch_version',
            'torchvision', 'spikingjelly', 'hardware', 'criterion'))
        if protocol is not None and protocol != signature:
            raise ValueError('Inconsistent protocols: report separate output roots')
        protocol = signature
        key = tuple(result[k] for k in ('neuron', 'depth', 'T', 'mode'))
        if any(r['seed'] == result['seed'] for r in groups[key]):
            raise ValueError(f'Duplicate seed in {f}')
        groups[key].append(result)
        history = json.loads(f.with_name('history.json').read_text(encoding='utf8'))
        for row in history:
            curves.append([f.parent.name, row['epoch'], row['train']['accuracy'],
                           row['val']['accuracy'], row['train']['loss'], row['val']['loss']])
    if not groups:
        raise ValueError('No completed runs')
    with (root / 'curves.csv').open('w', newline='', encoding='utf8') as file:
        writer = csv.writer(file)
        writer.writerow(['run', 'epoch', 'train_acc', 'val_acc', 'train_loss', 'val_loss'])
        writer.writerows(curves)
    metrics = ['accuracy', 'spike_rate', 'spikes_per_image', 'nonbinary', 'ms_per_image']
    with (root / 'grouped.csv').open('w', newline='', encoding='utf8') as file:
        writer = csv.writer(file)
        writer.writerow(['neuron', 'depth', 'T', 'mode', 'seeds', 'n_runs'] +
                        [m + suffix for m in metrics for suffix in ('_mean', '_sd')])
        for key, runs in groups.items():
            row = [*key, ' '.join(str(r['seed']) for r in runs), len(runs)]
            for metric in metrics:
                values = [r[metric] for r in runs]
                row.extend([mean(values), stdev(values) if len(values) > 1 else None])
            writer.writerow(row)
    accuracy_plot(root / 'accuracy.svg', groups)


def accuracy_plot(path, groups):
    height = 128 + 34 * len(groups)
    drawing = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" '
        f'viewBox="0 0 1040 {height}" font-family="Arial,sans-serif" fill="#193647">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="30" font-size="18" font-weight="bold">CIFAR-10 test accuracy (%)</text>',
        '<text x="24" y="58" font-size="13">Neuron / depth / T / residual</text>',
        '<text x="1000" y="30" text-anchor="end" font-size="13">'
        'Dots show individual seeds. Lines show mean ± sample SD.</text>',
    ]
    for tick in range(0, 101, 10):
        x = 330 + 6 * tick
        drawing.extend([
            f'<text x="{x}" y="58" text-anchor="middle" font-size="13">{tick}</text>',
            f'<path d="M{x} 67 V{height-42}" stroke="#d8e2e6"/>',
        ])
    for i, (key, runs) in enumerate(groups.items()):
        y = 88 + 34 * i
        label = escape(' / '.join(map(str, key)))
        scores = [100 * r['accuracy'] for r in runs]
        center = mean(scores)
        drawing.extend([
            f'<text x="24" y="{y+5}" font-size="14">{label}</text>',
            f'<text x="1016" y="{y+5}" font-size="14" text-anchor="end">{center:.2f}</text>',
        ])
        if len(scores) > 1:
            spread = stdev(scores)
            left, right = 330 + 6 * (center - spread), 330 + 6 * (center + spread)
            drawing.append(f'<path d="M{left} {y} H{right} M{left} {y-5} v10 M{right} {y-5} v10" '
                           'stroke="#193647" stroke-width="2"/>')
        for score in scores:
            drawing.append(f'<circle cx="{330+6*score}" cy="{y}" r="4" fill="#09847d" opacity=".75"/>')
    drawing.append('</svg>')
    path.write_text('\n'.join(drawing), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('formal_root', type=Path)
    report(parser.parse_args().formal_root)
