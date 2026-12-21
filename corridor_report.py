"""Aggregate corridor_infer outputs without pooling incompatible protocols."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

CLASSES = ['Left', 'Straight', 'Right']


def save(path, rows):
    if rows:
        with path.open('w', encoding='utf-8-sig', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def divide(a, b):
    return a / b if b else 0.


def metrics(frames):
    cm = [[0]*3 for _ in CLASSES]
    for row in frames:
        cm[int(row['label'])][int(row['pred'])] += 1
    by_class = []
    for i, label in enumerate(CLASSES):
        tp = cm[i][i]
        actual = sum(cm[i])
        predicted = sum(r[i] for r in cm)
        by_class.append(dict(label=label, support=actual, precision=divide(tp, predicted),
                             recall=divide(tp, actual), f1=divide(2*tp, actual+predicted)))
    correct = sum(cm[i][i] for i in range(3))
    overall = dict(n=len(frames), correct=correct, accuracy=correct/len(frames),
                   weighted_f1=sum(r['support']*r['f1'] for r in by_class)/len(frames))
    for name in ('precision','recall','f1'):
        overall['macro_'+name] = mean(r[name] for r in by_class)
    return overall, by_class, cm


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['neuron'], r['mode'], r['T'], r['batch']].append(r)
    output = []
    for (n, m, t, b), runs in sorted(groups.items()):
        seeds = sorted(r['seed'] for r in runs)
        if len(set(seeds)) != len(seeds):
            raise ValueError(f'Duplicate seed: {n}, {m}, {t}, {b}')
        row = dict(neuron=n, mode=m, T=t, batch=b, seeds=' '.join(map(str,seeds)), n=len(seeds))
        for col in ('accuracy','macro_f1','macro_precision','macro_recall','weighted_f1',
                    'spike_rate','spikes_per_frame','nonbinary','ms_per_frame'):
            values = [r[col] for r in runs]
            row[col+'_mean'] = mean(values)
            row[col+'_sd'] = stdev(values) if len(values)>1 else None
        output.append(row)
    return output


def compare(rows, predictions):
    pairs = []
    components = []
    for seed, runs in group([r for r in rows if r['T']==4 and r['batch']==16], 'seed').items():
        index = {(r['neuron'],r['mode']):r for r in runs}
        full = index.get(('EARLY_APLIF','xor_or'))
        if not full:
            continue
        for key in [('EARLY_APLIF', m) for m in ('or','inner_xor','none','sum','standard')] + [
                ('PLIF','xor_or'), ('LIF','xor_or')]:
            other = index.get(key)
            if not other:
                continue
            a, b = predictions[full['id']], predictions[other['id']]
            pairs.append(dict(seed=seed, model_a=full['id'], model_b=other['id'],
                              accuracy_delta=full['accuracy']-other['accuracy'],
                              macro_f1_delta=full['macro_f1']-other['macro_f1'],
                              a_only=sum(x and not y for x,y in zip(a,b)),
                              b_only=sum(y and not x for x,y in zip(a,b)),
                              both_correct=sum(x and y for x,y in zip(a,b)),
                              both_wrong=sum(not x and not y for x,y in zip(a,b))))
        cells = [index.get(('EARLY_APLIF',m)) for m in ('none','inner_xor','or','xor_or')]
        if all(cells):
            for k in ('accuracy','macro_f1','spike_rate','nonbinary'):
                a,b,c,d = [cell[k] for cell in cells]
                components.append(dict(seed=seed, metric=k, none=a, inner_xor=b, or_only=c,
                                       xor_or=d, xor_without_or=b-a, xor_with_or=d-c,
                                       or_without_xor=c-a, or_with_xor=d-b, interaction=d-c-b+a))
    return pairs, components


def disagreements(root, rows, frames_by_name):
    exports = []
    for seed, subset in group([r for r in rows if r['neuron']=='EARLY_APLIF'
                               and r['batch']==16 and r['T']==4], 'seed').items():
        by_mode = {r['mode']: frames_by_name[r['id']] for r in subset}
        if not {'sum', 'or', 'xor_or'} <= by_mode.keys():
            continue
        for i, source in enumerate(by_mode['sum']):
            guesses = {m: by_mode[m][i]['pred'] for m in ('sum', 'or', 'xor_or')}
            if len(set(guesses.values())) == 1:
                continue
            keep = ('run','image','timestamp_ns','phase','t_rel_ms','label')
            exports.append(dict(seed=seed, **{k:source[k] for k in keep}, **guesses))
    save(root/'disagreements.csv', exports)


def report(root):
    rows, per_class, matrices, runs, phases, detail, predictions = [], [], [], [], [], {}, {}
    reference = None
    frames_by_name = {}
    for file in sorted((root/'runs').glob('*/stats.json')):
        name = file.parent.name
        info = json.loads(file.read_text(encoding='utf8'))
        with file.with_name('frames.csv').open(encoding='utf-8-sig') as f:
            frames = list(csv.DictReader(f))
        identity = [(r['run'],r['image'],r['label']) for r in frames]
        signature = (info['data_id'],info['eval_batch'],info['hardware'],info['torch_version'],identity)
        if len(set(identity)) != 1223 or len(frames)!=1223 or len(group(frames,'run')) != 8:
            raise ValueError(f'Incomplete or duplicate frames in {file}')
        if reference is not None and reference != signature:
            raise ValueError('Inconsistent dataset, frame order or inference environment')
        reference = signature
        frames_by_name[name] = frames
        scores, labels, cm = metrics(frames)
        if abs(scores['accuracy']-info['accuracy'])>1e-7:
            raise ValueError(f'Accuracy disagrees with predictions in {file}')
        predictions[name] = [r['label']==r['pred'] for r in frames]
        row = dict(id=name, **info)
        row.update(scores, delta_frames=scores['correct']-round(info['recorded']*scores['n']))
        rows.append(row)
        per_class.extend(dict(id=name, **r) for r in labels)
        matrices.extend(dict(id=name, actual=k, **dict(zip(CLASSES,v))) for k,v in zip(CLASSES,cm))
        detail[name] = dict(cm=cm, labels=labels, runs=[], phases=[])
        for field, target in [('run',runs),('phase',phases)]:
            for key, part in group(frames,field).items():
                s, _, _ = metrics(part)
                result = dict(id=name, **{field:key}, n=s['n'], correct=s['correct'],
                              accuracy=s['accuracy'], errors=s['n']-s['correct'])
                target.append(result)
                detail[name][field+'s'].append(result)
    if not rows:
        raise ValueError('No completed evaluations')
    grouped = aggregate(rows)
    pairs, components = compare(rows, predictions)
    for name, data in [('summary',rows),('classes',per_class),('confusion',matrices),
                       ('trajectories',runs),('phases',phases),('grouped',grouped),
                       ('paired',pairs),('components',components)]:
        save(root/(name+'.csv'), data)
    disagreements(root, rows, frames_by_name)
    dashboard(root, rows, detail, grouped)
    print(f'{len(rows)} models, {len(pairs)} pairs, {len(components)} component contrasts')


def dashboard(root, rows, detail, grouped):
    items = sorted(rows, key=lambda r: (r['T'],r['batch'],r['neuron'],r['mode'],r['seed']))
    page = (Path(__file__).with_name('corridor_view.html')).read_text(encoding='utf8')
    data = json.dumps(dict(items=items,detail=detail,groups=grouped,files=[f.stem for f in root.glob('*.csv')]),ensure_ascii=False).replace('<','\\u003c')
    (root/'index.html').write_text(page.replace('/*DATA*/',data),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path('results/corridor_1c'))
    report(parser.parse_args().root)
