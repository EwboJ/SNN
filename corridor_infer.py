"""Re-evaluate action3_balanced best checkpoints on one ordered test set."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import torch
from torchvision import transforms as tf
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import BaseNode

from ADD_ResNet110 import BasicBlock, MODES
from corridor_queue import PREFIX
from datasets.corridor_task_dataset import CorridorTaskDataset
from models.snn_corridor import build_corridor_net


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'Empty output: {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1048576), b''):
            h.update(buf)
    return h.hexdigest()


class Activity:
    """Reduce at hook time, before the backbone adds subsequent time steps in place."""
    def __init__(self, net):
        self.totals = {}
        self.handles = []
        for name, layer in net.named_modules():
            if isinstance(layer, BaseNode):
                kind = 'spike'
            elif isinstance(layer, BasicBlock) and layer.downsample is None:
                kind = 'merge'
            else:
                continue
            self.handles.append(layer.register_forward_hook(
                lambda m, args, y, k=(kind, name): self.observe(k, y)))

    def observe(self, key, y):
        if key[0] == 'spike':
            value = y.sum()
            peak = None
        else:
            # For this suite every block returns a non-negative integer-valued tensor.
            value = (y > 1).sum()
            peak = y.amax()
        if key not in self.totals:
            self.totals[key] = [0, torch.zeros((), device=y.device, dtype=torch.int64), peak, 0]
        item = self.totals[key]
        item[0] += y.numel()
        item[1] += value.long()
        if peak is not None:
            item[2] = torch.maximum(item[2], peak)
        item[3] += 1

    def finish(self, frames, calls):
        for h in self.handles:
            h.remove()
        rows = []
        for (kind, name), (n, count, peak, seen) in self.totals.items():
            if seen != calls:
                raise RuntimeError(f'{name}: {seen} calls, expected {calls}')
            rows.append(dict(kind=kind, layer=name, elements=n, count=count.item(),
                             fraction=count.item()/n, peak=None if peak is None else peak.item()))
        spikes = [r for r in rows if r['kind'] == 'spike']
        blocks = [r for r in rows if r['kind'] == 'merge']
        total = sum(r['count'] for r in spikes)
        stats = dict(spike_rate=total/sum(r['elements'] for r in spikes),
                     spikes_per_frame=total/frames, spikes=total,
                     nonbinary=sum(r['count'] for r in blocks)/sum(r['elements'] for r in blocks),
                     peak_merge=max(r['peak'] for r in blocks))
        return rows, stats


def restore(file):
    ck = torch.load(file, map_location='cpu', weights_only=True)
    c, a, weights = ck['config'], ck['args'], ck['model_state_dict']
    if (c['task_name'] != 'action3_balanced' or c['encoding'] != 'rate' or c['seq_len']
            or (c['img_h'], c['img_w'], c['num_classes']) != (48, 64, 3)):
        raise ValueError(f'Unexpected task: {file}')
    n = c['neuron_type']
    if n == 'APLIF' and 'backbone.sn.w' in weights:
        n = 'EARLY_APLIF'
    mode = 'xor_or' if c['residual_mode'] == 'ADD' else c['residual_mode']
    if mode not in (*MODES, 'inner_xor'):
        raise ValueError(mode)
    net = build_corridor_net(neuron_type=n, residual_mode=mode, T=c['T'],
                             base_channels=c.get('base_channels', 32),
                             corridor_layers=c.get('corridor_layers', [18]*3),
                             init_tau=c.get('init_tau', 2.), tau=c.get('tau', 2.),
                             beta=c.get('adapt_beta', 1.8),
                             use_extra_exp_leak=c.get('use_extra_exp_leak', False),
                             extra_exp_leak_scale=c.get('extra_exp_leak_scale', 0.))
    net.load_state_dict(weights, strict=True)
    original = json.loads(file.with_name('final_test_metrics.json').read_text(encoding='utf8'))
    if original['best_epoch'] != ck['epoch'] or original['test_samples'] != 1223:
        raise ValueError(f'Metrics and checkpoint disagree at {file}')
    row = dict(neuron=n, mode=mode, T=c['T'], seed=c['seed'], batch=a['b'],
               epoch=ck['epoch'], val=original['best_val_acc'], recorded=original['test_acc'],
               params=sum(p.numel() for p in net.parameters()))
    return net.eval(), row


@torch.no_grad()
def infer(net, x, batch, steps):
    def forward(images):
        y = net(images)
        functional.reset_net(net)
        return y

    def sync():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)

    for _ in range(2):
        forward(x[:batch])
    sync()
    start = time.perf_counter()
    for _ in range(5):
        forward(x[:batch])
    sync()
    latency = (time.perf_counter()-start)*1000/(5*batch)
    monitor = Activity(net)
    batches = x.split(batch)
    logits = torch.cat([forward(part) for part in batches])
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Nonfinite logits')
    layers, stats = monitor.finish(len(x), len(batches)*steps)
    stats['ms_per_frame'] = latency
    return logits.cpu(), layers, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots', type=Path, nargs='+', help='one or more checkpoint directories')
    p.add_argument('--data', type=Path, default=Path('data/stage1/action3_balanced_v1/test'))
    p.add_argument('--out', type=Path, default=Path('results/corridor_1c'))
    p.add_argument('--batch', type=int, default=64, choices=range(1, 129), metavar='N')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    ds = CorridorTaskDataset(str(args.data), transforms=tf.Compose([
        tf.Resize((48, 64)), tf.ToTensor(), tf.Normalize([.5]*3, [.5]*3)]))
    if len(ds) != 1223 or [ds.labels.count(i) for i in range(3)] != [414,469,340]:
        raise ValueError('Expected the original 1223 test frames')
    features = torch.stack([ds[i][0] for i in range(len(ds))])
    y = torch.tensor(ds.labels)
    keys = [dict(run=Path(s['run_dir']).name, image=Path(s['img_path']).name, timestamp_ns=s['timestamp_ns'],
                 phase=s['phase'], t_rel_ms=s['t_rel_ms'], label=s['label_id']) for s in ds.samples]
    data_id = hashlib.sha256(features.numpy().tobytes() + json.dumps(keys).encode()).hexdigest()
    x = features.to(args.device)
    platform = torch.cuda.get_device_name(args.device) if x.is_cuda else 'cpu'
    for root in args.roots:
        files = sorted(root.rglob(PREFIX+'*/best_model.ckpt'))
        if not files:
            raise FileNotFoundError(f'No corridor checkpoints in {root}')
        for file in files:
            net, row = restore(file)
            name = '{neuron}_{mode}_T{T}_b{batch}_s{seed}'.format(**row)
            folder = args.out / 'runs' / name
            info = folder / 'stats.json'
            row.update(data_id=data_id, checkpoint=digest(file), eval_batch=args.batch,
                       hardware=platform, torch_version=str(torch.__version__))
            if info.exists():
                previous = json.loads(info.read_text())
                if any(v != previous[k] for k, v in row.items()):
                    raise ValueError(f'Changed checkpoint or evaluation settings: {folder}')
                print('Already evaluated', name, flush=True)
                continue
            print('Evaluating', name, flush=True)
            logits, layers, stats = infer(net.to(args.device), x, args.batch, row['T'])
            del net
            predictions = logits.argmax(1)
            row.update(stats, accuracy=(predictions == y).double().mean().item(),
                       loss=torch.nn.functional.cross_entropy(logits, y).item())
            row['reproduced'] = abs(row['accuracy'] - row['recorded']) < 1e-6
            folder.mkdir(exist_ok=True, parents=True)
            write_csv(folder / 'layers.csv', layers)
            write_csv(folder / 'frames.csv', (dict(k, pred=pred, p_left=prob[0],
                      p_straight=prob[1], p_right=prob[2])
                      for k, pred, prob in zip(keys, predictions.tolist(), logits.softmax(1).tolist())))
            tmp = folder / 'stats.tmp'
            tmp.write_text(json.dumps(row, indent=2))
            tmp.replace(info)
            print(name, row['accuracy'], 'matches archived accuracy:', row['reproduced'], flush=True)


if __name__ == '__main__':
    main()
