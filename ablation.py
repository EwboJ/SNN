"""Fixed-split CIFAR-10 ablations. Use a new output root per protocol."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import time
from importlib.metadata import version

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as tf
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import BaseNode

from ADD_ResNet110 import MODES, Bottleneck, SorResNet

DEPTHS = {44: [3, 8, 3], 56: [3, 12, 3], 110: [19, 14, 3]}
NEURONS = ['EARLY_APLIF', 'LIF', 'PLIF', 'APLIF']


def split_indices(labels, per_class=500):
    rng = np.random.default_rng(42)
    groups = [rng.permutation(np.flatnonzero(np.asarray(labels) == i)) for i in range(10)]
    return tuple(np.concatenate([g[s] for g in groups])
                 for s in (slice(per_class, None), slice(per_class)))


def data_sets(root, smoke):
    normalize = [tf.ToTensor(), tf.Normalize([.4914, .4822, .4465], [.2471, .2435, .2616])]
    augment = [tf.RandomCrop(32, padding=4), tf.RandomHorizontalFlip(),
               tf.ColorJitter(.2, .2, .2, .1), tf.RandomRotation(15)]
    train = datasets.CIFAR10(root, train=True, transform=tf.Compose(augment + normalize))
    val = datasets.CIFAR10(root, train=True, transform=tf.Compose(normalize))
    tr, va = split_indices(train.targets)
    if smoke:
        tr, va = tr[::4500], va[::500]
    return Subset(train, tr), Subset(val, va), val.transform


class Activity:
    """Count every invocation across all time steps, only during final evaluation."""
    def __init__(self, net):
        self.counts = {}
        self.sizes = {}
        self.handles = []
        for name, layer in net.named_modules():
            if isinstance(layer, BaseNode):
                key = 'spike/' + name
            elif isinstance(layer, Bottleneck) and layer.downsample is None:
                key = 'merge/' + name
            else:
                continue
            self.handles.append(layer.register_forward_hook(
                lambda m, args, y, k=key: self.record(k, y)))

    def record(self, key, y):
        x = y if key.startswith('spike/') else ((y != 0) & (y != 1))
        self.counts[key] = self.counts.get(key, 0) + x.sum(dtype=torch.float64)
        self.sizes[key] = self.sizes.get(key, 0) + x.numel()

    def finish(self, samples):
        for h in self.handles:
            h.remove()
        counts = {k: v.item() for k, v in self.counts.items()}
        def total(values, prefix):
            return sum(v for k, v in values.items() if k.startswith(prefix))
        spikes = total(counts, 'spike/')
        return dict(spikes=spikes, spikes_per_image=spikes / samples,
                    spike_rate=spikes / total(self.sizes, 'spike/'),
                    nonbinary=total(counts, 'merge/') / total(self.sizes, 'merge/'),
                    layer_rates={k: v / self.sizes[k] for k, v in counts.items()})


def epoch(net, loader, device, opt=None, progress=None):
    start = time.perf_counter()
    net.train(opt is not None)
    correct = loss_sum = samples = 0
    with torch.set_grad_enabled(opt is not None):
        for batch, (x, y) in enumerate(loader, 1):
            x, y = x.to(device), y.to(device)
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            logits = net(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            if opt is not None:
                loss.backward()
                opt.step()
            functional.reset_net(net)
            correct += (logits.argmax(1) == y).sum().item()
            samples += len(y)
            loss_sum += loss.item() * len(y)
            if progress and (batch == 1 or batch % 200 == 0 or batch == len(loader)):
                elapsed = time.perf_counter() - start
                print(f'{progress} batch={batch}/{len(loader)} loss={loss_sum/samples:.5f} '
                      f'acc={correct/samples:.4f} elapsed_s={elapsed:.1f}', flush=True)
    return dict(loss=loss_sum / samples, accuracy=correct / samples, n=samples)


@torch.no_grad()
def latency(net, loader, device):
    x = next(iter(loader))[0].to(device)
    def forward():
        net(x)
        functional.reset_net(net)
    for _ in range(3):
        forward()
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    start = time.perf_counter()
    for _ in range(10):
        forward()
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return (time.perf_counter() - start) * 1000 / (10 * len(x))


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    if path.suffix == '.json':
        tmp.write_text(json.dumps(obj, indent=2), encoding='utf8')
    else:
        torch.save(obj, tmp)
    tmp.replace(path)


def run(a, datasets_pair, config, path):
    train, val, transform = datasets_pair
    if path.exists():
        if not a.resume or json.loads((path / 'config.json').read_text()) != config:
            raise ValueError(f"Existing run {path}: verify settings and use --resume or a fresh root")
        if (path / 'metrics.json').exists():
            print('Completed', path)
            return
    else:
        path.mkdir(parents=True)
        save(path / 'config.json', config)
    seed = config['seed']
    torch.manual_seed(seed)
    net = SorResNet(Bottleneck, DEPTHS[config['depth']], T=config['T'],
                    neuron_type=config['neuron'], residual_mode=config['mode'],
                    neuron_kwargs={'beta': 1.2}).to(a.device)
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 40, .1)
    latest = path / 'latest.pt'
    best = path / 'best.pt'
    history = []
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history = state['history']
        del state

    def loader(data, shuffle=False):
        return DataLoader(data, batch_size=a.batch, shuffle=shuffle, num_workers=a.workers)

    # An invocation limit is independent of the experiment's fixed training budget.
    target = a.until_epoch if a.until_epoch is not None else a.epochs
    for e in range(len(history), target):
        started = time.perf_counter()
        random.seed(seed + e)
        np.random.seed(seed + e)
        torch.manual_seed(seed + e)
        train_stats = epoch(net, loader(train, True), a.device, opt,
                            progress=f'{path.name} epoch={e+1}/{a.epochs}')
        val_stats = epoch(net, loader(val), a.device)
        scheduler.step()
        score = val_stats['accuracy']
        if score > max((r['val']['accuracy'] for r in history), default=-1):
            save(best, dict(net=net.state_dict(), epoch=e + 1, accuracy=score))
        history.append(dict(epoch=e + 1, train=train_stats, val=val_stats))
        save(latest, dict(net=net.state_dict(), optimizer=opt.state_dict(),
                          scheduler=scheduler.state_dict(), history=history))
        save(path / 'history.json', history)
        print(path, history[-1], f'train_val_save_s={time.perf_counter()-started:.1f}', flush=True)
    if len(history) < a.epochs:
        print(f'Paused {path.name} at {len(history)}/{a.epochs}. No test evaluation.', flush=True)
        return
    state = torch.load(best, map_location='cpu', weights_only=True)
    net.load_state_dict(state['net'])
    evaluation = val if a.smoke else datasets.CIFAR10(a.data, train=False, transform=transform)
    monitor = Activity(net)
    eval_loader = loader(evaluation)
    stats = epoch(net, eval_loader, a.device)
    stats.update(monitor.finish(stats['n']))
    if not a.smoke:
        stats['ms_per_image'] = latency(net, loader(evaluation), a.device)
    stats.update(config, best_epoch=state['epoch'], val_accuracy=state['accuracy'],
                 params=sum(p.numel() for p in net.parameters()),
                 split='smoke_val' if a.smoke else 'test')
    save(path / 'metrics.json', stats)
    print(path, stats['split'], stats['accuracy'], flush=True)


def summary(root):
    rows = []
    for file in sorted(root.glob('*/metrics.json')):
        row = json.loads(file.read_text())
        del row['layer_rates']
        rows.append(row)
    if rows:
        with (root / 'summary.csv').open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    p.add_argument('--neurons', nargs='+', choices=NEURONS, default=NEURONS[:1])
    p.add_argument('--depths', nargs='+', type=int, choices=DEPTHS, default=[110])
    p.add_argument('--steps', nargs='+', type=int, default=[8])
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--epochs', type=int, default=151)
    p.add_argument('--until-epoch', type=int,
                   help='pause each formal run after this absolute epoch, before testing')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--data', default='./data/CIFAR-10')
    p.add_argument('--out', type=Path, default=Path('checkpoints/ablation'))
    p.add_argument('--resume', action='store_true')
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--smoke', action='store_true', help='one epoch on 10+10 training samples')
    action.add_argument('--plan', action='store_true', help='print combinations without opening data')
    action.add_argument('--formal', action='store_true', help='train on 45k and evaluate best on test')
    a = p.parse_args()
    if a.until_epoch is not None and (not a.formal or not 1 <= a.until_epoch < a.epochs):
        p.error('--until-epoch requires --formal and a value from 1 to epochs-1')
    if min(a.epochs, a.batch, *a.steps) < 1:
        p.error('epochs, batch and steps must be positive')
    root = a.out / ('smoke' if a.smoke else 'formal')
    if a.smoke:
        a.epochs = 1
    if not a.plan:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    source = hashlib.sha256()
    for name in ('ablation.py', 'ADD_ResNet110.py', 'neuron_model.py'):
        source.update(Path(__file__).with_name(name).read_text(encoding='utf8').encode())
    data = None if a.plan else data_sets(a.data, a.smoke)
    for n, d, t, seed, mode in itertools.product(a.neurons, a.depths, a.steps, a.seeds, a.modes):
        path = root / f'{n}_D{d}_T{t}_s{seed}_{mode}'
        print(path, flush=True)
        if a.plan:
            continue
        config = dict(neuron=n, depth=d, T=t, seed=seed, mode=mode, batch=a.batch,
                      epochs=a.epochs, workers=a.workers, source=source.hexdigest(),
                      device=a.device, torch_version=str(torch.__version__), split_seed=42, smoke=a.smoke,
                      hardware=torch.cuda.get_device_name(a.device) if a.device.startswith('cuda') else 'cpu',
                      torchvision=version('torchvision'), spikingjelly=version('spikingjelly'),
                      criterion='cross_entropy', optimizer='Adam', lr=.002, schedule='StepLR(40,0.1)',
                      init_tau=2., adapt_beta=1.2 if n == 'APLIF' else None,
                      val_sha256=hashlib.sha256(data[1].indices.astype('<i8').tobytes()).hexdigest())
        run(a, data, config, path)
        summary(root)


if __name__ == '__main__':
    main()
