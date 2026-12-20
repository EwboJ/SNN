"""Probe full training batches without creating checkpoints or evaluating the test set."""
import argparse
import itertools
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from spikingjelly.clock_driven import functional

from ablation import DEPTHS, data_sets
from ADD_ResNet110 import MODES, Bottleneck, SorResNet


def probe(args, train, mode):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(42)
    net = SorResNet(Bottleneck, DEPTHS[110], T=8, neuron_type='EARLY_APLIF',
                    residual_mode=mode).to(device).train()
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    if args.batch * args.batches > len(train):
        raise ValueError('Requested more full batches than the training split contains')

    print(f'Probing {mode} D110 T8 batch={args.batch}', flush=True)
    samples = []
    for i, (x, y) in enumerate(itertools.islice(loader, args.batches)):
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits = net(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        with torch.no_grad():
            stats = torch.stack([loss, logits.std(dim=1).mean(),
                                 net.conv1.weight.grad.norm(), net.fc[0].weight.grad.norm()])
            if not torch.isfinite(stats).all():
                raise FloatingPointError(f'{mode}: nonfinite loss, output or gradient at batch {i+1}')
            samples.append(stats)
        opt.step()
        functional.reset_net(net)
        if i == 1:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
    torch.cuda.synchronize(device)
    seconds = (time.perf_counter() - start) / (args.batches - 2)
    values = torch.stack(samples).detach().cpu()
    result = dict(mode=mode, batch=args.batch, batches=len(samples),
                  peak_reserved_GiB=round(torch.cuda.max_memory_reserved(device) / 2**30, 2),
                  peak_allocated_GiB=round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                  seconds_per_batch=round(seconds, 4),
                  mean_loss=round(values[:, 0].mean().item(), 6),
                  zero_logit_spread_batches=int((values[:, 1] == 0).sum()),
                  stem_grad_max=values[:, 2].max().item(),
                  head_grad_max=values[:, 3].max().item())
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=['standard', 'or', 'and'])
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--batches', type=int, default=12, help='includes two warm-up batches')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--data', default='./data/CIFAR-10')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.batch < 1 or args.batches < 3 or args.workers < 0:
        parser.error('need batch >= 1, batches >= 3 and workers >= 0')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    training = data_sets(args.data, smoke=False)[0]
    for mode in args.modes:
        probe(args, training, mode)
