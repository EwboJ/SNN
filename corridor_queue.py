"""Run the 12 remaining corridor comparisons serially, in priority order."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

STAGES = {
    'components': [(42, 'EARLY_APLIF', m) for m in ('none', 'inner_xor')],
    'residuals': [(s, 'EARLY_APLIF', m) for s in (43, 44) for m in ('or', 'xor_or', 'sum')],
    'neurons': [(s, n, 'xor_or') for s in (43, 44) for n in ('PLIF', 'LIF')],
}
PREFIX = 'corridor_task_action3_balanced_'


def check_data(root):
    from datasets.corridor_task_dataset import CorridorTaskDataset
    expected = {'train': (2025, 2804, 1807), 'val': (411, 590, 354), 'test': (414, 469, 340)}
    for split, counts in expected.items():
        ds = CorridorTaskDataset(str(root / split), print_stats=False)
        if Counter(ds.labels) != Counter(dict(enumerate(counts))):
            raise ValueError(f'Unexpected {split} labels: {Counter(ds.labels)}')


def command(root, base, seed, neuron, mode):
    return [sys.executable, '-u', str(Path(__file__).with_name('train.py')),
            '--task_root', str(root), '-out_dir', str(base / 'base'),
            '--neuron_type', neuron, '--residual_mode', mode, '--seed', str(seed),
            *('--dataset corridor_task --task_name action3_balanced --task_num_classes 3 '
              '--encoding rate --init_tau 2.0 --base_channels 32 --corridor_layers 18,18,18 '
              '--img_h 48 --img_w 64 --class_balance weighted_sampler --spike_lambda 0.001 '
              '-target_rate 0.1 -T 4 -b 16 -epochs 81 -j 4 -device cuda:0 -opt Adam '
              '-lr 0.002 -lr_scheduler StepLR -step_size 40 -gamma 0.1 '
              '-enable_tensorboard --final_test').split()]


def completed(path, seed, neuron, mode):
    f = path / 'final_test_metrics.json'
    if not f.exists():
        return False
    result = json.loads(f.read_text(encoding='utf8'))
    expected = dict(seed=seed, neuron_type=neuron, residual_mode=mode, T=4,
                    img_h=48, img_w=64, task_name='action3_balanced')
    if (result['test_samples'] != 1223 or result.get('best_epoch') is None
            or not (path / 'best_model.ckpt').is_file()
            or not (path / 'final_model.ckpt').is_file()
            or any(result['config'].get(k) != v for k, v in expected.items())):
        raise ValueError(f'Inconsistent run: {path}')
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['all', *STAGES], default='all')
    p.add_argument('--root', type=Path, default=Path('../SNN/data/stage1/action3_balanced_v1'))
    p.add_argument('--out', type=Path, default=Path('checkpoints/corridor_ablation'))
    p.add_argument('--run', action='store_true', help='otherwise list only')
    p.add_argument('--resume', action='store_true', help='resume interrupted jobs from saved epochs')
    args = p.parse_args()
    if args.run:
        check_data(args.root)
    for stage, jobs in STAGES.items():
        if args.stage not in ('all', stage):
            continue
        for seed, neuron, mode in jobs:
            base = args.out / f'seed{seed}'
            path = base / 'corridor_task' / f'{PREFIX}{neuron}_{mode}_T4'
            cmd = command(args.root.resolve(), base, seed, neuron, mode)
            record = base / 'logs' / (path.name + '.json')
            if record.exists() and json.loads(record.read_text()) != cmd[3:]:
                raise ValueError(f'Changed job configuration: {record}')
            if completed(path, seed, neuron, mode):
                print('Completed', path)
                continue
            print(stage, path, flush=True)
            if not args.run:
                continue
            if (args.out / 'PAUSE').exists():
                print('PAUSE found. Stopping before next run.')
                return
            record.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if not args.resume or not record.exists():
                    raise ValueError(f'Check existing run before resuming: {path}')
                import torch
                options = []
                for ck in [*path.glob('checkpoint_epoch_*.ckpt'), path / 'best_model.ckpt',
                           path / 'final_model.ckpt']:
                    if ck.exists():
                        state = torch.load(ck, map_location='cpu', weights_only=True)
                        if state['config']['exp_name'] != path.name or state['args']['seed'] != seed:
                            raise ValueError(f'Mismatched checkpoint: {ck}')
                        options.append((state['epoch'], ck))
                if not options or not (path / 'best_model.ckpt').is_file():
                    raise RuntimeError(f'No safe checkpoint. Preserve and rename incomplete folder: {path}')
                cmd.extend(['-resume', str(max(options)[1])])
            else:
                record.write_text(json.dumps(cmd[3:]), encoding='utf8')
            log = record.with_suffix('.log')
            print('Training. Log:', log, flush=True)
            with log.open('a', encoding='utf8') as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
            if not completed(path, seed, neuron, mode):
                raise RuntimeError(f'Missing final results: {path}')
            print('Finished', path, flush=True)


if __name__ == '__main__':
    main()
