import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import json
import ablation
import numpy as np
import torch
from spikingjelly.clock_driven import functional

from ablation import Activity, DEPTHS, NEURONS, split_indices
from ADD_ResNet110 import MODES, BasicBlock, Bottleneck, SorResNet, spike_merge
from neuron_model import build_neuron


class AblationTests(unittest.TestCase):
    def test_split(self):
        labels = np.repeat(np.arange(10), 5000)
        train, val = split_indices(labels)
        self.assertEqual((len(train), len(val)), (45000, 5000))
        self.assertEqual(len(np.union1d(train, val)), 50000)
        np.testing.assert_array_equal(np.bincount(labels[val]), [500] * 10)
        np.testing.assert_array_equal(val, split_indices(labels)[1])

    def test_leak(self):
        n = build_neuron('EARLY_APLIF', init_tau=3.)()
        n.v = torch.tensor([.25])
        n.neuronal_charge(torch.tensor([1.]))
        torch.testing.assert_close(n.v, torch.tensor([.5 - .3 * np.exp(-.75)]).float())
        n.v.sum().backward()
        self.assertTrue(torch.isfinite(n.w.grad))

    def test_truth_table(self):
        a = torch.tensor([0., 0., 1., 1.])
        b = torch.tensor([0., 1., 0., 1.])
        for mode, expected in dict(none='0101', sum='0112', iand='0010',
                                   xor='0110', ADD='0111', xor_or='0111',
                                   **{'and': '0001', 'or': '0111'}).items():
            self.assertEqual(spike_merge(a, b, mode).tolist(), list(map(int, expected)))

    def test_blocks(self):
        torch.set_num_threads(2)
        x = torch.randn(2, 3, 8, 8)
        for block in (BasicBlock, Bottleneck):
            for mode in MODES:
                net = SorResNet(block, [2, 2, 2], T=2, base_channels=4,
                                neuron_type='EARLY_APLIF', residual_mode=mode)
                y = net(x)
                y.sum().backward()
                self.assertTrue(torch.isfinite(net.conv1.weight.grad).all())
                functional.reset_net(net)
            for mode in ('ADD', 'xor_or' if block is BasicBlock else 'or'):
                torch.manual_seed(42)
                net = SorResNet(block, [2, 2, 2], T=2, base_channels=4, residual_mode=mode)
                if mode == 'ADD':
                    ref = net(x)
                else:
                    torch.testing.assert_close(net(x), ref)

    def test_resume_and_evaluation(self):
        data = torch.utils.data.TensorDataset(torch.randn(4, 3, 8, 8), torch.arange(4))
        args = SimpleNamespace(workers=0, device='cpu', batch=2, epochs=1, until_epoch=None,
                               resume=False, smoke=False, data='unused')
        cfg = dict(seed=42, neuron='EARLY_APLIF', mode='or', depth=44,
                   T=2, criterion='cross_entropy')
        def tiny(*args, **kwargs):
            return SorResNet(Bottleneck, [2, 2, 2], base_channels=4, **kwargs)
        with TemporaryDirectory() as d, patch.object(ablation, 'SorResNet', tiny), \
                patch.object(ablation.datasets, 'CIFAR10', return_value=data) as test:
            path = Path(d) / 'trial'
            ablation.run(args, (data, data, None), cfg, path)
            test.assert_called_once_with('unused', train=False, transform=None)
            metrics = json.loads((path / 'metrics.json').read_text())
            self.assertIsInstance(metrics['loss'], float)
            self.assertEqual(metrics['n'], 4)
            self.assertEqual(metrics['split'], 'test')
            args.resume = True
            ablation.run(args, (data, data, None), cfg, path)
            self.assertEqual(test.call_count, 1)
            with self.assertRaises(ValueError):
                ablation.run(args, (data, data, None), dict(cfg, seed=43), path)
            (path / 'metrics.json').unlink()
            with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError):
                ablation.run(args, (data, data, None), cfg, path)
            ablation.summary(Path(d))
            self.assertTrue((Path(d) / 'summary.csv').exists())

    def test_pause_then_resume(self):
        data = torch.utils.data.TensorDataset(torch.randn(4, 3, 8, 8), torch.arange(4))
        args = SimpleNamespace(workers=0, device='cpu', batch=2, epochs=2, until_epoch=1,
                               resume=True, smoke=False, data='unused')
        cfg = dict(seed=42, neuron='EARLY_APLIF', mode='standard', depth=44, T=2, epochs=2)
        def tiny(*args, **kwargs):
            return SorResNet(Bottleneck, [2, 2, 2], base_channels=4, **kwargs)
        with TemporaryDirectory() as d, patch.object(ablation, 'SorResNet', tiny), \
                patch.object(ablation.datasets, 'CIFAR10', return_value=data) as test:
            path = Path(d) / 'staged'
            for _ in range(2):
                ablation.run(args, (data, data, None), cfg, path)
                self.assertEqual(len(json.loads((path / 'history.json').read_text())), 1)
                self.assertFalse((path / 'metrics.json').exists())
                test.assert_not_called()
            args.until_epoch = None
            ablation.run(args, (data, data, None), cfg, path)
            test.assert_called_once()
            other = Path(d) / 'continuous'
            ablation.run(args, (data, data, None), cfg, other)
            staged = torch.load(path / 'latest.pt', weights_only=True)
            continuous = torch.load(other / 'latest.pt', weights_only=True)
            self.assertEqual(len(staged['history']), 2)
            torch.testing.assert_close(staged, continuous, rtol=0, atol=0)

    def test_activity(self):
        for name in NEURONS:
            net = SorResNet(Bottleneck, [2, 2, 2], T=3, base_channels=4,
                            neuron_type=name, residual_mode='xor_or', neuron_kwargs={'beta': 1.2})
            monitor = Activity(net)
            net(torch.randn(2, 3, 8, 8))
            self.assertEqual(monitor.sizes['spike/sn'], 3 * 2 * 4 * 8 * 8)
            self.assertEqual(monitor.finish(2)['nonbinary'], 0)
        for depth, layers in DEPTHS.items():
            self.assertEqual(depth, 3 * sum(layers) + 2)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
