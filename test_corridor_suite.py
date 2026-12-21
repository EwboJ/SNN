from pathlib import Path
import unittest

import torch
from torch import nn

from ADD_ResNet110 import BasicBlock
from corridor_queue import STAGES, command


class CorridorTests(unittest.TestCase):
    def test_components(self):
        # Exercise both gates independently on all input pairs.
        x = torch.tensor([0., 0., 1., 1.])
        branch = torch.tensor([0., 1., 0., 1.])
        for mode, expected in {'none': '0101', 'or': '0111', 'inner_xor': '0110',
                               'xor_or': '0111'}.items():
            block = BasicBlock(1, 1, residual_mode=mode)
            block.conv1 = nn.Identity()
            block.bn1 = nn.Identity()
            block.sn1 = nn.Identity()
            block.conv2 = nn.Identity()
            block.bn2 = nn.Identity()
            block.sn2 = nn.Identity()
            with block.sn1.register_forward_hook(lambda *_: branch):
                self.assertEqual(block(x).tolist(), list(map(int, expected)))
                seen = []
                with block.conv2.register_forward_pre_hook(lambda m, inputs: seen.append(inputs[0])):
                    block(x)
                self.assertEqual(seen[0].tolist(), [0., 1., 1., 0.] if mode in ('inner_xor', 'xor_or')
                                 else branch.tolist())
                with block.sn2.register_forward_hook(lambda m, i, y: 1 - y):
                    target = {'none': '1010', 'or': '1011', 'inner_xor': '1001',
                              'xor_or': '1011'}[mode]
                    self.assertEqual(block(x).tolist(), list(map(int, target)))
            with block.sn1.register_forward_hook(lambda *_: branch), \
                    block.sn2.register_forward_hook(lambda m, i, y: y * 0):
                self.assertEqual(block(x).tolist(), x.tolist() if mode in ('or','xor_or') else [0.] * 4)

    def test_plan(self):
        jobs = sum(STAGES.values(), [])
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len(set(jobs)), 12)
        self.assertEqual({m for s, n, m in jobs if s == 42}, {'none', 'inner_xor'})
        for job in jobs:
            cmd = command(Path('data'), Path('out'), *job)
            for flag, expected in [('-epochs', '81'), ('-b','16'), ('--img_h','48'),
                                   ('--img_w','64'), ('-T','4'), ('--seed',str(job[0]))]:
                self.assertEqual(cmd[cmd.index(flag)+1], expected)


if __name__ == '__main__':
    unittest.main()
