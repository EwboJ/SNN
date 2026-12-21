import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from spikingjelly.clock_driven import functional
from ADD_ResNet110 import BasicBlock, SorResNet
from corridor_infer import Activity, write_csv
from corridor_report import metrics, report


class ReportTests(unittest.TestCase):
    def test_counts(self):
        net = SorResNet(BasicBlock, [2, 2, 2], T=3, base_channels=4,
                        neuron_type='EARLY_APLIF', residual_mode='inner_xor').eval()
        with torch.no_grad():
            monitor = Activity(net)
            for _ in range(2):
                net(torch.randn(2, 3, 8, 8))
                functional.reset_net(net)
            rows, stats = monitor.finish(4, 6)
        self.assertEqual(stats['nonbinary'], 0)
        self.assertEqual(len([r for r in rows if r['kind']=='merge']), 4)
        self.assertEqual(rows[0]['elements'], 4*3*4*8*8)
        self.assertEqual(stats['spikes_per_frame']*4, stats['spikes'])

    def test_macro(self):
        records = [dict(label=x,pred=y) for x,y in [(0,0),(0,1),(1,1),(2,2)]]
        stats, labels, matrix = metrics(records)
        self.assertEqual(matrix, [[1,1,0],[0,1,0],[0,0,1]])
        self.assertEqual(stats['accuracy'], .75)
        self.assertEqual(labels[0]['recall'], .5)
        self.assertAlmostEqual(stats['macro_f1'], 7/9)

    def test_cohort(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for mode, seed, errors in [('none',42,6),('inner_xor',42,3),('or',42,4),
                                       ('xor_or',42,2),('sum',42,1),('or',43,10)]:
                path = root/'runs'/f'{mode}_{seed}'
                path.mkdir(parents=True)
                frames = [dict(run=f'r{i%8}',image=str(i), label=i%3, pred=(i+int(i<errors))%3,
                               phase='Turn', t_rel_ms=i, timestamp_ns=i) for i in range(1223)]
                write_csv(path/'frames.csv', frames)
                accuracy = 1-errors/1223
                stat = dict(seed=seed,mode=mode,neuron='EARLY_APLIF',T=4,batch=16,
                            recorded=accuracy,accuracy=accuracy,data_id='test',hardware='cpu',
                            torch_version='test',eval_batch=16,spike_rate=.1,spikes_per_frame=4,
                            nonbinary=0,ms_per_frame=10)
                (path/'stats.json').write_text(json.dumps(stat))
            report(root)
            def load(name):
                with (root/name).open(encoding='utf-8-sig') as f:
                    return list(csv.DictReader(f))
            self.assertEqual(len(load('disagreements.csv')), 3)
            self.assertAlmostEqual(float(load('components.csv')[0]['interaction']), -1/1223)
            self.assertEqual(len(load('paired.csv')),4)
            self.assertEqual(len(load('trajectories.csv')),48)
            self.assertNotIn('/*DATA*/',(root/'index.html').read_text(encoding='utf8'))
            self.assertTrue(next(r for r in load('grouped.csv') if r['mode']=='or')['accuracy_sd'])
            stat['data_id'] = 'other'
            (path/'stats.json').write_text(json.dumps(stat))
            with self.assertRaises(ValueError):
                report(root)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
