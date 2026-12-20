import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import math
import torch
from train_standard import standard, train_one, report, order, SPEC
from query_selector import QuerySelector


class StandardTests(unittest.TestCase):
    def test_standard(self):
        with torch.device('meta'):
            model = standard(SPEC, 'standard')
        self.assertEqual(sum(p.numel() for p in model.parameters()), 353855488)
        spec = dict(vocab=32, width=16, context=128, heads=2, layers=2)
        for seed in [1, 2, 3]:
            torch.manual_seed(seed)
            m = standard(spec, 'standard')
            torch.manual_seed(seed)
            target = QuerySelector(**spec).state_dict()
            self.assertEqual(set(target) - set(m.state_dict()), {'prompt','router.weight'})
            for k,v in m.state_dict().items():
                torch.testing.assert_close(v, target[k], atol=0, rtol=0)
            ids = torch.randint(32, (2,128))
            self.assertEqual(m.mode, 'baseline')
            torch.testing.assert_close(m(ids)[:,:40], m(ids[:,:40]))

    def test_smoke(self):
        spec = dict(vocab=32, width=16, context=128, heads=2, layers=2)
        cfg = dict(model=spec, steps=2, batch=6, interval=2, balance=0.)
        data = torch.randint(32,(3,4,129))
        with TemporaryDirectory() as tmp:
            train_one(cfg,1,'standard',data,data,torch.from_numpy(order(1,4,2,6)),
                      Path(tmp),None,factory=standard)
            row = json.loads((Path(tmp)/'standard-1.jsonl').read_text())
            self.assertEqual(set(row['nll']),{'en','es','py'})
            self.assertTrue(all(math.isfinite(v) for v in row['nll'].values()))
            other = dict(row, arm='selector', nll={k:v+math.log(.99) for k,v in row['nll'].items()})
            self.assertTrue(report([row,other],[1]).strip().endswith('-1.000 -1.000'))
