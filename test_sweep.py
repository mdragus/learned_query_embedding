import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_sweep as sw
from query_selector import QuerySelector


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(vocab=41, width=16, heads=2, layers=2, context=128)

    def test_control_and_backbone(self):
        torch.manual_seed(3)
        ref = QuerySelector(**self.spec)
        ids = torch.randint(41, (3,128))
        for n in (4, *sw.COUNTS):
            torch.manual_seed(3)
            m = sw.Bank(n, **self.spec)
            for name, p in ref.state_dict().items():
                if n == 4 or name not in ("prompt", "router.weight"):
                    self.assertTrue(torch.equal(p, m.state_dict()[name]))
            if n == 4:
                torch.testing.assert_close(m(ids), ref(ids), rtol=0, atol=0)
                torch.testing.assert_close(m.balance_loss, ref.balance_loss)
            with torch.device("meta"):
                full = sw.Bank(n, **sw.SPEC)
            self.assertEqual(sum(p.numel() for p in full.parameters()),353855488+3072*n)
            hard, _ = m.route(m.token(ids))
            self.assertEqual(hard.size(-1), n)
            self.assertTrue((hard.sum(-1)==1).all())
            torch.testing.assert_close(m(ids)[:,:28],m(ids[:,:28]))
            m(ids).square().mean().backward()
            self.assertGreater(m.router.weight.grad.norm().item(), 0.)

    def test_training_and_profiles(self):
        data = torch.randint(41,(3,4,129))
        cfg = dict(model=self.spec,steps=2,interval=2,batch=6,balance=.01)
        for n in sw.COUNTS:
            with TemporaryDirectory() as tmp:
                d = Path(tmp)
                sw.train_one(cfg,1,"selector",data,data,torch.from_numpy(sw.order(1,4,2,6)),d,None,
                             factory=lambda spec, arm: sw.Bank(n,**spec))
                last, = sw.read(d/"selector-1.jsonl")
                sw.profile(n,self.spec,d/"selector-1.pt",data,6,last,d/"routes",str)
                slices = json.loads((d/"routes.json").read_text())["slices"]
                pooled = slices["balanced_last64"]
                self.assertEqual(len(pooled["counts"]),n)
                self.assertEqual(sum(pooled["counts"]),3*4*64)
                self.assertLessEqual(pooled["effective"],pooled["active"]+.00001)
                arrays = np.load(d/"routes.npz")
                np.testing.assert_array_equal(arrays["py_token"],data[2,:,:-1].numpy())
                self.assertLess(arrays["py_query"].max(),n)

    def test_compare_only_matched_seeds(self):
        rows=[dict(bank=n,seed=s,step=1,nll=dict(en=x,es=x,py=x))
              for n,s,x in ((0,1,1.),(0,2,3.),(4,1,1.),(4,2,2.),(16,1,.95))]
        with TemporaryDirectory() as d:
            path=Path(d)/"test.csv"
            sw.comparison(rows,path)
            with path.open() as f:
                line=list(csv.DictReader(f))[-1]
            self.assertEqual(line["seeds"],"[1]")
            self.assertAlmostEqual(float(line["pct_vs_q4"]),100*np.expm1(-.05))
            self.assertAlmostEqual(float(line["pct_vs_standard"]),100*np.expm1(-.05))
