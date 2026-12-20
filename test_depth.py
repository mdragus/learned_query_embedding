import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from depth import ARMS, Bank, load_depth, verify_logits
import train_depth as d


class TestDepth(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(440)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.spec = dict(vocab=128,context=128,width=32,heads=4,layers=3)
        self.base = Bank(16,**self.spec)
        self.path = self.root/'selector-1.pt'
        torch.save(self.base.state_dict(),self.path)
        self.ids = torch.randint(128,(4,128))

    def model(self,arm):
        return load_depth(self.spec,self.path,arm,'cpu')

    def test_identity_and_single_decision(self):
        for arm in ARMS:
            m = self.model(arm)
            self.assertEqual(len(m.q_delta),2 if arm in ('query','both') else 0)
            self.assertEqual(len(m.f_delta),3 if arm in ('ffn','both') else 0)
            self.assertTrue(torch.equal(self.base(self.ids),verify_logits(m,self.ids)))
            with patch.object(m,'route',wraps=m.route) as route:
                m(self.ids)
                self.assertEqual(route.call_count,1)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                verify_logits(m,self.ids)

    def test_causality_and_edits(self):
        alt = self.ids.clone()
        alt[:,64:] = (alt[:,64:]+17)%128
        for arm in ARMS[1:]:
            m = self.model(arm)
            before = m(self.ids)
            before.square().mean().backward()
            for p in [*m.q_delta,*m.f_delta,m.router.weight]:
                self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum()>0)
            with torch.no_grad():
                for p in [*m.q_delta,*m.f_delta]:
                    p.normal_(0,.2)
                after = m(self.ids)
                self.assertFalse(torch.equal(before,after))
                self.assertTrue(torch.equal(after[:,:64],m(alt)[:,:64]))

    def test_paired_training(self):
        original = self.path.read_bytes()
        train = torch.randint(128,(3,12,129))
        val = torch.randint(128,(3,3,129))
        idx = torch.from_numpy(d.order(76001,12,4,6))
        rows = []
        for arm in ARMS:
            result = d.run_one(arm,1,self.spec,train,val,idx,self.path,self.root,None,interval=2)
            self.assertEqual([r['step'] for r in result],[0,2,4])
            state = torch.load(self.root/f'{arm}-1.pt',map_location='cpu',weights_only=True)
            m = self.model(arm)
            m.load_state_dict(state,strict=True)
            self.assertFalse(torch.equal(m.token.weight,self.base.token.weight))
            for p in [*m.q_delta,*m.f_delta]:
                self.assertGreater(p.abs().max().item(),0.)
            rows.extend(result)
        d.report(self.root,None,rows)
        with (self.root/'comparison.csv').open() as f:
            summary = list(csv.DictReader(f))
        self.assertEqual(len(summary),48)
        for r in summary:
            if r['step']=='0' or r['arm']=='control':
                self.assertEqual(float(r['pct_vs_control']),0.)
        self.assertEqual(self.path.read_bytes(),original)

    def test_resume(self):
        data = torch.randint(128,(3,8,129))
        idx = torch.from_numpy(d.order(111,8,4,6))
        args = ('both',1,self.spec,data,data,idx,self.path,self.root,None,2)
        save = d.atomic_save
        def interrupt(obj,path):
            save(obj,path)
            raise InterruptedError()
        with patch.object(d,'atomic_save',side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                d.run_one(*args)
        a = d.run_one(*args)
        b = d.run_one(*args)
        self.assertEqual([r['nll'] for r in a],[r['nll'] for r in b])


if __name__=='__main__':
    unittest.main()
