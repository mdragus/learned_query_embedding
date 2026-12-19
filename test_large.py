import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from prepare_large import TRAIN, windows
import train_large as t


class LargeTests(unittest.TestCase):
    def test_scale(self):
        with torch.device("meta"):
            counts = [sum(p.numel() for p in t.model_for(t.SPEC, arm).parameters())
                      for arm in t.ARMS]
        self.assertEqual(counts,[353856512,353859584,357005312])
        self.assertAlmostEqual(t.rate(800),2e-4)
        self.assertAlmostEqual(t.rate(t.STEPS),2e-5)

    def test_no_replacement(self):
        ids = t.order(1,TRAIN,t.STEPS,t.BATCH)
        self.assertEqual(ids.shape,(20480,3,16))
        for i in range(3):
            np.testing.assert_array_equal(np.sort(ids[:,i].ravel()),np.arange(TRAIN))
        self.assertEqual(list(windows(list(range(254)),True))[1][65:], list(range(158,222)))

    def test_resume_and_probe(self):
        cfg = dict(model=dict(vocab=17,context=128,width=8,heads=2,layers=2),
                   batch=6,steps=4,interval=2)
        train = torch.randint(17,(3,8,129))
        val = train[:,:2]
        order = torch.from_numpy(t.order(1,8,4,6))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def run():
                t.train_one(cfg,1,"mean",train,val,order,root,None)
                return torch.load(root/"mean-1.pt",weights_only=True)
            baseline = run()
            (root/"mean-1.pt").unlink()
            with patch.object(t,"backup",side_effect=InterruptedError), self.assertRaises(InterruptedError):
                run()
            self.assertTrue((root/"resume.pt").exists())
            resumed = run()
            self.assertFalse((root/"resume.pt").exists())
            for name in baseline:
                torch.testing.assert_close(baseline[name],resumed[name],rtol=0,atol=0)
            rows = t.ablate(cfg,1,"mean",root,val)
            self.assertEqual(len(rows),4)
            self.assertTrue(all(math.isfinite(v) for r in rows for v in r["delta_nll"].values()))
