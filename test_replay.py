import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import train_replay as p
from train_recall import adapt, build


class ReplayTest(unittest.TestCase):
    def test_train_only_balanced(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i,t in enumerate(p.TASKS):
                rows = np.arange(1600)[:,None] + 2000*i
                np.save(Path(tmp)/f'{t}-train.npy', np.tile(rows,(1,129)))
            x, ids = p.windows(1,719,Path(tmp),1600)
            self.assertEqual(x.shape,(719,6,129))
            np.testing.assert_array_equal(x,p.windows(1,719,Path(tmp),1600)[0])
            for i in range(3):
                self.assertEqual(len(np.unique(ids[:,i])),1438)
                np.testing.assert_array_equal(x[:,2*i:2*i+2,0],ids[:,i]+2000*i)
            self.assertAlmostEqual(719*768/(719*768+368000*6),.2,delta=.0001)

    def test_mixed_gradients(self):
        torch.manual_seed(9)
        data = dict(seen=torch.randint(128,(8,6)), y=torch.arange(8), order=torch.arange(8))
        old = torch.randint(128,(1,6,129))
        for arm in p.ARMS:
            with self.subTest(arm=arm):
                m = build(arm, dict(vocab=128,context=128,width=32,heads=4,layers=2))
                ref = copy.deepcopy(m)
                fact = F.cross_entropy(ref(data['seen'])[:,-1],data['y'])
                fact = fact + .01*getattr(ref,'balance_loss',0)
                z = ref(old[0,:,:-1])
                ce = F.cross_entropy(z.transpose(1,2),old[0,:,1:],reduction='none')
                prior = (ce[:2].mean()+ce[2:4].mean()+ce[4:,64:].mean())/3
                prior = prior + .01*getattr(ref,'balance_loss',0)
                (.8*fact + .2*prior).backward()
                grads = []
                def capture(params,*args,**kwargs):
                    grads.extend(q.grad.detach().clone() for q in params)
                with patch('torch.nn.utils.clip_grad_norm_',side_effect=capture):
                    adapt(m,data,replay=old,replay_weight=.2)
                self.assertEqual(len(grads),len(list(ref.parameters())))
                for grad,param in zip(grads,ref.parameters()):
                    torch.testing.assert_close(grad,param.grad,atol=1e-6,rtol=1e-4)
                with self.assertRaises(ValueError):
                    adapt(m,data,batch=4,replay=old,replay_weight=.2)


if __name__ == '__main__':
    unittest.main()
