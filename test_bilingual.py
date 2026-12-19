from unittest import TestCase

import numpy as np
import torch
from torch.nn import functional as F

from bilingual import ARMS, BilingualGPT, schedule
from model import GPT


def build(arm):
    torch.manual_seed(7)
    return BilingualGPT(35,12,16,2,2,arm)


class TestBilingual(TestCase):
    def setUp(self):
        self.x=torch.tensor([[1,2,3,4,5],[1,2,3,4,5]])
        self.labels=torch.tensor([0,1])

    def test_matched_initialization(self):
        torch.manual_seed(7)
        ref=GPT(35,12,16,2,2,"query")
        expected=ref(self.x)
        sizes=[]
        for arm in ARMS:
            m=build(arm)
            sizes.append(sum(p.numel() for p in m.parameters()))
            torch.testing.assert_close(m(self.x,self.labels),expected)
        self.assertEqual(sizes,[sizes[0],sizes[0]+16,sizes[0]+16])

    def test_language_only_changes_first_query_input(self):
        m=build("routed")
        with torch.no_grad():
            m.prompt[1].neg_()
        captured={}
        for name in ("q","kv"):
            def save(layer,inputs,outputs,key=name):
                captured[key]=inputs[0].detach()
            getattr(m.blocks[0],name).register_forward_hook(save)
        logits=m(self.x,self.labels)
        torch.testing.assert_close(*captured["kv"].unbind())
        self.assertFalse(torch.equal(*captured["q"].unbind()))
        # At position zero attention is necessarily 1, independent of the query.
        torch.testing.assert_close(logits[0,0],logits[1,0])
        self.assertGreater((logits[0,1:]-logits[1,1:]).abs().max().item(),1e-8)
        torch.testing.assert_close(logits.flip(0),m(self.x,self.labels.flip(0)))
        torch.testing.assert_close(logits[:,:3],m(self.x[:,:3],self.labels))

    def test_route_gradients(self):
        for label in (0,1):
            m=build("routed")
            logits=m(self.x[:1,:-1],torch.tensor([label]))
            F.cross_entropy(logits[0],self.x[0,1:]).backward()
            self.assertGreater(m.prompt.grad[label].norm().item(),0)
            self.assertEqual(m.prompt.grad[1-label].norm().item(),0)
            self.assertGreater(m.blocks[0].q.weight.grad.norm().item(),0)

    def test_balanced_schedule(self):
        rows=schedule(2,10,5,2)
        np.testing.assert_array_equal(rows,schedule(2,10,5,2))
        for i in (0,1):
            np.testing.assert_array_equal(np.sort(rows[:,i,:].ravel()),np.arange(10))
