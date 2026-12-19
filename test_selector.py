import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
from query_selector import model_for
from train_large import SPEC, order, train_one


class SelectorTests(TestCase):
    def setUp(self):
        self.spec = dict(vocab=32, context=128, width=16, heads=2, layers=2)
        torch.manual_seed(7)
        self.model = model_for(self.spec,"selector")
        self.ids = torch.randint(32,(4,128))

    def test_shared_initialization(self):
        torch.manual_seed(7)
        reference = model_for(self.spec,"mean")
        for key,value in reference.state_dict().items():
            torch.testing.assert_close(value,self.model.state_dict()[key])
        with torch.device("meta"):
            full = model_for(SPEC,"selector")
        self.assertEqual(sum(p.numel() for p in full.parameters()),353859584+8192)

    def test_hard_causal_selection(self):
        m = self.model
        x = self.ids
        hard,_ = m.route(m.token(x))
        torch.testing.assert_close(hard.sum(-1),torch.ones_like(x,dtype=torch.float))
        self.assertTrue(((hard==1)|(hard==0)).all())
        out = m(x)
        torch.testing.assert_close(out[:,:31],m(x[:,:31]))
        # Explicitly index the selected prompt before attention.
        pos = m.position.weight[None]
        z = m.blocks[0](m.token(x)+pos,query=m.prompt[hard.argmax(-1),0]+pos)
        z = m.blocks[1](z)
        torch.testing.assert_close(out,torch.nn.functional.linear(m.norm(z),m.token.weight))

    def test_task_gradient_alone_reaches_router(self):
        self.model(self.ids).square().mean().backward()
        for p in [self.model.router.weight,self.model.prompt]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(),0)

    def test_training_and_usage(self):
        cfg=dict(model=self.spec,batch=6,steps=2,interval=2,balance=.01)
        data=torch.randint(32,(3,4,129))
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            train_one(cfg,1,"selector",data,data,torch.from_numpy(order(1,4,2,6)),
                      out,None,factory=model_for)
            self.model.load_state_dict(torch.load(out/"selector-1.pt",weights_only=True))
            row=json.loads((out/"selector-1.jsonl").read_text())
            self.assertEqual(set(row["nll"]),{"en","es","py"})
            self.assertEqual(len(row["route_share"]),6)
            for v in row["route_share"].values():
                self.assertAlmostEqual(sum(v),1.)
