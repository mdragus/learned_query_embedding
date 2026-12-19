import unittest
import torch
from torch.nn import functional as F
from model import GPT
from parallel_queries import ParallelGPT


class ParallelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.ids = torch.randint(31,(3,9))
        self.model = ParallelGPT(31,9,16,2,2)

    def test_matches_loop_including_backward(self):
        m = self.model
        b = m.blocks[0]
        pos = m.position.weight[None]
        x = m.token(self.ids)+pos
        def split(z):
            return z.reshape(-1,9,2,8).transpose(1,2)
        k,v = map(split,b.kv(b.norm(x)).chunk(2,-1))
        ys = []
        for prompt in m.prompt:
            q = split(b.q(b.norm(prompt+pos)))
            weights = (q@k.transpose(-1,-2))/(8**.5)
            mask = torch.ones(9,9,dtype=torch.bool).triu(1)
            y = weights.masked_fill(mask,-torch.inf).softmax(-1)@v
            ys.append(y.transpose(1,2).reshape(3,9,16))
        x = x+b.out(torch.cat(ys,-1))
        x = b.ffn(x)+x
        ref = F.linear(m.norm(m.blocks[1](x)),m.token.weight)
        out = m(self.ids)
        torch.testing.assert_close(out,ref)
        params = list(m.parameters())
        weight = torch.randn_like(out)
        a = torch.autograd.grad((out*weight).sum(),params)
        r = torch.autograd.grad((ref*weight).sum(),params)
        torch.testing.assert_close(a,r,atol=2e-5,rtol=2e-4)
        self.assertTrue((a[params.index(m.prompt)].flatten(1).norm(dim=1)>0).all())

    def test_causality_and_isolation(self):
        for merge in ("concat","mean"):
            m = ParallelGPT(31,9,16,2,2,merge=merge)
            output = m(self.ids)
            torch.testing.assert_close(output[1:2,:5],m(self.ids[1:2,:5]))

    def test_single_and_initialization(self):
        torch.manual_seed(4)
        ref = GPT(31,9,16,2,2,"query")
        for count in (1,4):
            torch.manual_seed(4)
            m = ParallelGPT(31,9,16,2,2,queries=count)
            if count==1:
                torch.testing.assert_close(ref(self.ids),m(self.ids),rtol=0,atol=0)
            else:
                for key,w in ref.state_dict().items():
                    if key not in ("prompt","blocks.0.out.weight"):
                        torch.testing.assert_close(w,m.state_dict()[key],rtol=0,atol=0)
                torch.testing.assert_close(m.prompt[:1],ref.prompt)
                with torch.no_grad():
                    m.prompt.copy_(ref.prompt.expand_as(m.prompt))
                    m.blocks[0].out.weight.copy_(ref.blocks[0].out.weight.repeat(1,4)/4)
                torch.testing.assert_close(ref(self.ids),m(self.ids))
