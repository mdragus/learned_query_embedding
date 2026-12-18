import unittest

import torch
from torch.nn import functional as F

from model import GPT, MODES


def make_model(mode):
    torch.manual_seed(42)
    return GPT(31, 12, 16, 2, 2, mode)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])

    def test_matching_initialization(self):
        reference = make_model("baseline").state_dict()
        for mode in MODES[1:]:
            state = make_model(mode).state_dict()
            self.assertEqual(set(state) - set(reference), {"prompt"})
            for key, tensor in reference.items():
                self.assertTrue(torch.equal(tensor, state[key]))

    def test_causal_and_batch_independent(self):
        for mode in MODES:
            model = make_model(mode)
            logits = model(self.ids)
            for i in range(self.ids.size(0)):
                for t in range(1, self.ids.size(1) + 1):
                    single = model(self.ids[i:i+1, :t])
                    torch.testing.assert_close(single[0, -1], logits[i, t-1])

    def test_query_and_kv_sources(self):
        for mode in MODES:
            model = make_model(mode)
            block = model.blocks[0]
            seen = {}
            for name in ("q", "kv"):
                def record(module, inputs, output, name=name):
                    seen[name] = inputs[0].detach()
                getattr(block, name).register_forward_hook(record)
            model(self.ids)
            pos = model.position.weight[None, :self.ids.size(1)]
            content = block.norm(model.token(self.ids) + pos)
            torch.testing.assert_close(seen["kv"], content)
            expected = block.norm(model.prompt + pos) if mode in ("query", "both") else content
            torch.testing.assert_close(seen["q"], expected)

    def test_direct_residual_path(self):
        for mode in MODES:
            model = make_model(mode)
            # With the first attention output zeroed there is no other token path.
            with torch.no_grad():
                model.blocks[0].out.weight.zero_()
            a, b = model(self.ids)
            if mode in ("residual", "both"):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
            else:
                self.assertGreater((a - b).abs().max().item(), 1e-3)

    def test_gradients(self):
        for mode in MODES:
            model = make_model(mode)
            logits = model(self.ids[:, :-1])
            F.cross_entropy(logits.flatten(0, 1), self.ids[:, 1:].flatten()).backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(param.grad.abs().sum().item(), 0, name)


if __name__ == "__main__":
    unittest.main()
