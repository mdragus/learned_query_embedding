import unittest
import torch
from prepare_infill import infill
from parallel_queries import task_loss


class InfillTests(unittest.TestCase):
    def test_spans(self):
        x = infill(list(range(127)))
        self.assertEqual(x[31:65], [50257]+list(range(95,127))+[50258])
        self.assertEqual(x[:31]+x[65:]+x[32:64], list(range(127)))

    def test_mask_and_weight(self):
        logits = torch.zeros(6,128,5,requires_grad=True)
        task_loss(logits,torch.zeros(6,129,dtype=torch.long),3).backward()
        grad = logits.grad.abs().view(3,2,128,5)
        self.assertEqual(grad[2,:,:64].sum(),0)
        totals = grad.sum((1,2,3))
        torch.testing.assert_close(totals,totals[0].expand_as(totals))
