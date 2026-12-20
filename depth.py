"""Use the original causal top-1 decision across the transformer. No extra attention passes."""
import torch
from torch import nn
from torch.nn import functional as F
from train_sweep import Bank

ARMS = ('control', 'query', 'ffn', 'both')


class Depth(Bank):
    def install(self, arm):
        if arm not in ARMS or hasattr(self, 'arm'):
            raise ValueError(arm)
        self.arm = arm
        width = self.token.embedding_dim
        # The first block already has its own learned query. Correct projected Q only in 2..L.
        self.q_delta = nn.ParameterList()
        self.f_delta = nn.ParameterList()
        if arm in ('query', 'both'):
            self.q_delta.extend([nn.Parameter(self.token.weight.new_zeros(self.queries,width))
                                 for _ in range(len(self.blocks)-1)])
        if arm in ('ffn', 'both'):
            self.f_delta.extend([nn.Parameter(self.token.weight.new_zeros(self.queries,4*width))
                                 for _ in self.blocks])
        return self

    def forward(self, ids):
        if self.arm == 'control':
            return super().forward(ids)
        b,t = ids.shape
        pos = self.position.weight[None,:t]
        tok = self.token(ids)
        hard, probs = self.route(tok)
        gates = hard + (probs - probs.detach())
        if self.training:
            self.balance_loss = self.queries*(hard.mean((0,1))*probs.mean((0,1))).sum()
        with torch.autocast(tok.device.type, enabled=False):
            first = gates @ self.prompt[:,0].float()
        x = tok + pos
        for i,block in enumerate(self.blocks):
            norm = block.norm(x)
            q = block.q(block.norm(first+pos) if i==0 else norm)
            if i and len(self.q_delta):
                q = q + (gates @ self.q_delta[i-1]).to(q.dtype)
            k,v = block.kv(norm).chunk(2,dim=-1)
            def split(a):
                return a.reshape(b,t,block.heads,-1).transpose(1,2)
            y = F.scaled_dot_product_attention(split(q),split(k),split(v),is_causal=True)
            x = x + block.out(y.transpose(1,2).reshape(b,t,-1))
            if len(self.f_delta):
                ln, up, act, down = block.ffn
                z = act(up(ln(x)))
                # z*(1+delta), avoiding rounding the small delta away before multiplication.
                delta = (gates @ self.f_delta[i]).to(z.dtype)
                x = x + down(torch.addcmul(z,z,delta))
            else:
                x = x + block.ffn(x)
        return F.linear(self.norm(x),self.token.weight)


def load_depth(spec, path, arm, device):
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    with torch.device('meta'):
        model = Depth(16, **spec)
    model.load_state_dict(state, strict=True, assign=True)
    return model.install(arm).to(device)


@torch.no_grad()
def verify_logits(model, ids):
    model.eval()
    expected = Bank.forward(model, ids)
    actual = model(ids)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    if not torch.isfinite(actual).all().item():
        raise ValueError('Nonfinite initial predictions')
    model.train()
    return actual
