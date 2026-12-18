"""A causal language model with independent first-layer query and skip switches."""
import torch
from torch import nn
from torch.nn import functional as F


MODES = ("baseline", "query", "residual", "both")


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x, query=None, residual=None):
        batch, length, width = x.shape

        def split(t):
            return t.reshape(t.size(0), length, self.heads, -1).transpose(1, 2)

        content = self.norm(x)
        q = self.q(content if query is None else self.norm(query))
        k, v = self.kv(content).chunk(2, dim=-1)
        # The learned query is shared across examples at a given position.
        y = F.scaled_dot_product_attention(
            split(q).expand(batch, -1, -1, -1), split(k), split(v), is_causal=True
        )
        skip = x if residual is None else residual
        x = skip + self.out(y.transpose(1, 2).reshape(batch, length, width))
        return x + self.ffn(x)


class GPT(nn.Module):
    def __init__(self, vocab, context, width, heads, layers, mode):
        super().__init__()
        if mode not in MODES or width % heads or layers < 1:
            raise ValueError("Invalid mode, head count or layer count")
        self.mode = mode
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.apply(self._init)
        # Allocate this last so all shared parameters start identically by seed.
        if mode != "baseline":
            self.prompt = nn.Parameter(torch.randn(1, 1, width) * 0.02)

    @staticmethod
    def _init(layer):
        if isinstance(layer, (nn.Linear, nn.Embedding)):
            nn.init.normal_(layer.weight, std=0.02)
            if getattr(layer, "bias", None) is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, ids):
        pos = self.position.weight[None, :ids.size(1)]
        x = self.token(ids) + pos
        learned = None if self.mode == "baseline" else self.prompt + pos
        x = self.blocks[0](
            x,
            query=learned if self.mode in ("query", "both") else None,
            residual=learned if self.mode in ("residual", "both") else None,
        )
        for block in self.blocks[1:]:
            x = block(x)
        return F.linear(self.norm(x), self.token.weight)
