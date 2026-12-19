"""Causal top-1 selection among four learned layer-one queries."""
import torch
from torch import nn
from torch.nn import functional as F

from parallel_queries import ParallelGPT


class QuerySelector(ParallelGPT):
    def __init__(self, **spec):
        super().__init__(**spec, queries=4, merge="mean")
        # Initialize after all shared weights and the four matched prompts.
        self.router = nn.Linear(2*spec["width"], self.queries, bias=False)

    def route(self, tokens):
        # Only token embeddings through t are visible. No task IDs or suffix lookahead.
        count = torch.arange(1, tokens.size(1)+1, device=tokens.device)[None,:,None]
        prefix = tokens.float().cumsum(1) / count
        shape = (tokens.size(-1),)
        features = torch.cat((F.layer_norm(tokens, shape), F.layer_norm(prefix, shape)), dim=-1)
        probs = self.router(features).float().softmax(dim=-1)
        selected = probs.argmax(-1)
        hard = (selected.unsqueeze(-1) == torch.arange(self.queries,device=tokens.device)).float()
        return hard, probs

    def forward(self, ids):
        pos = self.position.weight[None,:ids.size(1)]
        tokens = self.token(ids)
        hard, probs = self.route(tokens)
        # Exact one-hot forward, softmax straight-through derivative for the router.
        gates = hard + (probs - probs.detach())
        if self.training:
            load = hard.mean((0,1))
            self.balance_loss = self.queries * (load * probs.mean((0,1))).sum()
        # Select before the Q projection. Only one attention per token, K/V shared.
        with torch.autocast(tokens.device.type, enabled=False):
            query = gates @ self.prompt[:,0].float()
        x = self.blocks[0](tokens + pos, query=query + pos)
        for block in self.blocks[1:]:
            x = block(x)
        return F.linear(self.norm(x),self.token.weight)

    @torch.no_grad()
    def usage(self, val, batch):
        result = {}
        for name, data in zip(("en","es","py"),val):
            selected = torch.cat([self.route(self.token(c[:,:-1]))[0] for c in data.split(batch)])
            # Align language and code positions to help identify positional effects.
            result[name] = selected[:,64:].mean((0,1)).tolist()
            result[name+"_first64"] = selected[:,:64].mean((0,1)).tolist()
        return result


def model_for(spec, arm):
    if arm == "selector":
        return QuerySelector(**spec)
    from train_large import model_for as original
    return original(spec, arm)
