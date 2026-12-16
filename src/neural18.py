"""Fine-tune identical 4-epoch attention checkpoints with NDCG losses."""

import numpy as np
import torch
from torch.nn import functional as F

from compare4 import OUT as R4
from compare4 import Metric, members
from round4 import Context, arrays, loss
from trees18 import FOLDS18, WORK, save


def objective(s, y, mask, kind):
    y = y.masked_fill(~mask, 0.0).float()
    s = s.masked_fill(~mask, -1e4)
    if kind == "list":
        return loss(s, y, mask, "list")
    top = y.sort(descending=True).values[:, :10]
    ideal = (
        (top / torch.log2(torch.arange(top.size(1), device=s.device) + 2))
        .sum(1)
        .clamp_min(1)
    )
    diff = s[:, None, :] - s[:, :, None]
    if kind == "lambda":
        # Delta NDCG for swapping a preferred item i with item j.
        rank = s.detach().argsort(descending=True, stable=True).argsort() + 1
        discount = (rank <= 10) / torch.log2(rank + 1.0)
        delta = (discount[:, :, None] - discount[:, None, :]).abs()
        pref = (y[:, :, None] - y[:, None, :]).relu() * mask[:, None, :]
        return ((F.softplus(diff) * pref * delta).sum((1, 2)) / ideal).mean()
    if kind == "approx":
        rank = 0.5 + (torch.sigmoid(diff / 0.35) * mask[:, None, :]).sum(2)
        discount = torch.sigmoid((10.5 - rank) / 0.5) / torch.log2(rank + 1.0)
        return -(discount.mul(y).sum(1) / ideal).mean()
    raise ValueError(kind)


def run(f):
    x, y, batches, v, valid, df, *_ = arrays(f)
    metric = Metric(df)
    for kind in ["list", "lambda", "approx"]:
        preds = {2: [], 4: []}
        for seed, tag in zip([42, 123, 777], members("attention")):
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            model = Context(x.shape[1], "attn", 0.15).cuda()
            model.load_state_dict(
                torch.load(
                    R4 / f / f"{tag}_4.pt", map_location="cuda", weights_only=True
                )
            )
            opt = torch.optim.AdamW(model.parameters(), lr=0.00035, weight_decay=0.02)
            for epoch in range(1, 5):
                model.train()
                for j in rng.permutation(len(batches)):
                    i, m = batches[j]
                    opt.zero_grad(set_to_none=True)
                    cost = objective(model(x[i], m), y[i], m, kind)
                    cost.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                if epoch in preds:
                    model.eval()
                    with torch.no_grad():
                        p = torch.empty(len(v), device="cuda")
                        for i, m in valid:
                            p[i[m]] = model(v[i], m)[m]
                        preds[epoch].append(p.cpu().numpy().astype(float))
        for step, pred in preds.items():
            save(f, "nn" + kind, step, np.mean(pred, axis=0), metric)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    for f in FOLDS18:
        run(f)
