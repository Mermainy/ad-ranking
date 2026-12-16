"""Permutation-equivariant Deep Sets scorer. Numeric normalization fitted on training only."""

import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

from features import KEY
from rank import evaluate
from third import OUT, matrix


class SetRank(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(width, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 3, 96), nn.SiLU(), nn.Dropout(0.2), nn.Linear(96, 1)
        )

    def forward(self, x, valid):
        h = self.encode(x)
        mean = (h * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None]
        maximum = h.masked_fill(~valid[..., None], -1e4).amax(1, keepdim=True)
        return (
            self.head(torch.cat([h, h - mean, h - maximum], -1))
            .squeeze(-1)
            .masked_fill(~valid, -1e4)
        )


def prepare(df, stats=None):
    cols = [
        c for c in df if c not in KEY + ["target", "day", "category", "location_id"]
    ]
    groups = pd.factorize(df.search_id, sort=False)[0]
    starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    lengths = np.diff(np.r_[starts, len(df)])
    assert len(starts) == groups.max() + 1
    fit = stats is None
    if fit:
        stats = {"categories": np.unique(df.category), "cols": cols}
    assert stats["cols"] == cols
    # Standardized log values, missing flags and within-list standardized values.
    x = torch.empty((len(df), 3 * len(cols) + len(stats["categories"])), device="cuda")
    for j, c in enumerate(cols):
        a = df[c].to_numpy(dtype=np.float32)
        z = np.sign(a) * np.log1p(np.abs(a))
        if fit:
            stats[c] = (float(np.nanmean(z)), max(float(np.nanstd(z)), 0.001))
        m, s = stats[c]
        v = np.nan_to_num((z - m) / s).clip(-5, 5)
        x[:, 3 * j] = torch.from_numpy(v)
        x[:, 3 * j + 1] = torch.from_numpy(np.isnan(a))
        centered = v - (np.add.reduceat(v, starts) / lengths)[groups]
        scale = np.sqrt(np.add.reduceat(centered**2, starts) / lengths + 0.0001)
        x[:, 3 * j + 2] = torch.from_numpy(
            (centered / scale[groups]).clip(-4, 4).astype("float32")
        )
    for k, code in enumerate(stats["categories"]):
        x[:, 3 * len(cols) + k] = torch.from_numpy(df.category.to_numpy() == code)
    return x, starts, lengths, stats


def batches(starts, lengths, shuffle=False):
    order = np.random.permutation(len(starts)) if shuffle else np.arange(len(starts))
    for j in range(0, len(order), 256):
        chosen = order[j : j + 256]
        n = lengths[chosen]
        r = np.arange(n.max())
        mask = r < n[:, None]
        idx = np.where(mask, starts[chosen, None] + r, 0)
        yield torch.from_numpy(idx).cuda(), torch.from_numpy(mask).cuda()


def fit_seed(x, starts, lens, y, dst, seed, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = SetRank(x.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    for epoch in range(1, max(epochs) + 1):
        net.train()
        for idx, mask in batches(starts, lens, True):
            opt.zero_grad()
            label = y[idx] * mask
            ideal = label.sort(descending=True).values[:, :10]
            idcg = (
                ideal / torch.log2(torch.arange(ideal.shape[1], device="cuda") + 2)
            ).sum(1)
            raw = net(x[idx], mask)
            loss = -(raw.log_softmax(1) * label).sum(1).div(idcg).mean()
            loss.backward()
            opt.step()
        if epoch in epochs:
            print("seed", seed, "epoch", epoch, float(loss.detach()), flush=True)
            torch.save(net.state_dict(), dst / f"{seed}_{epoch}.pt")


def run(fold, seeds, epochs=(8,)):
    import itertools
    import json

    torch.set_num_threads(3)
    dst = OUT / fold / "net"
    dst.mkdir(parents=True, exist_ok=True)
    train = matrix(fold, True, ["text"])
    x, starts, lens, stats = prepare(train)
    (dst / "stats.json").write_text(
        json.dumps({**stats, "categories": stats["categories"].tolist()})
    )
    y = torch.from_numpy(train.target.to_numpy().copy()).cuda()
    del train
    for seed in seeds:
        fit_seed(x, starts, lens, y, dst, seed, epochs)
    del x, y
    torch.cuda.empty_cache()
    val = matrix(fold, False, ["text"])
    pred = val[KEY + ["target", "day"]].copy()
    x, starts, lens, _ = prepare(val, stats)
    del val
    net = SetRank(x.shape[1]).cuda().eval()
    with torch.inference_mode():
        for seed, epoch in itertools.product(seeds, epochs):
            net.load_state_dict(
                torch.load(dst / f"{seed}_{epoch}.pt", weights_only=True)
            )
            s = (
                torch.cat(
                    [net(x[idx], mask)[mask] for idx, mask in batches(starts, lens)]
                )
                .cpu()
                .numpy()
            )
            assert np.isfinite(s).all()
            pred["score"] = s
            np.save(dst / f"{seed}_{epoch}.npy", s)
            if epoch == 8:
                np.save(dst / f"{seed}.npy", s)
            if fold != "final":
                print(fold, seed, epoch, evaluate(pred).ndcg_at_10.mean(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], list(map(int, sys.argv[2:])))
