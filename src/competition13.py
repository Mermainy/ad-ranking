"""Masked self-attention over lists and explicit nearest-title competition."""

import numpy as np
import pandas as pd
import torch

from download import MODEL
from rank13 import WORK, Metric, features, report
from round4 import Context, loss, packs


def competition(t, price, pctr, mask):
    # Axes: search, anchor, competing item.
    sim = t @ t.transpose(1, 2)
    valid = mask[:, None, :] & ~torch.eye(
        mask.size(1), device=t.device, dtype=torch.bool
    )
    sim = sim.masked_fill(~valid, -1e4)
    dp = price[:, None, :] - price[:, :, None]
    ds = pctr[:, None, :] - pctr[:, :, None]
    weight = (sim * 35).softmax(-1) * valid
    similar = (sim > 0.9) & valid
    return torch.stack(
        [
            sim.amax(-1).clamp_min(0),
            similar.sum(-1).float(),
            (weight * dp).sum(-1),
            (weight * ds).sum(-1),
            (weight * (dp < 0)).sum(-1),
            (weight * ((dp < 0) & (ds > 0))).sum(-1),
            ((dp < 0) & similar).sum(-1).float(),
            (similar & (ds > 0) & (dp < 0)).sum(-1).float(),
        ],
        -1,
    )


def encode(fold, titles):
    df = pd.read_pickle(WORK / f"{fold}.pkl")
    g, _, blocks = features(df)
    a = blocks["winner"].copy()
    a["log_price"] = df.log_price
    a["rank_gap"] = df.pctr_rank - a["rank"]
    a["item_views"] = df.user_item_views_7d
    a["fresh"] = df.user_item_hours_since_view
    raw = a.to_numpy(dtype=np.float32)
    starts = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    batches = list(packs(starts, np.diff(np.r_[starts, len(df)])))

    def tensor(s):
        return torch.as_tensor(s.to_numpy(), device="cuda", dtype=torch.float32)

    idx = torch.tensor(df.tid.to_numpy(), device="cuda", dtype=torch.long)
    pr, pc = tensor(df.log_price), tensor(df.pctr)
    out = torch.empty((len(df), 8), device="cuda")
    for i, m in batches:
        out[i[m]] = competition(titles[idx[i]].float(), pr[i], pc[i], m)[m]
    assert out.isfinite().all()
    return df, raw, out.cpu().numpy(), batches, tensor(df.base), tensor(df.target)


def scale(tr, va):
    mean = np.nanmean(tr, axis=0)
    std = np.maximum(np.nanstd(tr, axis=0), 0.001)

    def apply(a):
        z = np.nan_to_num((a - mean) / std).clip(-5, 5)
        return torch.tensor(
            np.column_stack([z, np.isnan(a)]), device="cuda", dtype=torch.float32
        )

    return apply(tr), apply(va)


def run(train, test):
    df, a, c, batches, b, y = train
    v, va, vc, parts, vb, _ = test
    assert df.day.max() < v.day.min()
    m = Metric(v)
    ref = m(v.base.to_numpy())
    scores = {}
    for mode in ["attention", "competition"]:
        x, z = (
            scale(a, va)
            if mode == "attention"
            else scale(np.column_stack([a, c]), np.column_stack([va, vc]))
        )
        all_preds = {2: [], 5: [], 8: []}
        for seed in [42, 123, 777]:
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            model = Context(x.shape[1], "attn", 0.2).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.03)
            for epoch in range(1, 9):
                model.train()
                for j in rng.permutation(len(batches)):
                    i, mask = batches[j]
                    opt.zero_grad(set_to_none=True)
                    raw = model(x[i], mask) + b[i]
                    cost = loss(raw, y[i] * mask, mask, "list")
                    cost.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                if epoch in all_preds:
                    model.eval()
                    with torch.no_grad():
                        p = torch.empty_like(vb)
                        for i, mask in parts:
                            p[i[mask]] = model(z[i], mask)[mask]
                        assert p.isfinite().all()
                        all_preds[epoch].append(p.cpu().numpy())
        for n, preds in all_preds.items():
            raw = np.mean(preds, axis=0)
            for w in [0.1, 0.25, 0.5, 1.0]:
                scores[mode, n, w] = m(v.base.to_numpy() + w * raw) - ref
        print(mode, len(v), flush=True)
    return ref, scores


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    titles = torch.as_tensor(np.load(MODEL / "t.npy", mmap_mode="c"), device="cuda")
    train = encode("early", titles)
    results = {}
    for fold in ["repeat", "main"]:
        test = encode(fold, titles)
        results[fold] = run(train, test)
        train = test
    report(results, "network")
