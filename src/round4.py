"""GPU experiments for candidate sets. All artifacts are local and resumable."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from download import MODEL
from features import FOLDS, KEY, ROOT, connection
from rank import evaluate
from set_rank import SetRank, prepare
from third import matrix

OUT = Path("artifacts/round4")
OLD = OUT.parent / "round3"
# architecture, feature scope, objective, learning rate, dropout, seed
TRIALS = {
    "full": ("sets", "full", "list", 0.002, 0.15, 42),
    "wide": ("wide", "full", "list", 0.0015, 0.25, 42),
    "attention": ("attn", "full", "list", 0.001, 0.15, 42),
    "transformer": ("trans", "full", "list", 0.001, 0.15, 42),
    "hybrid": ("wide", "full", "mix", 0.0015, 0.20, 42),
    "balanced": ("wide", "full", "uniform", 0.0015, 0.20, 42),
    "pairwise": ("wide", "full", "pair", 0.0015, 0.20, 42),
    "attn_mix": ("attn", "full", "mix", 0.001, 0.15, 42),
    "text_attn": ("attn", "text", "list", 0.001, 0.15, 42),
    "text_wide": ("wide", "text", "list", 0.0015, 0.25, 42),
    "text_trans": ("trans", "text", "list", 0.001, 0.15, 42),
    "text_pair": ("wide", "text", "pair", 0.0015, 0.20, 42),
}


for base in ("attention", "transformer", "attn_mix", "text_attn", "text_trans", "full"):
    for seed in (123, 777):
        TRIALS[f"{base}_{seed}"] = (*TRIALS[base][:-1], seed)
for arch in ("attn", "trans"):
    for lr, drop in ((0.0005, 0.10), (0.0015, 0.25), (0.002, 0.35)):
        TRIALS[f"{arch}_lr{int(lr * 10000)}"] = (arch, "full", "list", lr, drop, 42)


for mode in ("title", "diff", "product", "join"):
    for seed in (42, 123, 777):
        TRIALS[f"e5_{mode}_{seed}"] = ("attn", mode, "list", 0.001, 0.25, seed)


def embedding_inputs(fold):
    db = connection()
    indices = []
    for group, days in enumerate(FOLDS[fold]):
        pieces = []
        for day in days:
            path = (ROOT / f"day{day}.parquet").as_posix()
            if group and fold in ("final", "early"):
                pieces.append(np.load(MODEL / f"pairs{day}.npy"))
                continue
            mask = db.execute(f"""select min(target) over w lo, max(target) over w hi
            from '{path}' window w as (partition by search_id) order by search_id,item_id""").fetchnumpy()
            keep = mask["hi"] > 0 if group else mask["lo"] != mask["hi"]
            pieces.append(np.load(MODEL / f"pairs{day}.npy")[keep])
        indices.append(
            torch.as_tensor(np.concatenate(pieces), device="cuda", dtype=torch.long)
        )
    db.close()
    q, t = [
        torch.as_tensor(np.load(MODEL / f"{r}.npy", mmap_mode="c"), device="cuda")
        for r in ("q", "t")
    ]
    return q, t, *indices


class Context(nn.Module):
    def __init__(self, width, arch, drop):
        super().__init__()
        self.arch = arch
        self.enc = nn.Sequential(
            nn.Linear(width, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        layers = 2 if arch == "trans" else int(arch == "attn")
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                96, 4, 192, drop, batch_first=True, norm_first=True, activation="gelu"
            )
            for _ in range(layers)
        )
        self.head = nn.Sequential(
            nn.Linear(288, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(128, 1),
        )

    def forward(self, x, valid):
        h = self.enc(x)
        for block in self.blocks:
            h = block(h, src_key_padding_mask=~valid)
        mean = (h * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None]
        maximum = h.masked_fill(~valid[..., None], -1e4).amax(1, keepdim=True)
        return (
            self.head(torch.cat([h, h - mean, h - maximum], -1))
            .squeeze(-1)
            .masked_fill(~valid, -1e4)
        )


def loss(raw, label, valid, kind):
    top = label.sort(descending=True).values[:, :10]
    idcg = (top / torch.log2(torch.arange(top.shape[1], device=label.device) + 2)).sum(
        1
    )
    if kind == "pair":
        pref = (label[:, :, None] - label[:, None, :]).relu() * valid[:, None, :]
        diff = raw[:, None, :] - raw[:, :, None]
        return (
            (nn.functional.softplus(diff) * pref).sum((1, 2))
            / pref.sum((1, 2)).clamp_min(1)
        ).mean()
    denom = label.sum(1) if kind == "uniform" else idcg
    list_loss = -(raw.log_softmax(1) * label).sum(1).div(denom).mean()
    if kind == "mix":
        bce = nn.functional.binary_cross_entropy_with_logits(
            raw - 3, (label > 0).float(), reduction="none"
        )
        return (
            list_loss + 0.3 * ((bce * label.clamp_min(1) * valid).sum(1) / idcg).mean()
        )
    return list_loss


def packs(starts, lens):
    # Similar lengths reduce padding. No candidate is dropped.
    order = np.argsort(lens, kind="stable")
    for j in range(0, len(order), 256):
        a = order[j : j + 256]
        r = np.arange(lens[a].max())
        mask = r < lens[a, None]
        yield (
            torch.as_tensor(np.where(mask, starts[a, None] + r, 0), device="cuda"),
            torch.as_tensor(mask, device="cuda"),
        )


def arrays(fold):
    tr = matrix(fold, True, ["past", "text"])
    x, starts, lens, stats = prepare(tr)
    y = torch.tensor(tr.target.to_numpy(), device="cuda")
    del tr
    train = list(packs(starts, lens))
    df = matrix(fold, False, ["past", "text"])
    if fold in ("final", "early"):
        vx, starts, lens, _ = prepare(df, stats)
        return x, y, train, vx, list(packs(starts, lens)), None, None, None, stats
    pred = df[KEY + ["day", "target"]].copy()
    # Mask by group only for scoring. Features are already computed on complete lists.
    keep = (
        pred.groupby("search_id", sort=False).target.transform("max") > 0
    ).to_numpy()
    df = df.loc[keep].reset_index(drop=True)
    pred = pred.loc[keep].reset_index(drop=True)
    vx, starts, lens, _ = prepare(df, stats)
    del df
    valid = list(packs(starts, lens))
    old = {
        name: np.mean(
            [
                np.load(OLD / fold / name / f"{seed}.npy", mmap_mode="r")[keep].astype(
                    float
                )
                for seed in [42, 123, 777]
            ],
            axis=0,
        )
        for name in ["all", "net"]
    }
    pred["score"] = 0.75 * old["all"] + 0.25 * old["net"]
    ref = evaluate(pred)
    saved = pd.read_csv(OLD / fold / "cat75_net25_ndcg.csv.gz").set_index("search_id")
    np.testing.assert_allclose(
        ref.ndcg_at_10, saved.loc[ref.search_id, "ndcg_at_10"], rtol=0, atol=1e-12
    )
    return x, y, train, vx, valid, pred, old, ref, stats


def run(fold, requested):
    out = OUT / fold
    out.mkdir(parents=True, exist_ok=True)
    inference = fold in ("final", "early")
    suffix = "_8.npy" if inference else ".csv"
    pending = [k for k in requested if not (out / f"{k}{suffix}").exists()]
    if not pending:
        return
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    x, y, train, vx, valid, pred, old, ref, stats = arrays(fold)
    if any(tag.startswith("e5_") for tag in pending):
        q, titles, ti, vi = embedding_inputs(fold)
        assert len(ti) == len(x) and len(vi) == len(vx)
    print(fold, x.shape, vx.shape, flush=True)
    (out / "stats.json").write_text(
        json.dumps({**stats, "categories": stats["categories"].tolist()})
    )
    text = (
        set(json.loads((OLD / fold / "net/stats.json").read_text())["cols"])
        if any(TRIALS[k][1] == "text" for k in pending)
        else set()
    )
    idx = [
        3 * i + j for i, c in enumerate(stats["cols"]) if c in text for j in range(3)
    ]
    idx += list(range(3 * len(stats["cols"]), x.shape[1]))
    for tag in pending:
        t = time.perf_counter()
        arch, scope, kind, lr, drop, seed = TRIALS[tag]
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        rows = []
        width = len(idx) if scope == "text" else x.shape[1]
        if tag.startswith("e5_"):
            width += 768 if scope == "join" else 384
        net = (SetRank(width) if arch == "sets" else Context(width, arch, drop)).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.02)

        def select(a, index, training, mode=scope):
            if mode == "full":
                return a
            if mode == "text":
                return a[:, :, idx]
            pairs = (ti if training else vi)[index]
            qvec = q[pairs[:, :, 0]].float()
            tvec = titles[pairs[:, :, 1]].float()
            diff = (qvec - tvec) * 20
            if mode == "diff":
                z = diff
            elif mode == "title":
                z = tvec * 10
            elif mode == "product":
                z = (qvec * tvec) * 100
            else:
                z = torch.cat([diff, abs(diff)], dim=-1)
            return torch.cat([a, z.clamp(-4, 4)], dim=-1)

        for epoch in range(1, 9):
            net.train()
            for b in rng.permutation(len(train)):
                index, m = train[b]
                opt.zero_grad(set_to_none=True)
                raw = net(select(x[index], index, True), m)
                cost = loss(raw, y[index] * m, m, kind)
                cost.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            if epoch not in (4, 8):
                continue
            net.eval()
            with torch.no_grad():
                s = torch.empty(len(vx), device="cuda")
                for index, m in valid:
                    s[index[m]] = net(select(vx[index], index, False), m)[m]
                s = s.cpu().numpy().astype(float)
            assert np.isfinite(s).all()
            torch.save(net.state_dict(), out / f"{tag}_{epoch}.pt")
            np.save(out / f"{tag}_{epoch}.npy", s.astype("float32"))
            if inference:
                print(fold, tag, epoch, len(s), flush=True)
                continue
            for frac in [1.0, 0.25, 0.5]:
                pred["score"] = (1 - frac) * old["all"] + frac * s
                obs = evaluate(pred)
                value = obs.ndcg_at_10.mean()
                rows.append(
                    [fold, tag, epoch, frac, value, value - ref.ndcg_at_10.mean()]
                )
            print(
                fold,
                tag,
                epoch,
                [round(r[-2], 6) for r in rows[-3:]],
                round(time.perf_counter() - t, 1),
                flush=True,
            )
        if inference:
            del net, opt
            continue
        pd.DataFrame(
            rows, columns=["split", "model", "epoch", "net_weight", "ndcg", "delta"]
        ).to_csv(out / f"{tag}.csv", index=False)
        del net, opt


if __name__ == "__main__":
    for fold in ["main", "repeat"]:
        run(fold, sys.argv[1:] or list(TRIALS))
