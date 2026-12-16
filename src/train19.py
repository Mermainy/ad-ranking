"""Adapt the final two E5 layers on matched within-impression triples."""

import copy
import itertools

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import BertModel

from audit10 import CACHE as REF
from compare4 import Metric
from data19 import MODEL, WORK
from features import FOLDS, KEY
from heads8 import CACHE, head


def samples(df, seed=42):
    rng = np.random.default_rng(seed)
    y = df.target.to_numpy(float)
    p = df.pctr.fillna(-np.inf).to_numpy()
    k = df.key.to_numpy()
    g = df.search_id.to_numpy()
    cuts = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
    result = []
    for a, b in itertools.pairwise(cuts):
        pos = np.flatnonzero(y[a:b] > 0) + a
        banned = set(k[pos])
        neg = {}
        for i in range(a, b):
            if k[i] not in banned and (k[i] not in neg or p[i] > p[neg[k[i]]]):
                neg[k[i]] = i
        if len(neg) < 2 or not len(pos):
            continue
        positive = rng.choice(pos, p=y[pos] / y[pos].sum())
        first, second = rng.choice(list(neg.values()), size=2, replace=False)
        hard = max((i for i in neg.values() if i != first), key=lambda i: p[i])
        result.append([positive, first, second, hard])
    return np.asarray(result, dtype=int).reshape(-1, 4)


def data(days):
    dfs = []
    ids = []
    lens = []
    offset = 0
    for d in days:
        df = pd.read_pickle(WORK / f"rows{d}.pkl")
        df["key"] += offset
        dfs.append(df)
        with np.load(WORK / f"tokens{d}.npz") as t:
            ids.append(t["ids"])
            lens.append(t["lens"])
        offset += len(ids[-1])
    return pd.concat(dfs, ignore_index=True), np.concatenate(ids), np.concatenate(lens)


class Tail(nn.Module):
    def __init__(self, layers, f):
        super().__init__()
        self.layers = copy.deepcopy(layers)
        self.head = head()
        self.head.load_state_dict(
            torch.load(CACHE / f"{f}_42_4.pt", weights_only=True, map_location="cpu")
        )

    def forward(self, h, m):
        mask = (~m[:, None, None, :]).to(h.dtype) * -10000
        for layer in self.layers:
            h = layer(h, attention_mask=mask)[0]
        avg = (h.float() * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
        return self.head(torch.cat([h[:, 0], avg], 1)).flatten().float()


def encode(prefix, ids, lens, idx):
    n = int((lens[idx].max() + 7) // 8 * 8)
    x = torch.as_tensor(ids[idx, :n], device="cuda")
    m = (
        torch.arange(n, device="cuda")[None, :]
        < torch.as_tensor(lens[idx], device="cuda")[:, None]
    )
    with torch.no_grad():
        return prefix(input_ids=x, attention_mask=m).last_hidden_state, m


def run(f, prefix, layers):
    train, valid = FOLDS[f]
    assert max(train) < min(valid)
    df, ids, lens = data(train)
    rows = samples(df)
    idx = df.key.to_numpy()[rows]
    print(f, len(rows), "changed", np.mean(idx[:, 2] != idx[:, 3]), flush=True)
    names = ["random", "hard", "frozen"]
    models = {}
    opts = {}
    for name in names:
        model = Tail(layers, f).cuda()
        model.layers.requires_grad_(name != "frozen")
        models[name] = model
        opts[name] = torch.optim.AdamW(
            [
                {"params": model.layers.parameters(), "lr": 1e-5},
                {"params": model.head.parameters(), "lr": 0.00025},
            ],
            weight_decay=0.01,
        )
    order = np.random.default_rng(42).permutation(len(idx))
    for j in range(0, len(order), 96):
        batch = idx[order[j : j + 96]]
        h, m = encode(prefix, ids, lens, batch.flatten())
        for name, model in models.items():
            torch.cuda.manual_seed(j + 42)
            opt = opts[name]
            opt.zero_grad(set_to_none=True)
            take = [0, 1, 2 if name == "random" else 3]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(
                    h.view(len(batch), 4, *h.shape[1:])[:, take]
                    .flatten(0, 1)
                    .bfloat16(),
                    m.view(len(batch), 4, -1)[:, take].flatten(0, 1),
                ).view(-1, 3)
                loss = -s.log_softmax(1)[:, 0].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        if j % 4800 == 0:
            print(f, j, loss.item(), flush=True)
    for name, model in models.items():
        model.eval()
        torch.save(model.state_dict(), WORK / f"{f}_{name}.pt")
    v, ids, lens = data(valid)
    assert not v.search_id.isin(df.search_id).any()
    ref = pd.read_pickle(REF / f"{f}.pkl")
    for col in KEY + ["target"]:
        np.testing.assert_array_equal(v[col], ref[col])
    metric = Metric(v)
    order = np.argsort(lens)
    models["original"] = Tail(layers, f).cuda().eval()
    pred = {name: np.empty(len(ids), np.float32) for name in models}
    with torch.inference_mode():
        for j in range(0, len(order), 512):
            b = order[j : j + 512]
            h, m = encode(prefix, ids, lens, b)
            for name, model in models.items():
                with torch.autocast("cuda", dtype=torch.float16):
                    pred[name][b] = model(h, m).cpu().numpy()
            if j % 51200 == 0:
                print(f, "valid", j, flush=True)
    for name, p in pred.items():
        score = p[v.key.to_numpy()]
        assert np.isfinite(score).all()
        if name == "original":
            old = np.load(CACHE / f"{f}_42_4.npy")
            print("reproduction", np.corrcoef(score, old)[0, 1], flush=True)
            assert np.corrcoef(score, old)[0, 1] > 0.999
        np.save(WORK / f"{f}_{name}.npy", score)
        print(f, name, metric(score).mean(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    prefix = BertModel.from_pretrained(str(MODEL), local_files_only=True)
    layers = prefix.encoder.layer[-2:]
    prefix.encoder.layer = prefix.encoder.layer[:-2]
    prefix.cuda().half().eval()
    for fold in ["repeat", "main"]:
        run(fold, prefix, layers)
