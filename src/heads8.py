"""Fit listwise neural scoring heads over frozen joint text representations."""

import numpy as np
import torch
from torch import nn

from features import FOLDS, ROOT, connection
from round4 import loss, packs

CACHE = ROOT / "cross8"


def dataset(days):
    db = connection()
    frames = []
    for day in days:
        df = db.execute(f"""select target,search_id from '{ROOT.as_posix()}/day{day}.parquet'
            qualify max(target) over(partition by search_id)>0 order by search_id,item_id""").df()
        x = np.load(CACHE / f"{day}.npy")
        assert len(df) == len(x)
        lens = df.groupby("search_id", sort=False).size().to_numpy()
        frames.append(
            (
                torch.as_tensor(x, device="cuda"),
                torch.tensor(df.target.to_numpy(), device="cuda", dtype=torch.float32),
                list(packs(np.cumsum(lens) - lens, lens)),
            )
        )
    db.close()
    return frames


def head():
    return nn.Sequential(
        nn.LayerNorm(768),
        nn.Linear(768, 128),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 1),
    )


def fit(fold):
    tr, va = FOLDS[fold]
    assert max(tr) < min(va)
    train = dataset(tr)
    final = fold == "final"
    valid = [] if final else dataset(va)
    batches = [(x, y, i, m) for x, y, parts in train for i, m in parts]
    for seed in (42, 123, 777):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = head().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
        for epoch in range(1, 5 if final else 9):
            model.train()
            for j in rng.permutation(len(batches)):
                x, y, index, m = batches[j]
                opt.zero_grad(set_to_none=True)
                raw = model(x[index].float()).squeeze(-1).masked_fill(~m, -1e4)
                cost = loss(raw, y[index] * m, m, "list")
                cost.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            if final:
                if epoch == 4:
                    torch.save(model.state_dict(), CACHE / f"final_{seed}_4.pt")
            elif epoch in (2, 4, 8):
                with torch.no_grad():
                    model.eval()
                    out = torch.cat(
                        [
                            model(chunk.float()).flatten()
                            for x, _, _ in valid
                            for chunk in x.split(4096)
                        ]
                    )
                    assert out.isfinite().all()
                    name = CACHE / f"{fold}_{seed}_{epoch}"
                    np.save(name, out.cpu().numpy())
                    torch.save(model.state_dict(), name.with_suffix(".pt"))
        print(fold, seed, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    for fold in ("repeat", "main"):
        fit(fold)
