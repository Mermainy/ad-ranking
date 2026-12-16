"""Listwise tuning of the query tower of multilingual-e5-small."""

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F
from transformers import BertModel

from download import MODEL
from features import FOLDS, ROOT, connection

CACHE = ROOT / "tune7"


def load(day):
    db = connection()
    df = db.execute(f"""select search_id, item_id, q, target from '{ROOT.as_posix()}/day{day}.parquet'
       order by search_id,item_id""").df()
    db.close()
    pairs = np.load(MODEL / f"pairs{day}.npy")
    keep = (df.groupby("search_id", sort=False).target.transform("max") > 0).to_numpy()
    df = df[keep].reset_index(drop=True)
    pairs = pairs[keep]
    sizes = df.groupby("search_id", sort=False).size().to_numpy()
    starts = np.cumsum(sizes) - sizes
    assert np.array_equal(np.repeat(pairs[starts, 0], sizes), pairs[:, 0])
    return df.q.iloc[starts].tolist(), sizes, pairs, df.target.to_numpy(float)


def batches(data, tok):
    query, sizes, pairs, y = data
    starts = np.cumsum(sizes) - sizes
    order = np.argsort(sizes, kind="stable")
    for i in range(0, len(order), 192):
        j = order[i : i + 192]
        batch = tok.encode_batch(["query: " + query[k] for k in j])
        ids = torch.tensor([b.ids for b in batch], device="cuda")
        mask = torch.tensor([b.attention_mask for b in batch], device="cuda")
        r = np.arange(sizes[j].max())
        valid = r < sizes[j, None]
        idx = np.where(valid, starts[j, None] + r, 0)
        yield (
            ids,
            mask,
            torch.tensor(pairs[idx, 1], device="cuda", dtype=torch.long),
            torch.tensor(y[idx] * valid, device="cuda", dtype=torch.float32),
            torch.tensor(valid, device="cuda"),
            torch.tensor(idx, device="cuda"),
        )


def similarity(model, b, titles):
    ids, mask, tid, _, _, _ = b
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    q = F.normalize((h.float() * mask.unsqueeze(-1)).sum(1), dim=1)
    return (titles[tid].float() * q[:, None]).sum(2)


def objective(sim, y, valid):
    gains = y.masked_fill(~valid, 0)
    top = gains.sort(descending=True).values[:, :10]
    ideal = (top / torch.log2(torch.arange(top.size(1), device=y.device) + 2)).sum(1)
    logp = (sim * 50).masked_fill(~valid, -1e4).log_softmax(1)
    return (-(logp * gains).sum(1) / ideal).mean()


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tok.enable_padding(pad_id=1, pad_token="<pad>", pad_to_multiple_of=8)
    tok.enable_truncation(max_length=128)
    titles = torch.as_tensor(np.load(MODEL / "t.npy", mmap_mode="c"), device="cuda")
    data = {}
    for d in range(5):
        a = load(d)
        data[d] = (list(batches(a, tok)), len(a[3]))
        print(d, len(a[0]), len(a[3]), flush=True)
    for fold in ("repeat", "main"):
        tr, va = FOLDS[fold]
        assert max(tr) < min(va)
        train = [b for d in tr for b in data[d][0]]
        for lr in (2e-5, 1e-4):
            torch.manual_seed(42)
            rng = np.random.default_rng(42)
            model = (
                BertModel.from_pretrained(str(MODEL), local_files_only=True)
                .cuda()
                .eval()
            )
            model.requires_grad_(False)
            layers = list(model.encoder.layer)[-2:]
            for layer in layers:
                layer.requires_grad_(True)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=lr)
            for epoch in range(5):
                if epoch:
                    for layer in layers:
                        layer.train()
                    for ix in rng.permutation(len(train)):
                        b = train[ix]
                        opt.zero_grad(set_to_none=True)
                        cost = objective(similarity(model, b, titles), b[3], b[4])
                        cost.backward()
                        torch.nn.utils.clip_grad_norm_(
                            params, 1.0, error_if_nonfinite=True
                        )
                        opt.step()
                model.eval()
                tag = f"{fold}_{lr}_{epoch}"
                with torch.no_grad():
                    chunks = []
                    for day in va:
                        parts, n = data[day]
                        out = torch.full((n,), torch.nan, device="cuda")
                        for b in parts:
                            valid, idx = b[-2:]
                            out[idx[valid]] = similarity(model, b, titles)[valid]
                        assert out.isfinite().all()
                        chunks.append(out.cpu().numpy())
                    np.save(CACHE / f"{tag}.npy", np.concatenate(chunks))
                    if epoch:
                        torch.save(
                            [layer.state_dict() for layer in layers],
                            CACHE / f"{tag}.pt",
                        )
                print(tag, flush=True)
            del model, opt, layers, params


if __name__ == "__main__":
    main()
