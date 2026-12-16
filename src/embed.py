"""Frozen E5 embeddings, cached by model revision and text role."""

import numpy as np

from download import MODEL
from features import DAYS, ROOT, connection


def index(db):
    for role in ["q", "t"]:
        path = (MODEL / f"{role}.parquet").as_posix()
        db.execute(f"""copy (select {role},(row_number() over(order by length({role}),{role})-1)::int as {role}id
           from (select distinct {role} from '{ROOT.as_posix()}/day*.parquet'))
           to '{path}' (format parquet)""")
        db.execute(f"create view {role}map as from '{path}'")
        print(
            role, db.execute(f"select count(*) from {role}map").fetchone(), flush=True
        )
    for day in DAYS:
        a = db.execute(f"""select qid,tid from '{ROOT.as_posix()}/day{day}.parquet'
            join qmap using(q) join tmap using(t) order by search_id,item_id""").fetchnumpy()
        np.save(MODEL / f"pairs{day}.npy", np.column_stack([a["qid"], a["tid"]]))


def encode(db):
    import torch
    from tokenizers import Tokenizer
    from transformers import BertModel

    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tok.enable_padding(pad_id=1, pad_token="<pad>", pad_to_multiple_of=8)
    tok.enable_truncation(max_length=128)
    model = (
        BertModel.from_pretrained(str(MODEL), local_files_only=True)
        .eval()
        .cuda()
        .half()
    )
    print(torch.cuda.get_device_name(), flush=True)
    with torch.inference_mode():
        for role, prefix in [("q", "query: "), ("t", "passage: ")]:
            path = (MODEL / f"{role}.parquet").as_posix()
            size = db.execute(f"select count(*) from '{path}'").fetchone()[0]
            dst = MODEL / f"{role}.npy"
            if dst.exists():
                continue
            temp = dst.with_suffix(".partial")
            out = np.lib.format.open_memmap(
                temp, mode="w+", shape=(size, 384), dtype="float16"
            )
            db.execute(f"select {role} from '{path}' order by {role}id")
            start = 0
            while rows := db.fetchmany(1024):
                batch = tok.encode_batch([prefix + s for (s,) in rows])
                ids = torch.tensor([b.ids for b in batch], device="cuda")
                mask = torch.tensor([b.attention_mask for b in batch], device="cuda")
                h = model(input_ids=ids, attention_mask=mask).last_hidden_state
                pooled = (h.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(
                    1, keepdim=True
                )
                vec = torch.nn.functional.normalize(pooled, dim=1)
                out[start : start + len(rows)] = vec.half().cpu().numpy()
                start += len(rows)
                if start % 102400 == 0:
                    print(role, start, size, flush=True)
            assert start == size
            del out
            temp.replace(dst)


def score():
    q, t = [np.load(MODEL / f"{r}.npy", mmap_mode="r") for r in ("q", "t")]
    for day in DAYS:
        pairs = np.load(MODEL / f"pairs{day}.npy")
        sim = np.empty(len(pairs), np.float32)
        for i in range(0, len(pairs), 8192):
            a, b = pairs[i : i + 8192].T
            sim[i : i + len(a)] = np.einsum("ij,ij->i", q[a], t[b], dtype=np.float32)
        assert np.isfinite(sim).all() and np.abs(sim).max() < 1.002
        print(day, sim.mean(), sim.std(), flush=True)
        np.save(ROOT / f"e5_{day}.npy", sim)


if __name__ == "__main__":
    db = connection()
    index(db)
    # The row mapping depends on the complete input corpus.
    for role in ("q", "t"):
        (MODEL / f"{role}.npy").unlink(missing_ok=True)
    encode(db)
    score()
