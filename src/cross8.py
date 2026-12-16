"""Joint encoding of query-title pairs with a frozen multilingual E5 backbone."""

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import BertModel

from download import MODEL
from features import FOLDS, ROOT, connection

CACHE = ROOT / "cross8"


def main(final=False):
    CACHE.mkdir(exist_ok=True)
    db = connection()
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tok.enable_padding(pad_id=1, pad_token="<pad>", pad_to_multiple_of=8)
    tok.enable_truncation(max_length=80)
    model = (
        BertModel.from_pretrained(str(MODEL), local_files_only=True)
        .cuda()
        .half()
        .eval()
    )
    for day in FOLDS["final"][1] if final else range(5):
        dst = CACHE / f"{day}.npy"
        if dst.exists():
            continue
        condition = (
            "" if final else "qualify max(target) over(partition by search_id)>0"
        )
        df = db.execute(f"""select q,t from '{ROOT.as_posix()}/day{day}.parquet'
            {condition} order by search_id,item_id""").df()
        keys, unique = (
            df.groupby(["q", "t"], sort=False).ngroup().to_numpy(),
            df.drop_duplicates(),
        )
        assert np.array_equal(unique.q.to_numpy()[keys], df.q.to_numpy())
        assert np.array_equal(unique.t.to_numpy()[keys], df.t.to_numpy())
        order = np.argsort((unique.q.str.len() + unique.t.str.len()).to_numpy())
        out = np.empty((len(unique), 768), dtype=np.float16)
        print(day, len(df), len(unique), flush=True)
        with torch.inference_mode():
            for start in range(0, len(order), 768):
                ix = order[start : start + 768]
                batch = tok.encode_batch(
                    [
                        ("query: " + q, "passage: " + t)
                        for q, t in unique.iloc[ix].itertuples(index=False, name=None)
                    ]
                )
                ids = torch.tensor([b.ids for b in batch], device="cuda")
                mask = torch.tensor([b.attention_mask for b in batch], device="cuda")
                h = model(input_ids=ids, attention_mask=mask).last_hidden_state
                mean = (h.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(
                    1, keepdim=True
                )
                out[ix] = torch.cat([h[:, 0], mean], 1).half().cpu().numpy()
        assert np.isfinite(out).all()
        temp = dst.with_suffix(".partial.npy")
        np.save(temp, out[keys])
        temp.replace(dst)
        print("saved", day, flush=True)
    db.close()


if __name__ == "__main__":
    main()
