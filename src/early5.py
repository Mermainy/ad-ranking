"""Out-of-time R4 predictions for day 1 from day 0 only."""

from compare4 import OLD, SEEDS, members
from features import FOLDS, ROOT
from lexical import build
from round4 import run
from third import predict, train

if __name__ == "__main__":
    FOLDS["early"] = ([0], [1])
    if not (ROOT / "early_lex1.npy").exists():
        build("early")
    if not all((OLD / "early" / "all" / f"{seed}.npy").exists() for seed in SEEDS):
        train("early", ["all"], SEEDS)
        predict("early", ["all"], SEEDS)
    run("early", members("attention_e5_product"))
