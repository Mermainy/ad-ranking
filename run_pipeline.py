"""Rebuild experiments on the local files, then fit and package the winner."""

import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def run(stage, *args):
    print(stage, *args, flush=True)
    subprocess.run(
        [sys.executable, "-u", f"src/{stage}.py", *args], cwd=BASE, check=True
    )


if __name__ == "__main__":
    run("features")
    run("check")
    run("download")
    run("embed")
    for fold in ["main", "repeat"]:
        run("lexical", fold)
        run("rank", fold, "ABCDEF")
    run("check")
    run("audit")
    run("compare")
    run("plot")
    selected = (BASE / "artifacts/selected.txt").read_text().strip()
    if selected in ("E", "F"):
        run("lexical", "final")
    run("rank", "final", selected)
    run("submit")
