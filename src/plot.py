"""Plot paired changes on the two validation splits."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot():
    df = pd.read_csv("artifacts/comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, layout="constrained")
    pairs = ["BA", "CB", "DC", "ED", "FE"]
    labels = [
        "B − A    CatBoost",
        "C − B    История",
        "D − C    Внутри выдачи",
        "E − D    Текст",
        "F − E    Эмбеддинги",
    ]
    for ax, fold, title in zip(axes, ["main", "repeat"], ["Дни 3–4", "День 2"]):
        z = df[df.split == fold].copy()
        z = z.set_index(z.model + z.base).loc[pairs]
        y = np.arange(len(z))[::-1]
        ax.axvline(0, color="#686b76", lw=1, ls="--")
        for i, (_, r) in enumerate(z.iterrows()):
            color = "#006e67" if r.low > 0 else "#79436a"
            ax.plot([r.low, r.high], [y[i]] * 2, color=color, lw=2.5)
            ax.scatter(r.delta, y[i], color=color, s=44, zorder=3)
            ax.text(r.delta, y[i] + 0.16, f"{r.delta:+.4f}", ha="center", color=color)
        ax.set_yticks(y, labels if fold == "main" else [""] * len(y))
        ax.set_ylim(-0.5, 4.6)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Изменение NDCG@10")
        ax.set_xticks([0, 0.005, 0.010, 0.015], ["0", "0,005", "0,010", "0,015"])
        ax.grid(axis="x", alpha=0.15)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Вклад каждого шага и 95%-й интервал парного бутстрэпа", fontsize=14)
    fig.savefig(Path("docs") / "changes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
