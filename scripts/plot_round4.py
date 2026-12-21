"""Figures for README section 5 (round 4: extra training data, text, zero-shot).

Numbers are copied from the round-4 runs (dev set: tartisma1 + uzgun1 + halit1, 60 rows;
müziksiz ses, 2 s window, global model) and the TurEV LOSO check of train_multicorpus.py.
See docs/deney_notlari.md, "Tur 4".

    python scripts/plot_round4.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT, "font.family": "DejaVu Sans"})


def clean(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def models_chart():
    rows = [("Yalnız TurEV (önceki)", 0.49, GRAY),
            ("TurEV + MELD", 0.75, BLUE),
            ("TurEV + MELD + CREMA-D", 0.72, GRAY),
            ("TurEV + MELD + ShEMO", 0.69, GRAY),
            ("TurEV + MELD + metin", 0.66, GRAY),
            ("emotion2vec+ (eğitimsiz)", 0.47, GRAY),
            ('Hep "Üzgün" (referans)', 0.22, "#dcdcdc")]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for yi, (name, v, _) in zip(y, rows):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", color=TEXT, fontsize=10,
                fontweight="bold" if name == "TurEV + MELD" else "normal")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 (gerçek dizi klipleri, 60 satır)")
    ax.set_title("Hangi eğitim verisi gerçek konuşmada işe yaradı?", loc="left", color=TEXT, fontsize=12)
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "round4_models.png")


def grouped(ax, groups, series, colors, ylabel):
    n = len(series)
    x = np.arange(len(groups))
    width = 0.8 / n
    for i, ((name, vals), c) in enumerate(zip(series, colors)):
        xs = x - 0.4 + width * (i + 0.5)
        ax.bar(xs, vals, width=width - 0.03, color=c, label=name)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel)
    clean(ax, "y")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=n, fontsize=10)


def recall_chart():
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    grouped(ax, ["Kızgın", "Sakin", "Üzgün"],
            [("Yalnız TurEV", [0.65, 0.00, 0.90]),
             ("TurEV + MELD", [0.95, 0.45, 0.79]),
             ("TurEV + MELD + ShEMO", [0.65, 0.55, 0.86])],
            [GRAY, BLUE, ORANGE], "Recall")
    ax.set_title("Sınıf bazında: MELD, Sakin'i hiç bulamayan modeli düzeltti", loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "round4_recall.png")


def tradeoff_chart():
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    grouped(ax, ["Yalnız TurEV", "TurEV + MELD", "TurEV + MELD + ShEMO"],
            [("TurEV LOSO (stüdyo kaydı)", [0.543, 0.493, 0.511]),
             ("Gerçek dizi klipleri", [0.49, 0.75, 0.69])],
            [GRAY, BLUE], "Macro-F1")
    ax.set_title("Bedel: stüdyo kaydında biraz kayıp, gerçek konuşmada büyük kazanç", loc="left",
                 color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "round4_tradeoff.png")


if __name__ == "__main__":
    models_chart()
    recall_chart()
    tradeoff_chart()
    print("->", OUT)
