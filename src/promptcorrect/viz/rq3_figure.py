"""RQ3 poster figure: corrector v1 on seen vs unseen LVIS categories. Owner: P1 (P3's tables).

Reads `harm_by_start_novelty.csv` (written by `scripts/summarize_rq0.py` for a run with both novelty values) and draws
two panels: mean IoU gain on failing masks (start < 0.75) and harm on good masks (start >= 0.75), seen vs unseen.
Fonts are sized for a 30 x 40 inch poster (the figure is about 13 x 5 inches, printed at about that width).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Same colours as the other final figures (Okabe-Ito).
METHODS = {"b3_unc_click": ("uncertainty click", "#D55E00"),
           "corrector_v1": ("corrector v1", "#0072B2"),
           "oracle_clicks": ("ideal click (upper bound)", "#000000")}
NOVELTY = ("seen", "unseen")
PANELS = (  # start bin, column, title, scale, label format
    ("<0.75", "mean_gain", "Gain on failing masks\n(start IoU < 0.75)", 1, "{:+.3f}"),
    (">=0.75", "harm_rate", "Harm on good masks\n(start IoU ≥ 0.75)", 100, "{:.1f}%"),
)


def _draw(table: pd.DataFrame, path: Path, source: str, harm_limit_pct: float) -> None:
    t = table[table.prompt_origin == source]
    missing = [(n, m) for n in NOVELTY for m in METHODS if t[(t.novelty == n) & (t.method == m)].empty]
    if missing:
        raise ValueError(f"table has no rows for {missing}")
    n_obj = {(n, s): int(t[(t.novelty == n) & (t.start == s)].n.iloc[0]) for n in NOVELTY for s, *_ in PANELS}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    w = 0.26
    for ax, (start, col, title, scale, fmt) in zip(axes, PANELS):
        top = 0.0
        for i, (m, (label, color)) in enumerate(METHODS.items()):
            ys = [scale * float(t[(t.novelty == n) & (t.method == m) & (t.start == start)][col].iloc[0])
                  for n in NOVELTY]
            xs = [k + (i - 1) * (w + 0.03) for k in range(2)]
            ax.bar(xs, ys, width=w, color=color, label=label)
            for x, y in zip(xs, ys):
                ax.annotate(fmt.format(y), (x, y), xytext=(0, 4 if y >= 0 else -4), textcoords="offset points",
                            ha="center", va="bottom" if y >= 0 else "top", fontsize=13)
            top = max(top, max(ys))
        ax.set_xticks(range(2), [f"{n} categories\n(n = {n_obj[(n, start)]:,})" for n in NOVELTY])
        ax.set_title(title, fontsize=17, pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(top=top * 1.15)
    axes[0].axhline(0, color="#888888", lw=1)
    axes[0].set_ylim(bottom=-0.035)
    axes[0].set_ylabel("mean IoU gain after one click")
    limit = axes[1].axhline(harm_limit_pct, color="#555555", lw=1.2, ls="--")
    axes[1].set_ylabel("masks made worse (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend([*handles, limit], [*labels, f"{harm_limit_pct:.0f}% harm limit"], loc="lower center", ncol=4,
               frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("LVIS val, GT boxes, one step with logit feedback: v1 hurts on seen and unseen categories",
                 fontsize=16)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def rq3_figure(table: pd.DataFrame, path: Path, source: str = "gt", harm_limit_pct: float = 5.0) -> None:
    with plt.rc_context({"font.size": 16}):
        _draw(table, path, source, harm_limit_pct)
