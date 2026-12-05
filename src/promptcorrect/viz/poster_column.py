"""Figures drawn at the width of a poster column, so the font sizes are the printed sizes. Owner: P1 (P3's tables).

The poster (`30 x 40 in`, 2880 x 3840 px at 96 dpi) puts figures in columns about 7.7 in (left / right) and 10.3 in (centre)
wide. A figure wider than its column is scaled down, and so is its text: a 20 in wide figure with 16 pt text ends up at
about 8 pt. These functions draw at the column width with 14-17 pt text, so what you see is what is printed.

Inputs are the long tables built by `scripts/make_final_results.py` (`load(...)`); the row styles are passed in so there is
one definition of colours and markers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CENTER_W, SIDE_W = 10.2, 7.6          # inches, content width of the centre and the side columns
FONT = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14}
TITLE = {"gt": "GT box", "grounding_dino": "Grounding DINO\nbox", "sam3_text": "SAM 3 text\nbox",
         "perturbed": "Perturbed box\n(synthetic)"}


SHORT = {"gt": "GT" + chr(10) + "box", "grounding_dino": "Grounding" + chr(10) + "DINO box", "sam3_text": "SAM 3" + chr(10) + "text box",
         "perturbed": "Perturbed" + chr(10) + "(synthetic)"}


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def gain_vs_harm(h: pd.DataFrame, rows: dict, sources: list[str], path: Path) -> None:
    """Gain on failing masks vs harm on good masks, one panel per prompt source (centre column)."""
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(1, len(sources), figsize=(CENTER_W, 4.8), sharey=True)
        for ax, src in zip(axes, sources):
            d = h[h.source == src].pivot_table(index="row", columns="start", values=["mean_gain", "harm_rate"])
            for row, (_, fb, color, marker) in rows.items():
                if row not in d.index:
                    continue
                x, y = 100 * d.loc[row, ("harm_rate", ">=0.75")], d.loc[row, ("mean_gain", "<0.75")]
                ax.scatter(x, y, s=260 if marker == "*" else 110, marker=marker, zorder=3, linewidths=2.2,
                           facecolors="none" if fb else color, edgecolors=color, label=row)
            ax.axhline(0, color="#bbbbbb", lw=1, zorder=1)
            ax.axvline(5, color="#777777", lw=1.2, ls="--", zorder=1)
            ax.set_title(TITLE[src], fontsize=15)
            ax.set_xticks([0, 20, 40] if src == "perturbed" else [0, 10, 20])
            ax.set_ylim(-0.03, 0.185)
            ax.set_yticks([0, 0.05, 0.10, 0.15])
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("mean IoU gain on\nfailing masks")
        fig.supxlabel("harm on good masks (%)", fontsize=16, y=0.25)
        handles, labels = axes[0].get_legend_handles_labels()
        limit = Line2D([], [], color="#777777", lw=1.2, ls="--")
        fig.legend([*handles, limit], [*labels, "5% harm limit"], loc="lower center", ncol=4, frameon=False,
                   fontsize=13, bbox_to_anchor=(0.5, 0.055), columnspacing=1.2, handletextpad=0.4)
        fig.text(0.5, 0.0, "filled = no feedback    hollow = previous logits fed back", ha="center", fontsize=13,
                 color="#444444")
        fig.tight_layout(rect=(0, 0.31, 1, 1))
        _save(fig, path)


def transfer(h: pd.DataFrame, rules: list[str], source_label: dict, path: Path, width: float = CENTER_W,
             height: float = 4.8, short: bool = False) -> None:
    """v1's gain on failing masks: synthetic boxes vs real prompts, with the best rule and the ideal click (centre)."""
    f = h[h.start == "<0.75"]
    order = ["perturbed", "gt", "grounding_dino", "sam3_text"]
    best_rule = f[f.row.isin(rules)].groupby("source").mean_gain.max()
    bars = {"best rule": (best_rule, "#D55E00"),
            "corrector v1 +fb": (f[f.row == "corrector v1 +fb"].set_index("source").mean_gain, "#0072B2"),
            "ideal click +fb": (f[f.row == "ideal click +fb"].set_index("source").mean_gain, "#000000")}
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(figsize=(width, height))
        w = 0.27
        for i, (name, (v, color)) in enumerate(bars.items()):
            v = v.reindex(order)
            xs = [k + (i - 1) * (w + 0.02) for k in range(len(order))]
            ax.bar(xs, v, width=w, color=color, label=name)
            for x, y in zip(xs, v):
                ax.annotate(f"{y:+.3f}", (x, y), xytext=(0, 4), textcoords="offset points", ha="center",
                            va="bottom", fontsize=13, color="#222222", rotation=90)
        names = SHORT if short else TITLE
        ax.set_xticks(range(len(order)), [names[s] for s in order])
        top = 1.72 * max(v.max() for v, _ in bars.values())
        ax.set_ylim(top=top)
        ax.axvline(0.5, color="#bbbbbb", lw=1, ls="--")
        ax.text(0, top, "training-like", ha="center", va="top", fontsize=14, color="#666666")
        ax.text(2, top, "real prompts", ha="center", va="top", fontsize=14, color="#666666")
        ax.axhline(0, color="#999999", lw=1)
        ax.set_ylabel("mean IoU gain on\nfailing masks")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=13, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2,
                  handletextpad=0.5)
        fig.tight_layout()
        _save(fig, path)


def failure_bars(tables: Path, path: Path, labels: dict) -> None:
    """Share of first masks below IoU 0.75, split missed / IoU < 0.5 / 0.5-0.75 (side column), from demo_rq0_1 tables."""
    sources = ["gt", "grounding_dino", "sam3_text"]
    f = pd.read_csv(tables / "failure.csv").set_index("prompt_origin").loc[sources]
    missed = 1 - f.detected
    parts = {"missed (no detection)": (missed, "#999999"),
             "IoU < 0.5": (f["fail@0.5"] - missed, "#D55E00"),
             "IoU 0.5–0.75": (f["fail@0.75"] - f["fail@0.5"], "#F0E442")}
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(figsize=(SIDE_W, 4.9))
        bottom = pd.Series(0.0, index=f.index)
        for name, (v, color) in parts.items():
            ax.bar(range(len(sources)), v, bottom=bottom, color=color, edgecolor="white", linewidth=2, label=name,
                   width=0.62)
            for i, (b, hgt) in enumerate(zip(bottom, v)):
                if hgt >= 0.05:
                    ax.text(i, b + hgt / 2, f"{hgt:.0%}", ha="center", va="center", fontsize=14,
                            color="white" if color == "#D55E00" else "#222222")
            bottom = bottom + v
        for i, total in enumerate(bottom):
            ax.text(i, total + 0.012, f"{total:.0%}", ha="center", va="bottom", fontsize=17, fontweight="bold")
        ax.set_xticks(range(len(sources)), [labels[s].replace(" box", "\nbox") for s in sources])
        ax.set_ylim(0, 0.86)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylabel("first mask IoU < 0.75")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=14, loc="upper left")
        fig.tight_layout()
        _save(fig, path)


def rq3(table: pd.DataFrame, path: Path, width: float = SIDE_W, height: float = 4.0, source: str = "gt",
        harm_limit_pct: float = 5.0) -> None:
    """LVIS seen vs unseen: gain on failing masks and harm on good masks, two panels with rotated value labels."""
    methods = {"b3_unc_click": ("uncertainty click", "#D55E00"), "corrector_v1": ("corrector v1", "#0072B2"),
               "oracle_clicks": ("ideal click", "#000000")}
    t = table[table.prompt_origin == source]
    n = {(nov, s): int(t[(t.novelty == nov) & (t.start == s)].n.iloc[0]) for nov in ("seen", "unseen")
         for s in ("<0.75", ">=0.75")}
    panels = (("<0.75", "mean_gain", "Gain on failing\nmasks", 1, "{:+.3f}"),
              (">=0.75", "harm_rate", "Harm on good\nmasks (%)", 100, "{:.1f}"))
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(1, 2, figsize=(width, height))
        w = 0.27
        for ax, (start, col, title, scale, fmt) in zip(axes, panels):
            top = 0.0
            for i, (m, (label, color)) in enumerate(methods.items()):
                ys = [scale * float(t[(t.novelty == nov) & (t.method == m) & (t.start == start)][col].iloc[0])
                      for nov in ("seen", "unseen")]
                xs = [k + (i - 1) * (w + 0.03) for k in range(2)]
                ax.bar(xs, ys, width=w, color=color, label=label)
                for x, y in zip(xs, ys):
                    ax.annotate(fmt.format(y), (x, max(y, 0)), xytext=(0, 4), textcoords="offset points",
                                ha="center", va="bottom", fontsize=12.5, rotation=90)
                top = max(top, max(ys))
            ax.set_xticks(range(2), [f"seen\n(n={n[('seen', start)]:,})", f"unseen\n(n={n[('unseen', start)]:,})"])
            ax.set_title(title, fontsize=15)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-0.55, 1.55)
            ax.set_ylim(top=top * 1.75)
        axes[0].axhline(0, color="#888888", lw=1)
        axes[0].set_ylim(bottom=-0.04)
        limit = axes[1].axhline(harm_limit_pct, color="#555555", lw=1.2, ls="--")
        axes[1].set_ylim(0, 40)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend([*handles, limit], [*labels, f"{harm_limit_pct:.0f}% harm limit"], loc="lower center", ncol=2,
                   frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        _save(fig, path)
