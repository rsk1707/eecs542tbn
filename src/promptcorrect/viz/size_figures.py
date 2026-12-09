"""Figures for the size analysis, drawn from the tables of `size_analysis.run_all` (CPU). Owner: P1."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from promptcorrect.viz.size_analysis import SIZES  # noqa: E402

V1, IDEAL, GREY = "#0072B2", "#000000", "#999999"
FONT = {"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13}
SETTINGS = [("coco_val", "gt", "COCO\nGT box"), ("coco_val", "grounding_dino", "COCO\nGrounding DINO"),
            ("coco_val", "sam3_text", "COCO\nSAM 3 text"), ("lvis_val_5000", "gt", "LVIS\nGT box")]
V1_SETTINGS = [("coco_val v1 (synthetic-only)", "gt", "COCO GT box"),
               ("coco_val v1 (synthetic-only)", "grounding_dino", "COCO Grounding DINO"),
               ("coco_val v1 (synthetic-only)", "sam3_text", "COCO SAM 3 text"),
               ("lvis_val_5000 seen", "gt", "LVIS seen"), ("lvis_val_5000 unseen", "gt", "LVIS unseen")]


def _bars(ax, x, y, lo, hi, width, color, label):
    ax.bar(x, y, width=width, color=color, label=label)
    ax.errorbar(x, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], fmt="none", ecolor="#333333", lw=1.2, capsize=3)


def difficulty_figure(tables: dict[str, pd.DataFrame], path: Path) -> None:
    d, th = tables["difficulty"], tables["difficulty_thinness"]
    with plt.rc_context(FONT):
        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
        colors = {"small": "#D55E00", "medium": "#E69F00", "large": "#56B4E9"}
        w = 0.26
        for i, sz in enumerate(SIZES):
            r = [d[(d.set == s) & (d.source == src) & (d["size"] == sz)].iloc[0] for s, src, _ in SETTINGS]
            x = np.arange(len(SETTINGS)) + (i - 1) * (w + 0.02)
            y = np.array([q.fail75 for q in r]); lo = np.array([q.fail75_lo for q in r]); hi = np.array([q.fail75_hi for q in r])
            _bars(a, x, y, lo, hi, w, colors[sz], sz)
        a.set_xticks(range(len(SETTINGS)), [s[2] for s in SETTINGS])
        a.set_ylabel("first mask IoU < 0.75\n(missed objects count as failures)")
        a.set_title("Failure rate by object size")
        a.legend(frameon=False, title="object size")
        a.spines[["top", "right"]].set_visible(False)
        for i, (s, src) in enumerate(((SETTINGS[0][0], SETTINGS[0][1]), (SETTINGS[3][0], SETTINGS[3][1]))):
            t = th[(th.set == s) & (th.source == src)]
            cats = ["compact", "mid", "thin"]
            for j, sz in enumerate(SIZES):
                y = np.array([t[(t["size"] == sz) & (t.thinness == c)].fail75.iloc[0] for c in cats])
                lo = np.array([t[(t["size"] == sz) & (t.thinness == c)].fail75_lo.iloc[0] for c in cats])
                hi = np.array([t[(t["size"] == sz) & (t.thinness == c)].fail75_hi.iloc[0] for c in cats])
                x = np.arange(3) + (j - 1) * (w + 0.02) + i * 3.8
                _bars(b, x, y, lo, hi, w, colors[sz], sz if i == 0 else None)
        b.set_xticks([*range(3), *(3.8 + np.arange(3))], ["compact", "mid", "thin"] * 2)
        b.text(1, 1.02, "COCO val, GT box", ha="center", transform=b.get_xaxis_transform(), fontsize=12)
        b.text(4.8, 1.02, "LVIS val, GT box", ha="center", transform=b.get_xaxis_transform(), fontsize=12)
        b.set_title("...split by shape (thinness tertile)", pad=22)
        b.set_ylabel("first mask IoU < 0.75")
        b.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def corrector_figure(tables: dict[str, pd.DataFrame], path: Path) -> None:
    c = tables["corrector_by_size"]
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(1, len(V1_SETTINGS), figsize=(15, 4.4), sharey=True)
        w = 0.36
        for ax, (s, src, title) in zip(axes, V1_SETTINGS):
            r = [c[(c.set == s) & (c.source == src) & (c["size"] == sz)].iloc[0] for sz in SIZES]
            x = np.arange(3)
            _bars(ax, x - w / 2 - 0.01, np.array([q.gain_fail_corrector_v1 for q in r]),
                  np.array([q.gain_fail_corrector_v1_lo for q in r]), np.array([q.gain_fail_corrector_v1_hi for q in r]),
                  w, V1, "corrector v1")
            _bars(ax, x + w / 2 + 0.01, np.array([q.gain_fail_oracle_clicks for q in r]),
                  np.array([q.gain_fail_oracle_clicks_lo for q in r]), np.array([q.gain_fail_oracle_clicks_hi for q in r]),
                  w, IDEAL, "one ideal click")
            ax.axhline(0, color=GREY, lw=1)
            ax.set_xticks(x, [f"{sz}\n(n={q.n_fail})" for sz, q in zip(SIZES, r)])
            ax.set_title(title, fontsize=13)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("mean IoU gain on failing masks")
        axes[0].legend(frameon=False, loc="upper left", fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def shape_figure(tables: dict[str, pd.DataFrame], path: Path) -> None:
    c = tables["corrector_thinness_strata"]
    sets = [("coco_val", "gt", "COCO GT box"), ("coco_val", "grounding_dino", "COCO Grounding DINO"),
            ("coco_val", "sam3_text", "COCO SAM 3 text"), ("lvis_val_5000", "gt", "LVIS GT box")]
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(1, len(sets), figsize=(14, 4.2), sharey=False)
        w = 0.36
        for ax, (s, src, title) in zip(axes, sets):
            for j, (shape, color) in enumerate((("compact/mid", V1), ("thin", "#CC79A7"))):
                r = [c[(c.set == s) & (c.source == src) & (c["size"] == sz) & (c["shape"] == shape)].iloc[0] for sz in SIZES]
                _bars(ax, np.arange(3) + (j - 0.5) * (w + 0.02), np.array([q.gain_corrector_v1 for q in r]),
                      np.array([q.gain_corrector_v1_lo for q in r]), np.array([q.gain_corrector_v1_hi for q in r]),
                      w, color, shape if shape != "thin" else "thin (top third)")
            ax.axhline(0, color=GREY, lw=1)
            ax.set_xticks(range(3), SIZES)
            ax.set_title(title, fontsize=13)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("v1 mean IoU gain on failing masks")
        axes[0].legend(frameon=False, fontsize=11, loc="upper left")
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def make_figures(tables: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "size_difficulty.png", out / "size_v1_gain.png", out / "size_shape_v1_gain.png"]
    difficulty_figure(tables, paths[0])
    corrector_figure(tables, paths[1])
    shape_figure(tables, paths[2])
    return paths
