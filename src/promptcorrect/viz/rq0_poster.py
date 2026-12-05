"""RQ0 poster figures from the committed summary tables of a run (CPU, seconds). Owner: P1 (P3's tables).

Poster-sized versions of the RQ0 figures, built from `results/<run>/tables/{failure,click_curve,click_curve_failures,
noc,noc_failures}.csv` so no per-object file is needed:

  rq0_failure_bars      share of objects whose first mask has IoU < 0.75, split into missed / IoU < 0.5 / 0.5-0.75
  rq0_click_curves      best-so-far IoU after k ideal clicks, all detected objects and failing masks
  rq0_unreached         share of objects that never reach IoU 0.85 within 5 ideal clicks
  rq0_overconfidence    SAM 3's predicted IoU vs its real IoU on detected objects

Colours follow `viz/rq0_figures.py` (Okabe-Ito), one fixed colour per prompt source in every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLOR = {"gt": "#000000", "grounding_dino": "#E69F00", "sam3_text": "#0072B2"}
LABEL = {"gt": "GT box", "grounding_dino": "Grounding DINO box", "sam3_text": "SAM 3 text box"}
SOURCES = tuple(COLOR)
POSTER = {"font.size": 16, "axes.titlesize": 18, "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15}


def _read(tables: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(tables / f"{name}.csv").set_index("prompt_origin").loc[list(SOURCES)]


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def failure_bars(tables: Path, path: Path) -> None:
    f = _read(tables, "failure")
    missed = 1 - f.detected
    if (f["fail@0.5"] < missed - 1e-9).any():
        raise ValueError("fail@0.5 must include the missed detections")
    parts = {"missed (no detection)": (missed, "#999999"),
             "IoU < 0.5": (f["fail@0.5"] - missed, "#D55E00"),
             "IoU 0.5 – 0.75": (f["fail@0.75"] - f["fail@0.5"], "#F0E442")}
    with plt.rc_context(POSTER):
        fig, ax = plt.subplots(figsize=(9.5, 5.6))
        bottom = pd.Series(0.0, index=f.index)
        for name, (v, color) in parts.items():
            ax.bar([LABEL[s] for s in f.index], v, bottom=bottom, color=color, edgecolor="white", linewidth=2,
                   label=name, width=0.62)
            for i, (b, h) in enumerate(zip(bottom, v)):
                if h >= 0.04:
                    ax.text(i, b + h / 2, f"{h:.0%}", ha="center", va="center", fontsize=14,
                            color="white" if color == "#D55E00" else "#222222")
            bottom = bottom + v
        for i, total in enumerate(bottom):
            ax.text(i, total + 0.012, f"{total:.0%}", ha="center", va="bottom", fontsize=18, fontweight="bold")
        ax.set_ylim(0, bottom.max() + 0.12)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylabel("share of objects with first mask IoU < 0.75")
        ax.set_title(f"How often the first mask fails (n = {int(f.n.iloc[0]):,} COCO val objects)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=15, loc="upper left")
        _save(fig, path)


def click_curves(tables: Path, path: Path) -> None:
    panels = (("click_curve", "All detected objects"), ("click_curve_failures", "Failing masks (first IoU < 0.75)"))
    with plt.rc_context(POSTER):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
        for ax, (name, title) in zip(axes, panels):
            c = _read(tables, name) if name == "click_curve_failures" else \
                pd.read_csv(tables / "click_curve.csv").set_index("prompt_origin").loc[list(SOURCES)]
            ks = [k for k in c.columns if k != "n"]
            for s in SOURCES:
                y = c.loc[s, ks].astype(float)
                ax.plot([int(k) for k in ks], y, marker="o", ms=8, lw=3, color=COLOR[s], label=LABEL[s])
            ax.set_xlabel("ideal clicks added to the box")
            ax.set_title(f"{title}\n(n = " + " / ".join(f"{int(c.loc[s, 'n']):,}" for s in SOURCES) + ")", fontsize=16)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("mean IoU (best so far)")
        axes[0].legend(frameon=False, fontsize=14, loc="lower right")
        _save(fig, path)


def unreached(tables: Path, path: Path) -> None:
    allo, fail = _read(tables, "noc")["not_reached@85"], _read(tables, "noc_failures")["not_reached@85"]
    with plt.rc_context(POSTER):
        fig, ax = plt.subplots(figsize=(10, 5.6))
        w = 0.36
        for j, (name, v, hatch) in enumerate((("all detected objects", allo, ""), ("failing masks", fail, "//"))):
            xs = [i + (j - 0.5) * (w + 0.03) for i in range(len(SOURCES))]
            ax.bar(xs, v, width=w, color=[COLOR[s] for s in SOURCES], hatch=hatch, edgecolor="white", linewidth=1.5)
            for x, y in zip(xs, v):
                ax.text(x, y + 0.012, f"{y:.0%}", ha="center", va="bottom", fontsize=15)
        ax.set_xticks(range(len(SOURCES)), [LABEL[s].replace(" box", "\nbox") for s in SOURCES])
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylabel("never reach IoU 0.85 in 5 ideal clicks")
        ax.set_title("Even 5 ideal clicks often fall short")
        ax.spines[["top", "right"]].set_visible(False)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(fc="#888888", ec="white", label="all detected objects"),
                           Patch(fc="#888888", ec="white", hatch="//", label="failing masks (first IoU < 0.75)")],
                  frameon=False, fontsize=14, loc="upper left")
        _save(fig, path)


def overconfidence(tables: Path, path: Path) -> None:
    f = _read(tables, "failure")
    with plt.rc_context(POSTER):
        fig, ax = plt.subplots(figsize=(9.5, 5.6))
        w = 0.36
        for j, (name, col, color) in enumerate((("real IoU", "mean_iou_detected", "#56B4E9"),
                                                ("SAM 3's predicted IoU", "pred_iou", "#CC79A7"))):
            xs = [i + (j - 0.5) * (w + 0.03) for i in range(len(SOURCES))]
            ax.bar(xs, f[col], width=w, color=color, label=name)
            for x, y in zip(xs, f[col]):
                ax.text(x, y + 0.01, f"{y:.2f}", ha="center", va="bottom", fontsize=15)
        ax.set_xticks(range(len(SOURCES)), [LABEL[s].replace(" box", "\nbox") for s in SOURCES])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("mean IoU of detected objects")
        ax.set_title("SAM 3 overestimates its own mask quality")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=15, loc="upper center", ncol=2)
        _save(fig, path)


def make_all(tables: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, fn in (("rq0_failure_bars", failure_bars), ("rq0_click_curves", click_curves),
                     ("rq0_unreached", unreached), ("rq0_overconfidence", overconfidence)):
        fn(tables, out_dir / f"{name}.png")
        made.append(out_dir / f"{name}.png")
    return made
