"""Poster demo strip: panels cut out of the per-case demo images, recomposed with poster-sized titles. Owner: P1.

`scripts/p1_make_demos.py` (GPU) writes one image per case, four panels each, plus `cases.json` with the IoUs. Those images
are 14 in wide, too wide for a poster column, so their text would shrink to about 10 pt. This module finds the four photo panels
in a case image, crops them, and lays several cases out as rows at the column width with the titles redrawn at 14 pt. The
photos and overlays are untouched; the IoU values in the titles come from `cases.json`. CPU only, no SAM 3 needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROW_LABELS = {"v1_helps": "v1 fixes a failing mask", "v1_abstains": "v1 abstains; one ideal click would have fixed it",
              "v1_hurts_failing": "v1's click makes a failing mask worse", "v1_hurts_good": "v1's click damages a good mask"}


def find_panels(img: np.ndarray, min_frac: float = 0.15) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) of the photo panels: runs of columns / rows that are mostly non-white."""
    nonwhite = (img[..., :3] < 245).any(axis=-1)

    def runs(frac):
        idx = np.flatnonzero(frac > min_frac)
        if idx.size == 0:
            return []
        cuts = np.flatnonzero(np.diff(idx) > 3)
        starts, ends = np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]
        return [(int(a), int(b) + 1) for a, b in zip(starts, ends) if b - a > 40]

    cols = runs(nonwhite.mean(axis=0))
    rows = runs(nonwhite.mean(axis=1))
    if not rows:
        return []
    # the photo rows are the tallest run; titles above them are shorter runs
    y0, y1 = max(rows, key=lambda r: r[1] - r[0])
    return [(x0, y0, x1, y1) for x0, x1 in cols]


def _titles(case: dict) -> list[str]:
    r, rec = case["replayed"], case["recorded"]
    s0 = r["s0"]
    out = ["GT box prompt", f"SAM 3 mask\nIoU {s0:.2f}"]
    if r["v1"] is None:
        out.append(f"v1: no click\nIoU {s0:.2f}")
    else:
        out.append(f"+ v1 click\nIoU {r['v1']:.2f} ({r['v1'] - s0:+.2f})")
    if r["orc"] is None:
        out.append("ideal click\nnone left")
    else:
        out.append(f"+ ideal click\nIoU {r['orc']:.2f} ({r['orc'] - s0:+.2f})")
    return out


def compose(demo_dir: Path, picks: list[tuple[str, int]], path: Path, width_in: float = 10.2) -> None:
    """`picks`: [(case_key, k)] -> rows from `<demo_dir>/<case_key>_<k>.png`; the k-th case of that type in cases.json."""
    meta = json.loads((demo_dir / "cases.json").read_text())["cases"]
    rows = []
    for key, k in picks:
        case = [c for c in meta if c["case"] == key][k - 1]
        img = np.asarray(Image.open(demo_dir / f"{key}_{k}.png").convert("RGB"))
        boxes = find_panels(img)
        if len(boxes) != 4:
            raise ValueError(f"{key}_{k}.png: found {len(boxes)} panels, expected 4")
        rows.append((key, case, [img[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]))
    gap, label_h, title_h, row_gap = 0.06, 0.45, 0.62, 0.1
    panel_w = (width_in - 3 * gap) / 4
    panel_hs = [panel_w * (r[2][0].shape[0] / r[2][0].shape[1]) for r in rows]
    total_h = sum(label_h + title_h + h + row_gap for h in panel_hs)
    with plt.rc_context({"font.size": 14}):
        fig = plt.figure(figsize=(width_in, total_h))
        top = total_h
        for (key, case, panels), ph in zip(rows, panel_hs):
            fig.text(0, (top - label_h * 0.85) / total_h, ROW_LABELS[key], fontsize=16, fontweight="bold",
                     va="center", ha="left")
            y0 = top - label_h - title_h - ph
            for i, (panel, title) in enumerate(zip(panels, _titles(case))):
                ax = fig.add_axes([i * (panel_w + gap) / width_in, y0 / total_h, panel_w / width_in, ph / total_h])
                ax.imshow(panel)
                ax.axis("off")
                fig.text((i * (panel_w + gap) + panel_w / 2) / width_in, (y0 + ph + 0.06) / total_h, title, fontsize=14,
                         ha="center", va="bottom", linespacing=1.15)
            top = y0 - row_gap
        fig.savefig(path, dpi=250, bbox_inches="tight")
        plt.close(fig)
