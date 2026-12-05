"""Qualitative demo cases for the poster: where the corrector helps, abstains, and hurts. Owner: P1.

Pipeline (the GPU part is only `replay_image`, the rest is CPU):

  1. `select_cases` reads a finished RQ0 run (`results.parquet` with the b0_none, corrector_v1 and oracle_clicks rows)
     and picks objects per case type, deterministically (seeded draw among the strongest candidates).
  2. `replay_image` re-runs SAM 3 on the selected objects exactly as `eval/rq0.py` does (all GT boxes of the image in one
     batch, one corrector click with logit feedback, one ideal click) and keeps masks and click positions.
  3. `render_cases` draws one row per case: box prompt, SAM 3 mask, mask after the v1 click, after the ideal click.

The replay is checked against the recorded IoUs: SAM 3's batch composition changes outputs slightly, so a small gap is
expected only if the same batches are not used; `replay_image` batches all GT boxes of the image like the eval does.
"""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from promptcorrect.data.records import decode_rle  # noqa: E402
from promptcorrect.eval.metrics import iou  # noqa: E402
from promptcorrect.eval.oracle_clicks import run_oracle  # noqa: E402
from promptcorrect.types import Prompt  # noqa: E402

FAIL = 0.75
# key -> (poster title, row filter, score to rank candidates). `s0`: step-0 IoU, `v1`: IoU after the corrector's
# click (NaN = it abstained), `orc`: IoU after one ideal click.
CASES = {
    "v1_helps": ("v1 fixes a failing mask", lambda d: (d.s0 < FAIL) & d.v1.notna() & (d.v1 - d.s0 > 0.03),
                 lambda d: d.v1 - d.s0),
    "v1_abstains": ("v1 abstains, an ideal click would help",
                    lambda d: (d.s0 < FAIL) & d.v1.isna() & (d.orc - d.s0 > 0.10), lambda d: d.orc - d.s0),
    "v1_hurts_failing": ("v1's click makes a failing mask worse",
                         lambda d: (d.s0 < FAIL) & d.v1.notna() & (d.s0 - d.v1 > 0.05), lambda d: d.s0 - d.v1),
    "v1_hurts_good": ("v1's click damages a good mask",
                      lambda d: (d.s0 >= FAIL) & d.v1.notna() & (d.s0 - d.v1 > 0.05), lambda d: d.s0 - d.v1),
}
COLOR = {"mask": "#E69F00", "gt": "#009E73", "box": "#56B4E9", "pos": "#0072B2", "neg": "#D55E00"}


@dataclass
class Case:
    key: str
    title: str
    obj_id: str
    image_id: int
    size_bin: str
    recorded: dict                      # s0, v1, orc from the RQ0 run
    replay: dict = field(default_factory=dict)  # filled by replay_image


def per_object(df: pd.DataFrame, source: str = "gt") -> pd.DataFrame:
    """One row per object: step-0 IoU `s0`, IoU after the v1 click `v1` (NaN if it abstained), after one ideal click."""
    d = df[df.prompt_origin == source]

    def step(method, k):
        x = d[(d.method == method) & (d.step == k)].drop_duplicates("obj_id").set_index("obj_id")
        return x.iou

    s0 = d[(d.method == "b0_none") & (d.step == 0)].drop_duplicates("obj_id").set_index("obj_id")
    out = pd.DataFrame({"s0": s0.iou, "size_bin": s0.size_bin, "image_id": s0.image_id})
    out["v1"], out["orc"] = step("corrector_v1", 1), step("oracle_clicks", 1)
    return out.dropna(subset=["s0"])


def select_cases(df: pd.DataFrame, n_per_case: int = 2, seed: int = 0, source: str = "gt", pool: int = 25,
                 keys: tuple[str, ...] | None = None) -> list[Case]:
    """Pick `n_per_case` objects per case type: a seeded draw among the `pool` highest-scoring candidates, preferring
    medium and large objects (small ones are hard to see on a poster). Never uses the same object twice."""
    table = per_object(df, source)
    rng = np.random.default_rng(seed)
    taken: set[str] = set()
    cases: list[Case] = []
    for key in keys or CASES:
        title, keep, score = CASES[key]
        cand = table[keep(table)].assign(score=lambda d: score(d))
        cand = cand[~cand.index.isin(taken)]
        big = cand[cand.size_bin != "small"]
        cand = big if len(big) >= n_per_case else cand
        top = cand.sort_values("score", ascending=False).head(pool)
        if top.empty:
            continue
        for obj_id in rng.choice(top.index.to_numpy(), size=min(n_per_case, len(top)), replace=False):
            r = table.loc[obj_id]
            taken.add(obj_id)
            cases.append(Case(key, title, str(obj_id), int(r.image_id), str(r.size_bin),
                              {"s0": float(r.s0), "v1": None if np.isnan(r.v1) else float(r.v1),
                               "orc": None if np.isnan(r.orc) else float(r.orc)}))
    return cases


def replay_image(segmenter, policy, image: np.ndarray, records: list, targets: set[str]) -> dict[str, dict]:
    """Masks and clicks for the `targets` objects of one image, as `eval/rq0.py` computes them (GT boxes in one
    batch, one v1 click with logit feedback, one ideal click). `records`: all object records of the image."""
    segmenter.set_image(records[0].image_id)
    prompts = [Prompt(box=list(r.gt_box), origin="gt") for r in records]
    outs = segmenter.predict(prompts)
    image_t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).contiguous()
    res = {}
    for rec, prompt, out in zip(records, prompts, outs):
        if rec.obj_id not in targets:
            continue
        gt = decode_rle(rec.gt_mask)
        logits0 = segmenter.to_full_res(out.mask_logits)
        mask0 = (logits0 > 0).cpu().numpy()
        r = {"image": image, "gt": gt, "box": list(rec.gt_box), "mask0": mask0, "iou0": iou(mask0, gt),
             "v1_click": None, "v1_mask": None, "v1_iou": None, "orc_click": None, "orc_mask": None, "orc_iou": None}
        click = policy.decide(policy.view(image_t, logits0, prompt.box, []))
        if click is not None:
            o1 = segmenter.predict([policy.next_prompt(prompt, [click], out)])[0]
            m1 = segmenter.full_res_mask(o1)
            r.update(v1_click=click, v1_mask=m1, v1_iou=iou(m1, gt))
        tr = run_oracle(segmenter, prompt, gt, 1, start=out, keep_masks=True)
        if tr.clicks:
            r.update(orc_click=tr.clicks[0], orc_mask=tr.masks[1], orc_iou=tr.ious[1])
        res[rec.obj_id] = r
    return res


def _window(box, hw, context=0.6, min_side=48):
    H, W = hw
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(max(x1 - x0, y1 - y0) * (1 + 2 * context) / 2, min_side / 2)
    return (int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, W)), int(min(cy + half, H)))


def _draw_click(ax, click, win):
    if click is None:
        return
    x, y, label = click
    c = COLOR["pos"] if label == 1 else COLOR["neg"]
    ax.scatter([x - win[0]], [y - win[1]], s=520, color=c, edgecolors="white", linewidths=3, zorder=5)
    ax.text(x - win[0], y - win[1], "+" if label == 1 else "−", color="white", ha="center", va="center",
            fontsize=22, fontweight="bold", zorder=6)


def _panel(ax, r, mask, win, title, click=None, box=False, note=None):
    x0, y0, x1, y1 = win
    ax.imshow(r["image"][y0:y1, x0:x1])
    if mask is not None:
        ov = np.zeros((*mask[y0:y1, x0:x1].shape, 4))
        ov[mask[y0:y1, x0:x1]] = (*matplotlib.colors.to_rgb(COLOR["mask"]), 0.55)
        ax.imshow(ov)
    ax.contour(r["gt"][y0:y1, x0:x1].astype(float), levels=[0.5], colors=COLOR["gt"], linewidths=3)
    if box:
        bx0, by0, bx1, by1 = r["box"]
        ax.add_patch(plt.Rectangle((bx0 - x0, by0 - y0), bx1 - bx0, by1 - by0, fill=False, ec=COLOR["box"], lw=3.5,
                                   ls="--"))
    _draw_click(ax, click, win)
    if note:
        ax.text(0.5, 0.06, note, transform=ax.transAxes, ha="center", va="bottom", fontsize=15, color="white",
                bbox=dict(boxstyle="round", fc="#333333", ec="none", alpha=0.85))
    ax.set_title(title, fontsize=17)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_row(axes, case: Case) -> None:
    r = case.replay
    win = _window(r["box"], r["gt"].shape)
    _panel(axes[0], r, None, win, "GT box prompt", box=True)
    _panel(axes[1], r, r["mask0"], win, f"SAM 3 mask\nIoU {r['iou0']:.2f}")
    if r["v1_mask"] is None:
        _panel(axes[2], r, r["mask0"], win, f"v1: no click\nIoU {r['iou0']:.2f}", note="abstains")
    else:
        _panel(axes[2], r, r["v1_mask"], win, f"+ v1 click\nIoU {r['v1_iou']:.2f} ({r['v1_iou'] - r['iou0']:+.2f})",
               click=r["v1_click"])
    if r["orc_mask"] is None:
        _panel(axes[3], r, r["mask0"], win, f"ideal click\nIoU {r['iou0']:.2f}", note="no click left")
    else:
        _panel(axes[3], r, r["orc_mask"], win,
               f"+ ideal click\nIoU {r['orc_iou']:.2f} ({r['orc_iou'] - r['iou0']:+.2f})", click=r["orc_click"])
    axes[0].set_ylabel(textwrap.fill(case.title, 22), fontsize=16, labelpad=10)


def render_cases(cases: list[Case], out_dir: Path, cell: float = 3.6) -> list[Path]:
    """One combined figure (`demo_cases.png`) and one figure per case (`<key>_<k>.png`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = [c for c in cases if c.replay]
    paths = []
    with plt.rc_context({"font.size": 14}):
        if cases:
            fig, axes = plt.subplots(len(cases), 4, figsize=(4 * cell, len(cases) * (cell + 0.5)), squeeze=False)
            for ax_row, c in zip(axes, cases):
                draw_row(ax_row, c)
            fig.tight_layout()
            paths.append(out_dir / "demo_cases.png")
            fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
            plt.close(fig)
        counts: dict[str, int] = {}
        for c in cases:
            k = counts[c.key] = counts.get(c.key, 0) + 1
            fig, axes = plt.subplots(1, 4, figsize=(4 * cell, cell + 0.7), squeeze=False)
            draw_row(axes[0], c)
            fig.tight_layout()
            paths.append(out_dir / f"{c.key}_{k}.png")
            fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
            plt.close(fig)
    return paths


def write_manifest(cases: list[Case], path: Path, source_run: str) -> None:
    """Which objects are shown and the IoUs, recorded (RQ0 run) vs replayed, so the figure is traceable."""
    rows = []
    for c in cases:
        r = c.replay
        rows.append({"case": c.key, "obj_id": c.obj_id, "image_id": c.image_id, "size_bin": c.size_bin,
                     "recorded": c.recorded,
                     "replayed": {"s0": r.get("iou0"), "v1": r.get("v1_iou"), "orc": r.get("orc_iou")} if r else None,
                     "v1_click": r.get("v1_click") if r else None, "orc_click": r.get("orc_click") if r else None})
    path.write_text(json.dumps({"source_run": source_run, "cases": rows}, indent=2) + "\n")
