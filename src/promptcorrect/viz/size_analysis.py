"""Size-wise analysis of the committed per-object results (CPU, seconds). Owner: P1 (reads P3's `results.parquet`).

Two questions from the poster session:
  1. Are small objects genuinely harder (before any correction), and how much can one ideal click still add on them?
  2. Does corrector v1 help only on large objects, or is that just because large objects have more room?

Everything is computed from the long results table (one row per object x prompt source x method x step), with the same
trace definition as `eval/aggregate.harm_table` (tests check that the point estimates agree). Confidence intervals are
percentile bootstrap intervals that resample IMAGES, not objects, because objects in one image are correlated.
Prompt sources (GT box / Grounding DINO / SAM 3 text) are analysed one at a time: they reuse the same objects, so
pooling them would overstate the sample size.

Only the three COCO size bins (`size_bin`) and `thinness` are in the results table; a finer size axis needs the object
records (area), which live on GreatLakes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from promptcorrect.eval.aggregate import ATTRS, HARM_MARGIN, TRACE, _keyed, initial

SIZES = ["small", "medium", "large"]
SPLIT = 0.75
START_BINS = [(0.0, 0.5), (0.5, 0.65), (0.65, SPLIT)]  # step-0 IoU ranges inside the failing set
N_BOOT = 2000


class Boot:
    """Image-clustered bootstrap for ratio statistics over one table of rows (one row per object)."""

    def __init__(self, image_ids, n_boot: int = N_BOOT, seed: int = 0):
        self.uniq, self.idx = np.unique(np.asarray(image_ids), return_inverse=True)
        n = len(self.uniq)
        self.W = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)

    def stat(self, num, den) -> tuple[float, np.ndarray]:
        """Point estimate and bootstrap draws of sum(num) / sum(den)."""
        s = np.bincount(self.idx, weights=np.asarray(num, float), minlength=len(self.uniq))
        c = np.bincount(self.idx, weights=np.asarray(den, float), minlength=len(self.uniq))
        with np.errstate(invalid="ignore", divide="ignore"):
            return (s.sum() / c.sum() if c.sum() else np.nan), (self.W @ s) / (self.W @ c)


def _put(row: dict, name: str, res, *, boots: dict | None = None) -> None:
    pt, draws = res
    ok = np.isfinite(draws)
    lo, hi = np.percentile(draws[ok], [2.5, 97.5]) if ok.sum() > 100 else (np.nan, np.nan)
    row[name], row[f"{name}_lo"], row[f"{name}_hi"] = pt, lo, hi
    if boots is not None:
        boots[name] = (pt, draws)


def _diff(row: dict, name: str, a, b) -> None:
    """a - b with the CI from the paired draws (both from the same resamples)."""
    _put(row, name, (a[0] - b[0], a[1] - b[1]))


def trace_table(df: pd.DataFrame, methods) -> pd.DataFrame:
    """One row per (object, source, method): step-0 IoU, final IoU, gain, acted / harmed / improved (as in harm_table)."""
    d = _keyed(df[df.method.isin(methods)]).sort_values("step")
    g = d.groupby(TRACE + ATTRS)
    t = pd.DataFrame({"iou0": g.iou.first(), "iou_final": g.iou.last(), "acted": g.step.max() > 0,
                      "image_id": g.image_id.first(), "thinness": g.thinness.first()}).reset_index()
    t["gain"] = t.iou_final - t.iou0
    t["harmed"] = t.iou_final < t.iou0 - HARM_MARGIN
    t["improved"] = t.iou_final > t.iou0 + HARM_MARGIN
    return t


def _wide(t: pd.DataFrame, src: str, methods) -> pd.DataFrame:
    """One row per object for one prompt source, with each method's gain/acted/harmed/improved as columns."""
    sel = t[t.prompt_origin == src]
    first = next(m for m in methods if (sel.method == m).any())
    base = sel[sel.method == first].set_index("obj_id")[["image_id", "size_bin", "novelty", "thinness", "iou0"]]
    parts = [sel[sel.method == m].set_index("obj_id")[["gain", "acted", "harmed", "improved"]].add_suffix(f"_{m}")
             for m in methods if (sel.method == m).any()]
    return base.join(parts, how="inner").reset_index()


# ------------------------------------------------------------------ 1. difficulty

def difficulty(df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step-0 quality by size and prompt source (missed detections count as IoU 0), plus small-minus-large gaps."""
    s0 = initial(df)
    rows, gaps = [], []
    for src, d in s0.groupby("prompt_origin"):
        d = d.reset_index(drop=True)
        b = Boot(d.image_id)
        iou, det = d.iou.to_numpy(float), d.detected.to_numpy(float)
        over = (d.pred_iou - d.iou).fillna(0).to_numpy(float)
        keep: dict[str, dict] = {}
        for sz in [*SIZES, "all"]:
            m = np.ones(len(d)) if sz == "all" else (d.size_bin == sz).to_numpy(float)
            row = {"set": label, "source": src, "size": sz, "n": int(m.sum())}
            bs: dict = {}
            _put(row, "detected", b.stat(det * m, m), boots=bs)
            _put(row, "mean_iou", b.stat(iou * m, m), boots=bs)
            _put(row, "fail50", b.stat((iou < 0.5) * m, m), boots=bs)
            _put(row, "fail75", b.stat((iou < SPLIT) * m, m), boots=bs)
            _put(row, "mean_iou_detected", b.stat(iou * m * det, m * det))
            _put(row, "overconfidence", b.stat(over * m * det, m * det))
            # of the masks that fail, how many are objects the prompt source never found
            _put(row, "missed_share_of_fail75", b.stat((1 - det) * m, (iou < SPLIT) * m))
            rows.append(row)
            keep[sz] = bs
        for other in ("medium", "large"):
            row = {"set": label, "source": src, "comparison": f"small - {other}"}
            for k in ("mean_iou", "fail50", "fail75", "detected"):
                _diff(row, k, keep["small"][k], keep[other][k])
            gaps.append(row)
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def thinness_strata(df: pd.DataFrame, label: str, source: str = "gt", n_bins: int = 3) -> pd.DataFrame:
    """fail@0.75 by size x thinness tertile: is the size effect only a thin-object effect?"""
    d = initial(df)
    d = d[d.prompt_origin == source].reset_index(drop=True)
    d["thin_bin"] = pd.qcut(d.thinness, n_bins, labels=["compact", "mid", "thin"])
    b = Boot(d.image_id)
    rows = []
    for sz in SIZES:
        for tb in d.thin_bin.cat.categories:
            m = ((d.size_bin == sz) & (d.thin_bin == tb)).to_numpy(float)
            row = {"set": label, "source": source, "size": sz, "thinness": tb, "n": int(m.sum())}
            _put(row, "fail75", b.stat((d.iou < SPLIT).to_numpy(float) * m, m))
            _put(row, "mean_iou", b.stat(d.iou.to_numpy(float) * m, m))
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. corrector by size

def corrector_by_size(df: pd.DataFrame, label: str, methods=("corrector_v1", "oracle_clicks", "b3_unc_click"),
                      sources=None, select: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Failing masks (step-0 IoU < 0.75) and good masks by size and source.

    Returns (by_size, gaps, strata): `by_size` has v1's gain, the ideal click's gain, v1's share of the ideal gain
    ("recovery"), how often v1 clicked and how those clicks turned out, plus harm on good masks and the net gain over
    all objects; `gaps` are large-minus-small / large-minus-medium differences; `strata` repeat the gain inside bins of
    step-0 IoU, because large objects start lower and so have more room.
    """
    if select is not None:
        df = df[select]
    t = trace_table(df, methods)
    rows, gaps, strata = [], [], []
    for src in sources or sorted(t.prompt_origin.unique()):
        if src == "sam3_text_mask":
            continue
        w = _wide(t, src, methods)
        b = Boot(w.image_id)
        fail = (w.iou0 < SPLIT).to_numpy(float)
        good = 1 - fail
        v, o = "corrector_v1", "oracle_clicks"
        keep: dict[str, dict] = {}
        for sz in [*SIZES, "all"]:
            sm = np.ones(len(w)) if sz == "all" else (w.size_bin == sz).to_numpy(float)
            fm, gm = fail * sm, good * sm
            row = {"set": label, "source": src, "size": sz, "n_fail": int(fm.sum()), "n_good": int(gm.sum())}
            bs: dict = {}
            for m in methods:
                if f"gain_{m}" in w:
                    _put(row, f"gain_fail_{m}", b.stat(w[f"gain_{m}"].to_numpy(float) * fm, fm), boots=bs)
            gv = w[f"gain_{v}"].to_numpy(float)
            av = w[f"acted_{v}"].to_numpy(float)
            _put(row, "v1_acted_fail", b.stat(av * fm, fm))
            fa = fm * av
            _put(row, "v1_gain_when_acted", b.stat(gv * fa, fa))
            _put(row, "v1_improved_when_acted", b.stat(w[f"improved_{v}"].to_numpy(float) * fa, fa))
            _put(row, "v1_harmed_when_acted", b.stat(w[f"harmed_{v}"].to_numpy(float) * fa, fa))
            _put(row, "v1_harm_fail", b.stat(w[f"harmed_{v}"].to_numpy(float) * fm, fm))
            if o in methods:
                _put(row, "recovery", (bs[f"gain_fail_{v}"][0] / bs[f"gain_fail_{o}"][0],
                                       bs[f"gain_fail_{v}"][1] / bs[f"gain_fail_{o}"][1]), boots=bs)
            _put(row, "v1_acted_good", b.stat(av * gm, gm))
            _put(row, "v1_harm_good", b.stat(w[f"harmed_{v}"].to_numpy(float) * gm, gm))
            _put(row, "v1_gain_good", b.stat(gv * gm, gm))
            _put(row, "v1_net_all", b.stat(gv * sm, sm), boots=bs)
            rows.append(row)
            keep[sz] = bs
        for other in ("small", "medium"):
            row = {"set": label, "source": src, "comparison": f"large - {other}"}
            for k in (f"gain_fail_{v}", "recovery", "v1_net_all"):
                if k in keep["large"]:
                    _diff(row, k, keep["large"][k], keep[other][k])
            gaps.append(row)
        for sz in SIZES:
            for lo, hi in START_BINS:
                m = ((w.size_bin == sz) & (w.iou0 >= lo) & (w.iou0 < hi)).to_numpy(float)
                row = {"set": label, "source": src, "size": sz, "start_iou": f"[{lo:g}, {hi:g})", "n": int(m.sum())}
                bs = {}
                _put(row, f"gain_{v}", b.stat(w[f"gain_{v}"].to_numpy(float) * m, m), boots=bs)
                if o in methods:
                    _put(row, f"gain_{o}", b.stat(w[f"gain_{o}"].to_numpy(float) * m, m), boots=bs)
                    _put(row, "recovery", (bs[f"gain_{v}"][0] / bs[f"gain_{o}"][0],
                                           bs[f"gain_{v}"][1] / bs[f"gain_{o}"][1]))
                strata.append(row)
    return pd.DataFrame(rows), pd.DataFrame(gaps), pd.DataFrame(strata)


def corrector_thinness_strata(df: pd.DataFrame, label: str, sources=None, select: pd.Series | None = None) -> pd.DataFrame:
    """v1's and the ideal click's gain on failing masks by size x shape (top third of thinness vs the rest)."""
    if select is not None:
        df = df[select]
    methods = ("corrector_v1", "oracle_clicks")
    t = trace_table(df, methods)
    rows = []
    for src in sources or sorted(t.prompt_origin.unique()):
        if src == "sam3_text_mask":
            continue
        w = _wide(t, src, methods)
        w["shape"] = np.where(w.thinness >= w.thinness.quantile(2 / 3), "thin", "compact/mid")
        b = Boot(w.image_id)
        for sz in SIZES:
            for shape in ("compact/mid", "thin"):
                m = ((w.size_bin == sz) & (w["shape"] == shape) & (w.iou0 < SPLIT)).to_numpy(float)
                row = {"set": label, "source": src, "size": sz, "shape": shape, "n_fail": int(m.sum())}
                bs: dict = {}
                for k in methods:
                    _put(row, f"gain_{k}", b.stat(w[f"gain_{k}"].to_numpy(float) * m, m), boots=bs)
                _put(row, "recovery", (bs["gain_corrector_v1"][0] / bs["gain_oracle_clicks"][0],
                                       bs["gain_corrector_v1"][1] / bs["gain_oracle_clicks"][1]))
                rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ run everything

RQ2_VARIANTS = ("real", "matched", "mixed")


def run_all(results: Path, out: Path) -> dict[str, pd.DataFrame]:
    """Reads the committed runs under `results/`, writes tables under `out/tables`."""
    coco = pd.read_parquet(results / "rq0_v1_fb_1" / "results.parquet")
    lvis = pd.read_parquet(results / "rq3_lvis_gt_0" / "results.parquet")
    tables: dict[str, pd.DataFrame] = {}

    diff_c, gap_c = difficulty(coco, "coco_val")
    diff_l, gap_l = difficulty(lvis, "lvis_val_5000")
    tables["difficulty"] = pd.concat([diff_c, diff_l], ignore_index=True)
    tables["difficulty_gaps"] = pd.concat([gap_c, gap_l], ignore_index=True)
    tables["difficulty_thinness"] = pd.concat([thinness_strata(coco, "coco_val"), thinness_strata(lvis, "lvis_val_5000")],
                                              ignore_index=True)

    by, gp, st = corrector_by_size(coco, "coco_val v1 (synthetic-only)")
    by_l, gp_l, st_l = [], [], []
    for nov in ("seen", "unseen"):
        b2, g2, s2 = corrector_by_size(lvis, f"lvis_val_5000 {nov}", select=(lvis.novelty == nov))
        by_l.append(b2), gp_l.append(g2), st_l.append(s2)
    parts = [(by, gp, st), *zip(by_l, gp_l, st_l)]
    for v in RQ2_VARIANTS:
        d = pd.read_parquet(results / f"rq2{v}_rq0_0" / "results.parquet")
        parts.append(corrector_by_size(d, f"coco_val v1 trained on {v}", methods=("corrector_v1", "oracle_clicks"),
                                       sources=["gt", "grounding_dino", "sam3_text"]))
    tables["corrector_by_size"] = pd.concat([p[0] for p in parts], ignore_index=True)
    tables["corrector_size_gaps"] = pd.concat([p[1] for p in parts], ignore_index=True)
    tables["corrector_start_iou_strata"] = pd.concat([p[2] for p in parts], ignore_index=True)

    tables["corrector_thinness_strata"] = pd.concat(
        [corrector_thinness_strata(coco, "coco_val"), corrector_thinness_strata(lvis, "lvis_val_5000")], ignore_index=True)

    # five-click headroom by size, from P3's committed demo run (this run's per-object file is not committed)
    t = results / "demo_rq0_1" / "tables"
    tables["ideal_click_noc_by_size"] = pd.read_csv(t / "noc_by_size.csv")

    (out / "tables").mkdir(parents=True, exist_ok=True)
    for k, v in tables.items():
        v.round(4).to_csv(out / "tables" / f"{k}.csv", index=False)
    return tables
