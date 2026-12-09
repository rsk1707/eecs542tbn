"""Plain vs zoom-in re-prompting on the same objects (CPU). Owner: P1. Poster follow-up 2.

Input: the two `results.parquet` files of `scripts/p1_run_zoom.py` (same objects, prompts, methods, thresholds; only the
segmenter differs). Output: paired differences (zoom minus plain) of the final IoU after each method, by object size and
shape, with image-clustered bootstrap CIs, plus the usual per-mode corrector tables.

Questions it answers, per prompt source:
  * does zooming improve the uncorrected mask (`b0_none`, step 0), above all for small and thin objects?
  * does the *corrected* mask improve (ideal click, uncertainty click, corrector v1)? Plain v1 is trained on unzoomed
    states, so a zoom gain here means "zoom without retraining";
  * does v1's own gain over its step 0 change (that is `corrector_by_size` per mode).
Objects a source never detected are left out (their rows exist only for `b0_none` and are identical in both modes).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from promptcorrect.eval.aggregate import ATTRS, TRACE
from promptcorrect.viz.size_analysis import SIZES, SPLIT, Boot, _diff, _put, corrector_by_size, difficulty, trace_table

METHODS = ("b0_none", "oracle_clicks", "b3_unc_click", "corrector_v1", "corrector_v2")


def _final(df: pd.DataFrame, methods) -> pd.DataFrame:
    t = trace_table(df, methods)
    return t[TRACE + ATTRS + ["image_id", "thinness", "iou0", "iou_final", "acted"]]


def paired_final_iou(plain: pd.DataFrame, zoom: pd.DataFrame, methods=METHODS, sources=None) -> pd.DataFrame:
    """Rows: source x size x shape x method; mean final IoU in each mode, difference (zoom - plain) with CI, and the
    same for the share of objects below IoU 0.75."""
    methods = [m for m in methods if (plain.method == m).any() and (zoom.method == m).any()]
    a, b = _final(plain, methods), _final(zoom, methods)
    key = ["obj_id", "prompt_origin", "method"]
    m = a.merge(b[key + ["iou0", "iou_final", "acted", "image_id"]], on=key, suffixes=("_plain", "_zoom"))
    rows = []
    for src in sources or sorted(m.prompt_origin.unique()):
        if src == "sam3_text_mask":
            continue
        s = m[m.prompt_origin == src]
        # keep objects that every method has a trace for (= detected objects)
        n_methods = s.groupby("obj_id").method.nunique()
        s = s[s.obj_id.isin(n_methods[n_methods == len(methods)].index)]
        thin_cut = s[s.method == methods[0]].thinness.quantile(2 / 3)
        s = s.assign(shape=np.where(s.thinness >= thin_cut, "thin", "compact/mid"))
        for meth in methods:
            w = s[s.method == meth].reset_index(drop=True)
            if w.empty:
                continue
            boot = Boot(w.image_id_plain)
            d = (w.iou_final_zoom - w.iou_final_plain).to_numpy(float)
            fp, fz = (w.iou_final_plain < SPLIT).to_numpy(float), (w.iou_final_zoom < SPLIT).to_numpy(float)
            for shape in ("all", "compact/mid", "thin"):
                for sz in [*SIZES, "all"]:
                    mask = np.ones(len(w)) if sz == "all" else (w.size_bin == sz).to_numpy(float)
                    if shape != "all":
                        mask = mask * (w["shape"] == shape).to_numpy(float)
                    if mask.sum() == 0:
                        continue
                    row = {"source": src, "method": meth, "size": sz, "shape": shape, "n": int(mask.sum())}
                    bs: dict = {}
                    _put(row, "iou_plain", boot.stat(w.iou_final_plain.to_numpy(float) * mask, mask), boots=bs)
                    _put(row, "iou_zoom", boot.stat(w.iou_final_zoom.to_numpy(float) * mask, mask), boots=bs)
                    _put(row, "iou_diff", boot.stat(d * mask, mask))
                    _put(row, "fail75_plain", boot.stat(fp * mask, mask), boots=bs)
                    _put(row, "fail75_zoom", boot.stat(fz * mask, mask), boots=bs)
                    _diff(row, "fail75_diff", bs["fail75_zoom"], bs["fail75_plain"])
                    rows.append(row)
    return pd.DataFrame(rows)


def run_compare(plain: pd.DataFrame, zoom: pd.DataFrame, out: Path, label: str = "coco_val") -> dict[str, pd.DataFrame]:
    tables = {"paired_final_iou": paired_final_iou(plain, zoom)}
    for name, df in (("plain", plain), ("zoom", zoom)):
        tables[f"difficulty_{name}"] = difficulty(df, f"{label} {name}")[0]
        tables[f"corrector_by_size_{name}"] = corrector_by_size(df, f"{label} {name}")[0]
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for k, v in tables.items():
        v.round(4).to_csv(out / "tables" / f"{k}.csv", index=False)
    return tables
