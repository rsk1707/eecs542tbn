"""Size-aware click decision for corrector v1 (poster follow-up 3). Owner: P1; builds on P5's `CorrectorPolicy`.

Same weights and the same click proposal as v1. The only change is that the quality gate (click only if predicted IoU
< tau) and the error threshold are chosen *per object-size bin*, each under the same harm limit on good masks, on the
same held-out training images of the calibration run. Experiment 1 showed v1 helps large objects and hurts small
ones; a single global tau cannot express that. Expect less harm on small objects rather than more gain.

Size at deployment is what the policy can see: sqrt(box area) of the prompt box (recovered from the crop window), not
the GT mask area used for `ObjectRecord.size_bin`. Bins: < 32 px small, < 96 px medium, else large (the COCO area
limits, applied to the box). The same function bins the calibration samples, so calibration and use agree.

Method name in result tables: `corrector_v2` (= v1 weights + size-aware thresholds; matches the `corrector_v<N>`
pattern that `eval/methods.py` already accepts).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from promptcorrect.corrector.calibrate import choose_thresholds, threshold_curve
from promptcorrect.corrector.policy import CorrectorPolicy, View

EDGES = (32.0, 96.0)
BINS = ("small", "medium", "large")
METHOD = "corrector_v2"


def box_scale(box) -> float:
    x0, y0, x1, y1 = box
    return math.sqrt(max(x1 - x0, 0.0) * max(y1 - y0, 0.0))


def scale_bin(scale: float) -> str:
    return BINS[0] if scale < EDGES[0] else BINS[1] if scale < EDGES[1] else BINS[2]


def view_scale(window, context: float) -> float:
    """sqrt(box area) from a crop window (`crops.crop_window` pads each side by `context` of the box side)."""
    x0, y0, x1, y1 = window
    k = 1.0 + 2.0 * context
    return math.sqrt(max(x1 - x0, 0.0) / k * max(y1 - y0, 0.0) / k)


def choose_by_size(calib: pd.DataFrame, metas: list[dict], *, max_harm: float = 0.05, good_iou: float = 0.75,
                   min_good: int = 150, fallback: dict | None = None) -> dict:
    """Per-bin (err_threshold, tau) for both feedback settings from the calibration rows.

    `metas`: the samples run's meta.jsonl rows (they carry `sample` and `box`); `fallback`: the global
    calibration.json, used for a bin with fewer than `min_good` good masks (too few to bound harm).
    """
    scale = {m["sample"]: box_scale(m["box"]) for m in metas}
    df = calib.assign(bin=[scale_bin(scale[s]) for s in calib["sample"]])
    out: dict = {"edges": list(EDGES), "scale": "sqrt(prompt box area), px", "max_harm": max_harm, "min_good": min_good}
    for fb, name in ((True, "feedback"), (False, "nofeedback")):
        res: dict = {}
        for b in BINS:
            sub = df[df.bin == b]
            curve = threshold_curve(sub, fb, good_iou=good_iou) if len(sub) else pd.DataFrame()
            n_good = int(curve.n_good.max()) if len(curve) else 0
            if n_good < min_good and fallback is not None:
                chosen = {**{k: fallback[name][k] for k in ("err_threshold", "tau")}, "fallback": True}
            else:
                chosen = {**choose_thresholds(curve, max_harm), "fallback": False}
            chosen["n_good"], chosen["n_fail"] = n_good, int(curve.n_fail.max()) if len(curve) else 0
            res[b] = chosen
        out[name] = res
    return out


class SizeAwarePolicy(CorrectorPolicy):
    """v1 with a per-size-bin error threshold and quality gate. `table`: one feedback setting of `choose_by_size`."""

    def __init__(self, base: CorrectorPolicy, table: dict):
        super().__init__(base.model, base.device, base.crop_size, base.context, base.err_threshold,
                         base.quality_threshold, base.feedback)
        self.table = table

    def bin_of(self, v: View) -> str:
        return scale_bin(view_scale(v.window, self.context))

    def decide(self, v: View):
        t = self.table[self.bin_of(v)]
        tau = t["tau"]
        if tau is not None and not np.isnan(v.q) and not v.q < tau:
            return None
        return self.candidate(v, t["err_threshold"])


def add_size_policy(policies: dict, base_name: str, table_file: Path, feedback: bool) -> dict:
    """Add `corrector_v2` (size-aware copy of policies[base_name]) and return its description for the manifest."""
    full = json.loads(Path(table_file).read_text())
    table = full["feedback" if feedback else "nofeedback"]
    policies[METHOD] = SizeAwarePolicy(policies[base_name], table)
    return {"table_file": str(table_file), "base": base_name, "feedback": feedback,
            "thresholds": {b: {k: table[b][k] for k in ("err_threshold", "tau", "fallback")} for b in BINS}}
