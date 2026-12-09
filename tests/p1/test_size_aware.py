import json

import numpy as np
import pandas as pd

from promptcorrect.corrector import size_aware as sa
from promptcorrect.corrector.policy import View


def _calib(n_per_bin=400, seed=0):
    """Small objects: clicks always hurt. Large objects: clicks always help. Same q everywhere."""
    rng = np.random.default_rng(seed)
    rows, metas = [], []
    k = 0
    for side in (20.0, 60.0, 200.0):
        for _ in range(n_per_bin):
            iou0 = float(rng.uniform(0.3, 0.95))
            q = float(np.clip(iou0 + rng.normal(0, 0.05), 0, 1))
            iou1 = iou0 - 0.05 if side < 32 else iou0 + 0.05
            metas.append({"sample": k, "box": [0.0, 0.0, side, side]})
            for fb in (True, False):
                for thr in (0.3, 0.5, 0.7):
                    rows.append(dict(sample=k, obj_id=f"o{k}", image_id=k, origin="gt", pert_type=None,
                                     size_bin="x", iou0=iou0, q=q, err_threshold=thr, feedback=fb, has_click=True,
                                     click_label=1, iou1=iou1))
            k += 1
    return pd.DataFrame(rows), metas


def test_scale_bins_and_window_roundtrip():
    assert sa.scale_bin(sa.box_scale([0, 0, 20, 20])) == "small"
    assert sa.scale_bin(sa.box_scale([0, 0, 60, 60])) == "medium"
    assert sa.scale_bin(sa.box_scale([0, 0, 100, 100])) == "large"
    from promptcorrect.corrector.crops import crop_window

    for side in (20.0, 60.0, 200.0):
        w = crop_window([10, 10, 10 + side, 10 + side], 0.5)
        assert abs(sa.view_scale(w, 0.5) - side) < 1e-6


def test_choose_by_size_separates_bins():
    calib, metas = _calib()
    fallback = {"feedback": {"err_threshold": 0.7, "tau": 0.5}, "nofeedback": {"err_threshold": 0.7, "tau": 0.5}}
    t = sa.choose_by_size(calib, metas, min_good=50, fallback=fallback)
    # clicks only hurt small objects, so the small bin must abstain (tau 0); clicks help large ones, so they click
    assert t["feedback"]["small"]["tau"] == 0.0
    assert (t["feedback"]["large"]["tau"] is None) or t["feedback"]["large"]["tau"] > 0.5
    assert not any(t["feedback"][b]["fallback"] for b in sa.BINS)
    # a bin with too few good masks falls back to the global thresholds
    t2 = sa.choose_by_size(calib, metas, min_good=10_000, fallback=fallback)
    assert all(t2["feedback"][b]["fallback"] and t2["feedback"][b]["tau"] == 0.5 for b in sa.BINS)


class _Stub:
    def eval(self):
        return self


def test_policy_gates_per_size(monkeypatch, tmp_path):
    from promptcorrect.corrector.crops import crop_window
    from promptcorrect.corrector.policy import CorrectorPolicy

    base = CorrectorPolicy(_Stub(), "cpu", 128, 0.5, 0.7, 0.5, True)
    table = {"small": {"err_threshold": 0.3, "tau": 0.0, "fallback": False},
             "medium": {"err_threshold": 0.5, "tau": 0.6, "fallback": False},
             "large": {"err_threshold": 0.7, "tau": None, "fallback": False}}
    f = tmp_path / "calibration_by_size.json"
    f.write_text(json.dumps({"feedback": table, "nofeedback": table}))
    policies = {"corrector_v1": base}
    info = sa.add_size_policy(policies, "corrector_v1", f, True)
    pol = policies[sa.METHOD]
    assert info["thresholds"]["small"]["tau"] == 0.0
    seen = []
    monkeypatch.setattr(sa.SizeAwarePolicy, "candidate", lambda self, v, thr=None: seen.append(thr) or (1.0, 2.0, 1))

    def view(side, q):
        return View(np.zeros((2, 4, 4)), q, crop_window([0, 0, side, side], 0.5), (500, 500))

    assert pol.decide(view(20.0, 0.1)) is None            # small: tau 0 -> never click
    assert pol.decide(view(60.0, 0.7)) is None            # medium: q above tau
    assert pol.decide(view(60.0, 0.5)) is not None and seen[-1] == 0.5
    assert pol.decide(view(200.0, 0.99)) is not None and seen[-1] == 0.7   # large: no gate
    assert pol.decide(view(200.0, float("nan"))) is not None
