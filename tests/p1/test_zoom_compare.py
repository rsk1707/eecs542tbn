"""Plain-vs-zoom comparison (CPU): recovers a known paired difference; identical runs give zero."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from promptcorrect.viz.zoom_compare import paired_final_iou, run_compare

RESULTS = Path(__file__).resolve().parents[2] / "results"


def _runs(n=240, seed=0):
    rng = np.random.default_rng(seed)
    plain, zoom = [], []
    for i in range(n):
        s0 = float(rng.uniform(0.2, 0.95))
        size = ["small", "medium", "large"][i % 3]
        bump = 0.10 if size == "small" else 0.0  # zoom helps small objects by 0.10 at every step
        common = dict(obj_id=f"coco:{i}", image_id=i // 3, prompt_origin="gt", pert_type=None, pert_level=np.nan,
                      novelty="seen", size_bin=size, thinness=float(rng.uniform(16, 80)), detected=True, pred_iou=0.8)
        for method, step in (("b0_none", 0), ("oracle_clicks", 0), ("oracle_clicks", 1), ("b3_unc_click", 0),
                             ("b3_unc_click", 1), ("corrector_v1", 0)):
            v = s0 + (0.1 if step else 0.0)
            plain.append({**common, "method": method, "step": step, "iou": min(v, 1.0), "boundary_iou": v})
            zoom.append({**common, "method": method, "step": step, "iou": min(v + bump, 1.0), "boundary_iou": v})
    return pd.DataFrame(plain), pd.DataFrame(zoom)


def test_paired_difference_is_recovered_by_size_and_shape():
    plain, zoom = _runs()
    p = paired_final_iou(plain, zoom)
    sel = p[(p.method == "oracle_clicks") & (p["shape"] == "all")].set_index("size")
    assert sel.loc["large", "iou_diff"] == pytest.approx(0.0, abs=1e-9)
    assert sel.loc["small", "iou_diff"] > 0.07  # 0.10 minus the clip at 1.0
    assert sel.loc["small", "iou_diff_lo"] > 0 > sel.loc["large", "iou_diff_lo"] - 1e-9
    assert set(p["shape"]) == {"all", "compact/mid", "thin"}


def test_identical_runs_give_zero_everywhere(tmp_path):
    plain, _ = _runs()
    t = run_compare(plain, plain.copy(), tmp_path)
    assert (t["paired_final_iou"].iou_diff.abs() < 1e-12).all()
    assert (tmp_path / "tables" / "paired_final_iou.csv").exists()


@pytest.mark.skipif(not (RESULTS / "rq0_v1_fb_1" / "results.parquet").exists(), reason="results not in the checkout")
def test_runs_on_a_committed_results_file(tmp_path):
    df = pd.read_parquet(RESULTS / "rq0_v1_fb_1" / "results.parquet")
    p = paired_final_iou(df, df)
    assert {"gt", "grounding_dino", "sam3_text"} <= set(p.source) and (p.iou_diff.abs() < 1e-12).all()
