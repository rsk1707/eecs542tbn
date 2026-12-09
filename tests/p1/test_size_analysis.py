"""Size analysis (CPU): the bootstrap, agreement with the shared eval tables, and an end-to-end run on committed results."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from promptcorrect.eval.aggregate import harm_table
from promptcorrect.viz.size_analysis import Boot, corrector_by_size, difficulty, run_all
from promptcorrect.viz.size_figures import make_figures

RESULTS = Path(__file__).resolve().parents[2] / "results"


def _df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        s0 = float(rng.uniform(0.2, 0.98))
        common = dict(obj_id=f"coco:{i}", image_id=i // 3, prompt_origin="gt", pert_type=None, pert_level=np.nan,
                      novelty="seen", size_bin=["small", "medium", "large"][i % 3], thinness=float(rng.uniform(16, 80)),
                      detected=True, pred_iou=0.8, boundary_iou=s0)
        # as in real runs: every method has a step-0 row; a method that clicks adds a step-1 row
        rows.append({**common, "method": "b0_none", "step": 0, "iou": s0})
        rows.append({**common, "method": "oracle_clicks", "step": 0, "iou": s0})
        rows.append({**common, "method": "oracle_clicks", "step": 1, "iou": min(s0 + rng.uniform(0, 0.3), 1.0)})
        rows.append({**common, "method": "corrector_v1", "step": 0, "iou": s0})
        if rng.random() < 0.5:  # a gated corrector abstains (no step-1 row) half the time
            rows.append({**common, "method": "corrector_v1", "step": 1, "iou": float(np.clip(s0 + rng.normal(0, 0.1), 0, 1))})
    return pd.DataFrame(rows)


def test_bootstrap_interval_covers_the_mean_and_shrinks_with_data():
    rng = np.random.default_rng(1)
    for n in (200, 2000):
        x = rng.normal(0.3, 0.2, n)
        b = Boot(np.arange(n) // 4)
        pt, draws = b.stat(x, np.ones(n))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        assert lo < pt < hi and pt == pytest.approx(x.mean())
        assert hi - lo < 4 * 0.2 / np.sqrt(n / 4) * 2
    assert Boot(np.arange(10)).stat(np.zeros(10), np.zeros(10))[0] != Boot(np.arange(10)).stat(np.zeros(10), np.zeros(10))[0]  # nan


def test_corrector_by_size_matches_harm_table():
    df = _df()
    by, gaps, strata = corrector_by_size(df, "t", methods=("corrector_v1", "oracle_clicks"))
    ht = harm_table(df, by=("prompt_origin", "start", "size_bin", "method")).reset_index()
    for sz in ("small", "medium", "large"):
        mine = by[(by["size"] == sz)].iloc[0]
        for m, col in (("corrector_v1", "gain_fail_corrector_v1"), ("oracle_clicks", "gain_fail_oracle_clicks")):
            ref = ht[(ht.start == "<0.75") & (ht.size_bin == sz) & (ht.method == m)].iloc[0]
            assert mine[col] == pytest.approx(ref.mean_gain) and mine.n_fail == ref.n
        ref = ht[(ht.start == "<0.75") & (ht.size_bin == sz) & (ht.method == "corrector_v1")].iloc[0]
        assert mine.v1_acted_fail == pytest.approx(ref.acted)
        good = ht[(ht.start == ">=0.75") & (ht.size_bin == sz) & (ht.method == "corrector_v1")].iloc[0]
        assert mine.v1_harm_good == pytest.approx(good.harm_rate)
    assert set(gaps.comparison) == {"large - small", "large - medium"}
    assert len(strata) == 3 * 3


def test_difficulty_counts_missed_objects_as_failures():
    df = _df()
    df.loc[(df.method == "b0_none") & (df.obj_id.isin([f"coco:{i}" for i in range(0, 30, 3)])), ["iou", "detected"]] = [0.0, False]
    d, gaps = difficulty(df, "t")
    small = d[(d["size"] == "small")].iloc[0]
    assert small.detected < 1 and small.fail75 >= (1 - small.detected) - 1e-9


@pytest.mark.skipif(not (RESULTS / "rq0_v1_fb_1" / "results.parquet").exists(), reason="results not in the checkout")
def test_committed_run_reproduces_p3_size_table_and_writes_everything(tmp_path):
    tables = run_all(RESULTS, tmp_path)
    ref = pd.read_csv(RESULTS / "rq0_v1_fb_1" / "tables" / "harm_by_start_size.csv")
    c = tables["corrector_by_size"]
    mine = c[(c.set == "coco_val v1 (synthetic-only)") & (c.source == "gt") & (c["size"] == "large")].iloc[0]
    r = ref[(ref.prompt_origin == "gt") & (ref.start == "<0.75") & (ref.size_bin == "large") & (ref.method == "corrector_v1")].iloc[0]
    assert mine.gain_fail_corrector_v1 == pytest.approx(r.mean_gain, abs=1e-4) and mine.n_fail == r.n
    assert mine.gain_fail_corrector_v1_lo < mine.gain_fail_corrector_v1 < mine.gain_fail_corrector_v1_hi
    paths = make_figures(tables, tmp_path / "figures")
    assert all(p.exists() and p.stat().st_size > 10_000 for p in paths)
