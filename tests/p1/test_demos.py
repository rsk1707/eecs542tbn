"""Poster demo cases (CPU, dummy segmenter): selection from a results table, replay, rendering, RQ3 figure."""

import json

import numpy as np
import pandas as pd

from promptcorrect.data.records import decode_rle
from promptcorrect.segmenters.dummy import DummySegmenter
from promptcorrect.testing import make_synthetic_objects
from promptcorrect.viz.demos import CASES, per_object, render_cases, replay_image, select_cases, write_manifest
from promptcorrect.viz.rq3_figure import rq3_figure


def _results(n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        s0 = float(rng.uniform(0.3, 0.95))
        v1 = None if rng.random() < 0.4 else float(np.clip(s0 + rng.normal(0, 0.15), 0, 1))
        orc = float(np.clip(s0 + rng.uniform(0, 0.3), 0, 1))
        common = dict(obj_id=f"coco:{i}", image_id=i // 2 + 1, prompt_origin="gt", size_bin=["small", "medium", "large"][i % 3])
        rows.append({**common, "method": "b0_none", "step": 0, "iou": s0})
        rows.append({**common, "method": "oracle_clicks", "step": 1, "iou": orc})
        if v1 is not None:
            rows.append({**common, "method": "corrector_v1", "step": 1, "iou": v1})
    return pd.DataFrame(rows)


def test_per_object_marks_abstentions_as_nan():
    t = per_object(_results())
    assert t.v1.isna().any() and t.v1.notna().any()
    assert t.index.is_unique and (t.s0 > 0).all()


def test_select_cases_is_deterministic_and_respects_filters():
    df = _results()
    a, b = select_cases(df, n_per_case=2, seed=1), select_cases(df, n_per_case=2, seed=1)
    assert [c.obj_id for c in a] == [c.obj_id for c in b]
    assert len({c.obj_id for c in a}) == len(a)  # no object is shown twice
    t = per_object(df)
    for c in a:
        r = t.loc[c.obj_id]
        if c.key == "v1_helps":
            assert r.s0 < 0.75 and r.v1 - r.s0 > 0.03
        if c.key == "v1_abstains":
            assert np.isnan(r.v1) and r.orc - r.s0 > 0.10
        if c.key == "v1_hurts_good":
            assert r.s0 >= 0.75 and r.s0 - r.v1 > 0.05
    assert {c.key for c in a} <= set(CASES)


class _FakePolicy:
    """Clicks at the middle of the box for every second object, abstains otherwise."""
    def __init__(self):
        self.n = 0

    def view(self, image_t, logits, box, points):
        assert image_t.shape[0] == 3
        return box

    def decide(self, box):
        self.n += 1
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 1) if self.n % 2 else None

    def next_prompt(self, prompt, points, prev):
        from promptcorrect.types import Prompt
        return Prompt(box=list(prompt.box), points=list(points), origin="corrector", mask_logits=prev.mask_logits)


def test_replay_render_and_manifest(tmp_path):
    objs = make_synthetic_objects(n_images=2, objects_per_image=2, seed=0)
    seg = DummySegmenter(objs)
    image_id = objs[0].image_id
    recs = [o for o in objs if o.image_id == image_id]
    h, w = decode_rle(recs[0].gt_mask).shape
    image = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    res = replay_image(seg, _FakePolicy(), image, recs, {r.obj_id for r in recs})
    assert set(res) == {r.obj_id for r in recs}
    clicked = [r for r in res.values() if r["v1_click"] is not None]
    abstained = [r for r in res.values() if r["v1_click"] is None]
    assert clicked and abstained and all(r["v1_mask"] is not None for r in clicked)
    assert all(r["orc_iou"] is not None for r in res.values())  # the dummy's masks are never exact

    from promptcorrect.viz.demos import Case
    cases = [Case("v1_helps", CASES["v1_helps"][0], o, image_id, "medium", {"s0": 0.5, "v1": 0.6, "orc": 0.7},
                  replay=res[o]) for o in res]
    paths = render_cases(cases, tmp_path)
    assert (tmp_path / "demo_cases.png").exists() and len(paths) == 1 + len(cases)
    write_manifest(cases, tmp_path / "cases.json", "unit-test")
    meta = json.loads((tmp_path / "cases.json").read_text())
    assert len(meta["cases"]) == len(cases) and meta["cases"][0]["replayed"]["s0"] is not None


def test_rq3_figure_from_table(tmp_path):
    rows = []
    for nov in ("seen", "unseen"):
        for start in ("<0.75", ">=0.75"):
            for m in ("b3_unc_click", "corrector_v1", "oracle_clicks"):
                rows.append(dict(prompt_origin="gt", novelty=nov, start=start, method=m, n=100, mean_gain=0.01,
                                 harm_rate=0.05))
    rq3_figure(pd.DataFrame(rows), tmp_path / "rq3.png")
    assert (tmp_path / "rq3.png").stat().st_size > 10_000


def test_rq0_poster_figures_from_committed_tables(tmp_path):
    from pathlib import Path

    from promptcorrect.viz.rq0_poster import make_all
    tables = Path(__file__).resolve().parents[2] / "results" / "demo_rq0_1" / "tables"
    paths = make_all(tables, tmp_path)
    assert len(paths) == 4 and all(p.stat().st_size > 10_000 for p in paths)


def test_poster_column_figures(tmp_path):
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    import make_final_results as mfr

    from promptcorrect.viz import poster_column as pc
    from promptcorrect.viz.rq0_poster import LABEL
    h = mfr.load(root / "results", "harm_by_start")
    pc.gain_vs_harm(h, mfr.ROWS, list(mfr.RUNS), tmp_path / "a.png")
    pc.transfer(h, mfr.RULES, mfr.SOURCE, tmp_path / "b.png")
    pc.failure_bars(root / "results" / "demo_rq0_1" / "tables", tmp_path / "c.png", LABEL)
    assert all((tmp_path / n).stat().st_size > 10_000 for n in ("a.png", "b.png", "c.png"))


def test_poster_demo_strip_and_column_charts(tmp_path):
    from pathlib import Path

    import pandas as pd

    from promptcorrect.viz import poster_column as pc
    from promptcorrect.viz.poster_demo import compose
    root = Path(__file__).resolve().parents[2]
    compose(root / "results" / "demos", [("v1_helps", 1), ("v1_abstains", 1)], tmp_path / "strip.png")
    pc.rq3(pd.read_csv(root / "results" / "rq3_lvis_gt_0" / "tables" / "harm_by_start_novelty.csv"), tmp_path / "rq3.png")
    assert (tmp_path / "strip.png").stat().st_size > 50_000 and (tmp_path / "rq3.png").stat().st_size > 10_000
