"""P4 training-data variants through P5's sample generator, on the dummy segmenter (wiring, not results)."""

import json

import numpy as np
import pytest

from promptcorrect.corrector.crops import box_mask, crop_window
from promptcorrect.corrector.dataset import load_samples, split_by_image
from promptcorrect.corrector.samples import generate_samples
from promptcorrect.perturb.training import SeverityMeta, make_prompt_fn, synthetic_prompts
from promptcorrect.segmenters.dummy import DummySegmenter
from promptcorrect.testing import make_synthetic_objects


def _loader(objects):
    hw = {o.image_id: tuple(o.gt_mask["size"]) for o in objects}
    return lambda image_id: np.random.default_rng(image_id).integers(0, 255, size=(*hw[image_id], 3), dtype=np.uint8)


@pytest.fixture
def small():
    return make_synthetic_objects(n_images=3, objects_per_image=2, size=(120, 160), seed=0)


def test_synthetic_prompts_are_per_object_deterministic(small):
    rec = small[0]
    a, b = synthetic_prompts(rec, seed=0, n_perturbed=3), synthetic_prompts(rec, seed=0, n_perturbed=3)
    assert [p.box for p in a] == [p.box for p in b] and len(a) == 4
    assert a[0].origin == "gt" and a[0].perturbation is None and a[0].box == list(rec.gt_box)
    assert all(p.origin == "perturbed" and p.perturbation["type"] in ("shift", "scale", "truncate") for p in a[1:])
    assert [p.box for p in synthetic_prompts(rec, seed=1, n_perturbed=3)] != [p.box for p in a]
    assert len(synthetic_prompts(rec, n_perturbed=2, include_clean=False)) == 2
    only_shift = synthetic_prompts(rec, n_perturbed=5, types=("shift",))
    assert {p.perturbation["type"] for p in only_shift[1:]} == {"shift"}


def test_real_variants_need_the_mined_failures():
    for variant in ("real", "matched", "mixed"):
        with pytest.raises(ValueError, match="RealFailurePrompts"):
            make_prompt_fn(variant)
    with pytest.raises(ValueError):
        make_prompt_fn("nonsense")


def test_samples_follow_the_prompt_box(tmp_path, small):
    fn = make_prompt_fn("synthetic", seed=0, n_perturbed=2)
    stats = generate_samples(DummySegmenter(small), small, _loader(small), tmp_path / "s", crop_size=32,
                             shard_size=4, log_every=0, prompt_fn=fn, extra_meta=SeverityMeta())
    assert stats["n_samples"] == 3 * len(small)
    ds = load_samples(tmp_path / "s")
    assert len(ds) == 3 * len(small)

    by_obj = {}
    for i, m in enumerate(ds.meta):
        by_obj.setdefault(m["obj_id"], []).append((i, m))
    for obj_id, rows in by_obj.items():
        assert [m["prompt_id"] for _, m in rows] == [0, 1, 2]
        clean = rows[0][1]
        assert clean["origin"] == "gt" and clean["pert_type"] is None and clean["box_iou_in"] == 1.0
        for i, m in rows[1:]:
            assert m["origin"] == "perturbed" and m["pert_type"] in ("shift", "scale", "truncate")
            assert 0 <= m["coverage"] <= 1 and m["box_iou_in"] < 1 and "delta_cx" in m
            # the crop is built around the PROMPT box, never the GT box
            assert m["window"] == pytest.approx(crop_window(m["box"], 0.5))
            assert (ds.box[i].numpy() == box_mask(m["box"], m["window"], 32)).all()
    # meta.jsonl is strict JSON (no NaN) for box prompts
    for line in (tmp_path / "s" / "meta.jsonl").read_text().splitlines():
        json.loads(line, parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))
    # all prompts of an image stay on the same side of P5's holdout split
    tr, va = split_by_image(ds, val_frac=0.5)
    assert not ({ds.meta[i]["obj_id"] for i in tr} & {ds.meta[i]["obj_id"] for i in va})


def test_default_is_still_v0(tmp_path, small):
    stats = generate_samples(DummySegmenter(small), small, _loader(small), tmp_path / "v0", crop_size=32,
                             log_every=0)
    ds = load_samples(tmp_path / "v0")
    assert stats["n_samples"] == len(small) and stats["prompts"] == "clean GT box only"
    assert all(m["origin"] == "gt" and m["prompt_id"] == 0 and m["box"] == list(o.gt_box)
               for m, o in zip(ds.meta, small))


class _FakeReal:
    """Stands in for P2's RealFailurePrompts: the same interface without the mining run on disk."""

    def __init__(self, records, ids):
        from promptcorrect.perturb.severity import describe, severity_columns
        from promptcorrect.types import Prompt

        self.failures = {r.obj_id: {"iou": 0.6} for r in records if r.obj_id in ids}
        self._records = {r.obj_id: r for r in records}
        self._Prompt, self._describe, self._cols = Prompt, describe, severity_columns

    def __call__(self, record, neighbors):
        x0, y0, x1, y1 = record.gt_box  # a detector box a little to the right of the object
        w = x1 - x0
        return [self._Prompt(box=[x0 + 0.2 * w, y0, x1 + 0.2 * w, y1], origin="grounding_dino")]

    def extra_meta(self, prompt, record, neighbors):
        return {"mining_iou": 0.6, "mining_run": "fake", **self._cols(self._describe(prompt, record, neighbors))}


def test_real_matched_mixed_share_clean_boxes_and_mined_objects(small):
    ids = {small[1].obj_id, small[4].obj_id}
    real = _FakeReal(small, ids)
    fns = {v: make_prompt_fn(v, real=real, seed=0) for v in ("real", "matched", "mixed")}
    for rec in small:
        out = {v: fn(rec, small) for v, fn in fns.items()}
        for v, prompts in out.items():
            assert prompts[0].origin == "gt" and prompts[0].box == list(rec.gt_box)  # every object keeps its clean box
        if rec.obj_id not in ids:
            assert all(len(p) == 1 for p in out.values())
            continue
        assert [p.origin for p in out["real"]] == ["gt", "grounding_dino"]
        assert [p.origin for p in out["matched"]] == ["gt", "perturbed"]  # same count as real
        assert [p.origin for p in out["mixed"]] == ["gt", "grounding_dino", "perturbed"]
        assert out["mixed"][1].box == out["real"][1].box and out["mixed"][2].box == out["matched"][1].box
    # matched draws are exactly the first synthetic draw of the plain synthetic variant
    rec = small[1]
    assert fns["matched"](rec, small)[1].box == make_prompt_fn("synthetic", seed=0, n_perturbed=2)(rec, small)[1].box
    assert [len(make_prompt_fn("matched", real=real, n_perturbed=3)(rec, small))] == [4]
    assert len(make_prompt_fn("real", real=real, include_clean=False)(rec, small)) == 1


def test_variant_samples_carry_their_source(tmp_path, small):
    from promptcorrect.perturb.training import VariantMeta

    real = _FakeReal(small, {small[0].obj_id})
    fn = make_prompt_fn("mixed", real=real, seed=0)
    stats = generate_samples(DummySegmenter(small), small, _loader(small), tmp_path / "s", crop_size=32, shard_size=4,
                             log_every=0, prompt_fn=fn, max_objects_per_image=None, extra_meta=VariantMeta(real))
    assert stats["n_samples"] == len(small) + 2  # clean for all, real + synthetic for the one mined object
    ds = load_samples(tmp_path / "s")
    sources = [(m["obj_id"], m["prompt_source"]) for m in ds.meta]
    assert sources.count((small[0].obj_id, "real")) == 1 and sources.count((small[0].obj_id, "synthetic")) == 1
    assert sum(src == "gt" for _, src in sources) == len(small)
    assert all({"pert_type", "box_iou_in"} <= set(m) for m in ds.meta)  # same severity columns on every row
    real_row = next(m for m in ds.meta if m["prompt_source"] == "real")
    assert real_row["origin"] == "grounding_dino" and real_row["mining_iou"] == 0.6 and real_row["pert_type"] is None


def test_variants_with_p2s_real_failure_hook(tmp_path, small):
    """The same variants through P2's actual RealFailurePrompts and a hand-built mining run on disk."""
    from promptcorrect.data.prepare import file_sha256
    from promptcorrect.data.real_prompts import RealFailurePrompts
    from promptcorrect.data.records import write_records
    from promptcorrect.perturb.severity import describe, severity_columns
    from promptcorrect.perturb.training import VariantMeta
    from promptcorrect.types import Prompt

    records_file, run = tmp_path / "records.jsonl", tmp_path / "mining"
    run.mkdir()
    write_records(small, records_file)
    rec = small[2]
    prompt = Prompt(box=[rec.gt_box[0] + 3, rec.gt_box[1], rec.gt_box[2] + 3, rec.gt_box[3]], origin="grounding_dino")
    row = {"obj_id": rec.obj_id, "image_id": rec.image_id, "iou": 0.55, "det_score": 0.9, "detection_line": 7,
           "replay_mode": "interactive_box", "prompt": {"box": prompt.box, "points": [], "origin": "grounding_dino"},
           "severity": severity_columns(describe(prompt, rec, small))}
    failures = run / "failures.jsonl"
    failures.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({
        "run_id": "fake_mining", "source": "grounding_dino", "n_failures": 1,
        "sources_sha256": {"records": file_sha256(records_file)},
        "artifacts_sha256": {"failures.jsonl": file_sha256(failures)}}), encoding="utf-8")

    real = RealFailurePrompts(run, records_file)
    fn = make_prompt_fn("mixed", real=real, seed=0)
    generate_samples(DummySegmenter(small), small, _loader(small), tmp_path / "s", crop_size=32, shard_size=4,
                     log_every=0, prompt_fn=fn, max_objects_per_image=None, extra_meta=VariantMeta(real))
    ds = load_samples(tmp_path / "s")
    got = [m for m in ds.meta if m["obj_id"] == rec.obj_id]
    assert [m["prompt_source"] for m in got] == ["gt", "real", "synthetic"]
    assert got[1]["mining_run"] == "fake_mining" and got[1]["mining_iou"] == 0.55 and got[1]["box"] == prompt.box
    assert len(ds.meta) == len(small) + 2
