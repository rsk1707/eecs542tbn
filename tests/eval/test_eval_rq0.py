import numpy as np
import pandas as pd
import torch

from promptcorrect.corrector.model import CorrectorNet
from promptcorrect.corrector.policy import CorrectorPolicy
from promptcorrect.data.records import encode_rle
from promptcorrect.eval.results import read_results, write_results
from promptcorrect.eval.rq0 import ann_id, ignore_masks, run_rq0


def _setup(objects):
    anns = [dict(id=int(o.obj_id.split(":")[1]), image_id=o.image_id, category_id=o.category_id,
                 segmentation=o.gt_mask) for o in objects]
    crowd = np.zeros((240, 320), bool); crowd[0:20, 0:60] = True        # a person crowd in image 1
    anns.append(dict(id=999, image_id=1, category_id=1, segmentation=encode_rle(crowd)))
    person = next(o for o in objects if o.image_id == 1 and o.category_name == "person")
    x0, y0, x1, y1 = person.gt_box
    gd = {(1, "person"): [dict(box=[x0 + 4, y0 + 4, x1 - 4, y1 - 4], score=0.8)]}  # image 1 cat: no detection
    sam = {(1, "person"): [dict(box=person.gt_box, score=0.9, mask_rle=person.gt_mask),
                           dict(box=[0, 0, 60, 20], score=0.4, mask_rle=encode_rle(crowd))]}
    return {"annotations": anns}, {"grounding_dino": gd, "sam3_text": sam}, person


def test_rq0_end_to_end_on_dummy(seg, objects, tmp_path):
    annotations, dets, person = _setup(objects)
    rows = run_rq0(seg, objects, annotations, dets, run_id="demo_t", max_clicks=3, log_every=0)
    write_results(rows, tmp_path / "demo_t")                          # validates registry + unique keys
    df = read_results(tmp_path / "demo_t")
    b0 = df[(df.method == "b0_none") & (df.step == 0)].set_index(["prompt_origin", "obj_id"])

    assert len(b0.loc["gt"]) == len(objects) and b0.loc["gt", "detected"].all()
    assert b0.loc[("sam3_text_mask", person.obj_id), "iou"] == 1.0   # its GT mask, crowd detection ignored
    gd = b0.loc["grounding_dino"]
    assert gd.loc[person.obj_id, "detected"] and gd.loc[person.obj_id, "det_score"] == 0.8
    missed = gd[~gd.detected]
    assert len(missed) == len(objects) - 1 and (missed.iou == 0).all()
    assert df[(df.prompt_origin == "grounding_dino") & (df.method == "oracle_clicks")].obj_id.unique().tolist() == [person.obj_id]

    oc = df[(df.prompt_origin == "gt") & (df.method == "oracle_clicks")]
    first = oc[oc.obj_id == person.obj_id].sort_values("step")
    assert first.step.tolist() == list(range(len(first))) and first.n_points.tolist() == first.step.tolist()
    assert first.iou.max() > first.iou.iloc[0]
    assert first.boundary_iou.iloc[1:].isna().all() and pd.notna(first.boundary_iou.iloc[0])
    assert np.isclose(first.iou.iloc[0], b0.loc[("gt", person.obj_id), "iou"])


def test_rq0_baselines_share_step0_and_budget(seg, objects, tmp_path):
    annotations, dets, person = _setup(objects)
    methods = ("oracle_clicks", "b1_random_k", "b2_multimask", "b3_box_refit", "b3_unc_click")
    rows = run_rq0(seg, objects, annotations, dets, run_id="demo_b", sources=("gt",), methods=methods,
                   max_clicks=2, use_prev_mask=False, log_every=0)
    df = read_results(write_results(rows, tmp_path / "demo_b").parent)
    assert set(df.method) == {"b0_none", *methods}
    s0 = df[df.step == 0].groupby("obj_id").iou.nunique()
    assert (s0 == 1).all()                                            # every method starts from the same mask
    assert df.step.max() == 2 and df[df.method == "b2_multimask"].step.max() == 1
    again = run_rq0(seg, objects, annotations, dets, run_id="demo_b", sources=("gt",), methods=("b1_random_k",),
                    max_clicks=2, log_every=0)
    r1 = [(r.obj_id, r.step, r.iou) for r in rows if r.method == "b1_random_k"]
    assert r1 == [(r.obj_id, r.step, r.iou) for r in again if r.method == "b1_random_k"]  # seeded per object


def test_ignore_masks_works_for_lvis_ids():
    m = np.zeros((4, 4), bool); m[:2] = True
    anns = [dict(id=5, category_id=1, segmentation=encode_rle(m)), dict(id=6, category_id=1, segmentation=encode_rle(m)),
            dict(id=7, category_id=2, segmentation=encode_rle(m))]
    for prefix in ("coco", "lvis"):
        ids = {ann_id(f"{prefix}:5")}
        assert len(ignore_masks(anns, ids, 1, (4, 4))) == 1   # 6 only: 5 is a record, 7 another category


def test_rq0_correctors_on_detector_boxes(seg, objects, tmp_path):
    annotations, dets, person = _setup(objects)
    torch.manual_seed(0)
    net = CorrectorNet(base=8, quality_head=True)
    pols = {"corrector_v1": CorrectorPolicy(net, "cpu", crop_size=32, err_threshold=0.0),             # always clicks
            "corrector_v2": CorrectorPolicy(net, "cpu", crop_size=32, err_threshold=0.0, quality_threshold=-1)}  # never
    load = lambda image_id: np.zeros((240, 320, 3), np.uint8)
    rows = run_rq0(seg, objects, annotations, dets, run_id="demo_c", sources=("gt", "grounding_dino"),
                   methods=("oracle_clicks",), max_clicks=2, policies=pols, load_image=load, log_every=0)
    df = read_results(write_results(rows, tmp_path / "demo_c").parent)
    assert (df[df.step == 0].groupby(["obj_id", "prompt_origin"]).iou.nunique() == 1).all()
    v1, v2 = df[df.method == "corrector_v1"], df[df.method == "corrector_v2"]
    assert v1.step.max() == 2 and (v1[v1.step > 0].n_points == v1[v1.step > 0].step).all()
    assert (v2.step == 0).all() and len(v2) == len(v1[v1.step == 0])                # abstains: step 0 only
    assert set(v1[v1.prompt_origin == "grounding_dino"].obj_id) == {person.obj_id}   # matched detection only
