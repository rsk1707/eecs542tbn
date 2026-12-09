"""LVIS-train record builder (CPU, synthetic annotations): seen categories only, no LVIS-val / COCO-val images."""

import pytest

from promptcorrect.data.lvis_train import build_lvis_train_records, candidate_images, check_no_leakage

COCO_CATS = [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}]


def _lvis():
    cats = [{"id": 10, "name": "person", "synset": "person.n.01", "synonyms": ["person"]},
            {"id": 11, "name": "car", "synset": "car.n.01", "synonyms": ["car"]},
            {"id": 12, "name": "kite", "synset": "kite.n.03", "synonyms": ["kite"]},
            {"id": 13, "name": "lamp", "synset": "lamp.n.02", "synonyms": ["lamp"]}]
    split = {1: "train2017", 2: "train2017", 3: "train2017", 4: "train2017", 5: "train2017", 6: "train2017", 7: "val2017"}
    images = [{"id": i, "height": 120, "width": 120, "coco_url": f"http://images.cocodataset.org/{d}/{i:012d}.jpg"}
              for i, d in split.items()]
    anns, k = [], 1
    for img in split:
        for cat in (10, 11, 12, 13):  # every image has an object of every category
            x = 10 + 3 * (cat - 10)
            anns.append({"id": k, "image_id": img, "category_id": cat, "iscrowd": 0, "area": 1600.0,
                         "bbox": [x, 10, 40, 40],
                         "segmentation": [[x, 10, x + 40, 10, x + 40, 50, x, 50]]})
            k += 1
    anns.append({"id": k, "image_id": 1, "category_id": 10, "iscrowd": 1, "area": 1600.0, "bbox": [60, 60, 40, 40],
                 "segmentation": [[60, 60, 100, 60, 100, 100, 60, 100]]})  # crowd: ignored
    return {"images": images, "annotations": anns, "categories": cats}


def _review():
    rows = []
    for c in _lvis()["categories"]:
        seen = c["id"] in (10, 11)
        rows.append({"lvis_category_id": c["id"], "name": c["name"], "synset": c["synset"],
                     "coco_category_ids": [c["id"] - 9] if seen else [], "novelty": "seen" if seen else "unseen",
                     "reviewed": True, "review_notes": "test"})
    return {"schema_version": 1, "categories": rows}


def test_only_seen_categories_and_only_leakage_safe_images():
    lv, review = _lvis(), _review()
    pool, info = candidate_images(lv, lvis_val_ids={6}, coco_val_ids={5})
    assert pool == [1, 2, 3, 4]
    assert info["dropped_not_coco_train2017"] == 1 and info["dropped_in_lvis_val"] == 1 and info["dropped_in_coco_val"] == 1
    recs, info = build_lvis_train_records(lv, review, COCO_CATS, {6}, {5}, n_images=3, seed=0)
    assert len(recs) == 3 * 2  # two seen categories per image; crowd, kite and lamp objects are not training targets
    assert {r.category_id for r in recs} == {10, 11} and all(r.novelty == "seen" and r.source == "lvis" for r in recs)
    assert {r.image_id for r in recs} <= {1, 2, 3, 4} and info["n_images"] == 3 and info["n_objects"] == 6
    again, _ = build_lvis_train_records(lv, review, COCO_CATS, {6}, {5}, n_images=3, seed=0)
    assert [r.obj_id for r in again] == [r.obj_id for r in recs]  # deterministic


def test_asking_for_more_images_than_exist_fails_and_the_guard_catches_overlap():
    lv, review = _lvis(), _review()
    with pytest.raises(ValueError, match="only 4"):
        build_lvis_train_records(lv, review, COCO_CATS, {6}, {5}, n_images=5)
    recs, _ = build_lvis_train_records(lv, review, COCO_CATS, {6}, {5}, n_images=4)
    with pytest.raises(ValueError, match="LVIS-val"):
        check_no_leakage(recs, lvis_val_ids={recs[0].image_id}, coco_val_ids=set(), seen_categories={10, 11})
    with pytest.raises(ValueError, match="COCO-val"):
        check_no_leakage(recs, lvis_val_ids=set(), coco_val_ids={recs[0].image_id}, seen_categories={10, 11})
    with pytest.raises(ValueError, match="unseen"):
        check_no_leakage(recs, lvis_val_ids=set(), coco_val_ids=set(), seen_categories={10})


def test_script_records_stage_end_to_end(tmp_path, monkeypatch):
    import importlib.util
    import json
    import sys
    from pathlib import Path

    root = tmp_path / "root"
    (root / "lvis").mkdir(parents=True)
    (root / "coco" / "annotations").mkdir(parents=True)
    lv = _lvis()
    (root / "lvis" / "lvis_v1_train.json").write_text(json.dumps(lv))
    val_images = [{"id": 6, "height": 120, "width": 120, "coco_url": "x/train2017/6.jpg"}]
    (root / "lvis" / "lvis_v1_val.json").write_text(json.dumps({"images": val_images, "annotations": [], "categories": lv["categories"]}))
    (root / "coco" / "annotations" / "instances_val2017.json").write_text(json.dumps(
        {"images": [{"id": 5, "height": 120, "width": 120}], "annotations": [], "categories": COCO_CATS}))
    (root / "review.json").write_text(json.dumps(_review()))
    paths = tmp_path / "paths.yaml"
    paths.write_text(f"data_root: {root}\ncache_root: {root}\nckpt_root: {root}\nruns_root: {tmp_path / 'runs'}\n")
    script = Path(__file__).resolve().parents[2] / "scripts" / "p1_make_lvis_train_samples.py"
    spec = importlib.util.spec_from_file_location("p1_make_lvis_train_samples", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    argv = ["x", "--paths", str(paths), "--run-id", "t0", "--review", "review.json", "--n-images", "3", "--records-only"]
    monkeypatch.setattr(sys, "argv", argv)
    mod.main()
    out = tmp_path / "runs" / "t0"
    info = json.loads((out / "records_manifest.json").read_text())
    assert info["n_objects"] == 6 and info["n_images"] == 3 and (out / "records.jsonl").exists()
    assert not (out / "meta.jsonl").exists()
    mod.main()  # a second records-only call reuses stage 1 instead of rebuilding
