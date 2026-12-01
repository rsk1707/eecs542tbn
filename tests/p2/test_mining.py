from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from promptcorrect.data.mining import load_verified_detections, mine_failures, run_mining
from promptcorrect.data.prepare import file_sha256
from promptcorrect.data.prepare_rq3 import prepare_training
from promptcorrect.data.records import build_coco_records, decode_rle, encode_rle, read_records, write_records
from promptcorrect.data.real_prompts import RealFailurePrompts
from test_prepare_rq3 import inputs
from test_records import coco_fixture


def detection_fixture(tmp_path):
    train = coco_fixture()
    train["annotations"] = [a for a in train["annotations"] if not a.get("iscrowd", 0)]
    records = list(build_coco_records(train))
    records_file = tmp_path / "records.jsonl"
    write_records(records, records_file)
    detections = tmp_path / "detections.jsonl"
    gt = decode_rle(records[0].gt_mask)
    mask = gt.copy()
    mask[16:] = False  # 0.5 IoU with first object, deliberately ambiguous same phrase.
    # The higher-score row is a different object: test matched index, not score order.
    other = next(r for r in records if r.obj_id == "coco:7")
    rows = [
        {"image_id": 10, "phrase": "test object", "box": other.gt_box,
         "mask_rle": other.gt_mask, "score": 0.95},
        {"image_id": 10, "phrase": "test object", "box": [0, 0, 32, 16],
         "mask_rle": encode_rle(mask), "score": 0.7},
    ]
    detections.write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {"backend": "sam3", "n_detections": 2,
                "records_sha256": file_sha256(records_file), "detections_sha256": file_sha256(detections),
                "queries": [{"image_id": 10, "phrase": p} for p in ("test object", "other")]}
    detections.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    return train, records, records_file, detections, rows


def test_text_mining_persists_exact_matched_prompt_and_initial_mask(tmp_path):
    train, records, records_file, path, detections = detection_fixture(tmp_path)
    grouped, _ = load_verified_detections(path, records_file, records)
    rows, failures = mine_failures(records, train, [99], [100], grouped,
                                   source="sam3_text_mask", run_id="test", log_every=0)
    assert len(rows) == len(records) == 5
    assert sum(r.detected for r in rows) == 2
    assert len(failures) == 1
    failure = failures[0]
    assert failure["obj_id"] == "coco:1" and failure["detection_line"] == 2
    assert failure["iou"] == 0.5 and failure["prompt"]["box"] == [0, 0, 32, 16]
    assert failure["prompt"]["phrase"] == "test object" and failure["replay_mode"] == "text_mask"
    assert failure["initial_mask_rle"] == detections[1]["mask_rle"]
    assert "delta_log_sh" in failure["severity"]
    missed = [r for r in rows if not r.detected]
    assert all(r.iou == 0 and r.n_decoder_calls == 0 for r in missed)
    _, exact = mine_failures(records, train, [99], [100], grouped, source="sam3_text_mask",
                             run_id="exact", min_iou=0.5, max_iou=0.5, log_every=0)
    assert len(exact) == 1
    _, above = mine_failures(records, train, [99], [100], grouped, source="sam3_text_mask",
                             run_id="above", min_iou=0.5001, max_iou=0.85, log_every=0)
    assert above == []


def test_crowd_overlapping_predictions_are_ignored(tmp_path):
    train, records, records_file, path, _ = detection_fixture(tmp_path)
    crowd = next(a for a in coco_fixture()["annotations"] if a.get("iscrowd"))
    train["annotations"].append(crowd)
    grouped, _ = load_verified_detections(path, records_file, records)
    rows, failures = mine_failures(records, train, [99], [100], grouped,
                                   source="sam3_text_mask", run_id="crowd", log_every=0)
    assert failures == []
    assert not next(r for r in rows if r.obj_id == "coco:1").detected


def test_box_mining_runs_shared_segmenter_contract(tmp_path):
    train, records, records_file, path, raw = detection_fixture(tmp_path)
    grouped, _ = load_verified_detections(path, records_file, records)

    class Segmenter:
        def set_image(self, image_id):
            assert image_id == 10

        def predict(self, prompts):
            assert [p.box for p in prompts] == [r["box"] for r in raw]
            return [SimpleNamespace(mask=decode_rle(r["mask_rle"]), iou_score=0.9) for r in raw]

        def full_res_mask(self, output):
            return output.mask

    rows, failures = mine_failures(records, train, [99], [100], grouped,
                                   source="grounding_dino", run_id="boxes", segmenter=Segmenter(), log_every=0)
    assert failures[0]["replay_mode"] == "interactive_box"
    assert all(r.n_decoder_calls == 1 for r in rows if r.detected)
    assert next(r for r in rows if r.obj_id == "coco:1").pred_iou == 0.9
    files = []
    for name, value in [("train", train), ("val", {"images": [{"id": 99}]}),
                        ("lvis", {"images": [{"id": 100}]})]:
        file = tmp_path / f"{name}.json"
        file.write_text(json.dumps(value))
        files.append(file)
    out = tmp_path / "box_run"
    run_mining(*files, records_file, path, out, source="sam3_text", segmenter=Segmenter())
    hook = RealFailurePrompts(out, records_file)
    assert hook(records[0], records)[0].box == [0., 0., 32., 16.]
    assert hook(records[1], records) == []
    meta = hook.extra_meta(None, records[0], records)
    assert meta["mining_iou"] == 0.5 and meta["detection_line"] == 2
    assert len(meta["mining_manifest_sha256"]) == 64
    (out / "failures.jsonl").write_text("corrupted")
    with pytest.raises(ValueError, match="hash"):
        RealFailurePrompts(out, records_file)


@pytest.mark.parametrize("val_ids,lvis_ids", [([10], [100]), ([99], [10]), ([], [100]), ([99], [])])
def test_validation_and_lvis_images_never_mined(tmp_path, val_ids, lvis_ids):
    train, records, *_ = detection_fixture(tmp_path)
    with pytest.raises(ValueError):
        mine_failures(records, train, val_ids, lvis_ids, {}, source="sam3_text_mask", run_id="bad")


def test_mining_does_not_trust_changed_records_or_partial_exports(tmp_path):
    train, records, records_file, path, _ = detection_fixture(tmp_path)
    altered = deepcopy(records)
    altered[0].gt_box[2] += 1
    with pytest.raises(ValueError, match="canonical"):
        mine_failures(altered, train, [99], [100], {}, source="sam3_text_mask", run_id="bad")
    manifest_file = path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_file.read_text())
    manifest["queries"].pop()
    manifest_file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="coverage"):
        load_verified_detections(path, records_file, records)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="hashes"):
        load_verified_detections(path, records_file, records)


def test_run_writes_p3_results_and_reproducible_mining_manifest(tmp_path):
    train, _, records_file, path, _ = detection_fixture(tmp_path)
    files = []
    for name, data in [("train", train), ("val", {"images": [{"id": 99}]}),
                       ("lvis", {"images": [{"id": 100}]})]:
        file = tmp_path / f"{name}.json"
        file.write_text(json.dumps(data))
        files.append(file)
    out = tmp_path / "real_failures"
    manifest = run_mining(*files, records_file, path, out, source="sam3_text_mask")
    assert manifest["n_objects"] == 5 and manifest["n_failures"] == 1
    result = pd.read_parquet(out / "results.parquet")
    assert len(result) == 5 and result.run_id.unique().tolist() == ["real_failures"]
    for artifact, digest in manifest["artifacts_sha256"].items():
        assert file_sha256(out / artifact) == digest
    assert manifest == json.loads((out / "manifest.json").read_text())
    with pytest.raises(ValueError, match="Text-mask"):
        RealFailurePrompts(out, records_file)
    with pytest.raises(FileExistsError):
        run_mining(*files, records_file, path, out, source="sam3_text_mask")


def test_prepare_training_does_not_need_novelty_review(tmp_path):
    paths = inputs(tmp_path)
    out = tmp_path / "training"
    manifest = prepare_training(*paths[:3], out, train_count=1, seed=0)
    assert manifest["n_selected_images"] == 1 and manifest["n_objects"] == 5
    assert manifest["n_lvis_val_excluded_from_train"] == 1
    assert {r.image_id for r in read_records(out / "objects_train.jsonl")} <= {30, 40}
