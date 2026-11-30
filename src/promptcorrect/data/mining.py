"""P2 real training failures, using P3's matching/metrics and P4's severity.

The matched prompt is persisted here; no changes to P3's ResultRow are needed.
Validation/LVIS images and incomplete or mismatched detector exports are rejected.
"""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np

from promptcorrect.config import RunConfig, resolve_git_commit, save_run_config
from promptcorrect.eval.matching import match
from promptcorrect.eval.metrics import boundary_iou, iou
from promptcorrect.eval.results import write_results
from promptcorrect.perturb.severity import describe, severity_columns
from promptcorrect.types import Prompt, ResultRow

from .io import new_text_file
from .prepare import file_sha256
from .records import annotation_mask, build_coco_records, decode_rle, encode_rle, group_by_image, read_records
from .splits import training_split

SOURCES = ("grounding_dino", "sam3_text", "sam3_text_mask")


def validate_training_records(records, train: dict, val_ids, lvis_ids) -> dict:
    """Check records against canonical annotations AFTER guarding image leakage."""
    if not records:
        raise ValueError("No training records supplied")
    if not val_ids or not lvis_ids:
        raise ValueError("Official COCO-val and LVIS-val image IDs are required")
    split = training_split((im["id"] for im in train["images"]), val_ids, lvis_ids)
    allowed = set(split["train"])
    if any(r.source != "coco" or r.image_id not in allowed for r in records):
        raise ValueError("Mining accepts only COCO training images outside COCO/LVIS validation")
    if len({r.obj_id for r in records}) != len(records):
        raise ValueError("Duplicate object IDs")
    canonical = {r.obj_id: r for r in build_coco_records(train, {r.image_id for r in records})}
    if any(r.obj_id not in canonical or r != canonical[r.obj_id] for r in records):
        raise ValueError("Records disagree with canonical training annotations")
    return split


def load_verified_detections(path: str | Path, records_file: str | Path, records) -> tuple[dict, dict]:
    """Require hashes and complete query coverage, including zero-result queries."""
    path = Path(path)
    manifest_path = path.with_suffix(".manifest.json")
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if metadata["records_sha256"] != file_sha256(records_file) or metadata["detections_sha256"] != file_sha256(path):
        raise ValueError("Detector export hashes disagree with inputs")
    expected = {(r.image_id, r.category_name.replace("_", " ")) for r in records}
    queries = [(q["image_id"], q["phrase"]) for q in metadata["queries"]]
    if set(queries) != expected or len(queries) != len(expected):
        raise ValueError("Detector query coverage is incomplete or duplicated")
    grouped = defaultdict(list)
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["image_id"], row["phrase"])
            box, score = row["box"], row["score"]
            if key not in expected or len(box) != 4 or not all(math.isfinite(v) for v in box) or (
                box[2] <= box[0] or box[3] <= box[1] or not math.isfinite(score) or not 0 <= score <= 1
            ):
                raise ValueError(f"Invalid detection on line {line_number}")
            grouped[key].append({**row, "detection_line": line_number})
            count += 1
    if count != metadata["n_detections"]:
        raise ValueError("Detector manifest count disagrees with JSONL")
    for rows in grouped.values():
        rows.sort(key=lambda r: (-r["score"], r["detection_line"]))
    return dict(grouped), metadata


def mine_failures(records, train: dict, val_ids, lvis_ids, detections: dict, *,
                  source: str, run_id: str, segmenter=None, min_iou: float = 0.3,
                  max_iou: float = 0.85, log_every: int = 25) -> tuple[list, list]:
    """Return (P3 baseline ResultRows for every object, matched failure dicts).

    Thresholds are inclusive on INITIAL masks. Misses receive a result row but
    never become training prompts. Text-mask failures retain their text mask;
    box failures retain the interactive mask and the exact detection box.
    """
    if source not in SOURCES or not 0 <= min_iou <= max_iou <= 1:
        raise ValueError("Invalid source or failure IoU interval")
    if source != "sam3_text_mask" and segmenter is None:
        raise ValueError("Box-source mining requires a Segmenter")
    validate_training_records(records, train, val_ids, lvis_ids)
    by_image = group_by_image(records)
    annotations = defaultdict(list)
    for ann in train["annotations"]:
        annotations[ann["image_id"]].append(ann)
    rows, failures = [], []
    for n, (image_id, image_records) in enumerate(sorted(by_image.items()), 1):
        if source != "sam3_text_mask":
            segmenter.set_image(image_id)
        gts = {r.obj_id: decode_rle(r.gt_mask) for r in image_records}
        record_ids = {r.obj_id for r in image_records}
        groups = defaultdict(list)
        for r in image_records:
            groups[r.category_name.replace("_", " ")].append(r)
        for phrase, objects in sorted(groups.items()):
            dets = detections.get((image_id, phrase), [])
            if source == "sam3_text_mask":
                masks = [decode_rle(d["mask_rle"]) for d in dets]
                outputs, elapsed = [], 0.0
            else:
                start = time.perf_counter()
                outputs = segmenter.predict([Prompt(box=list(d["box"]), origin=source) for d in dets]) if dets else []
                if len(outputs) != len(dets):
                    raise ValueError("Segmenter output count disagrees with prompts")
                masks = [np.asarray(segmenter.full_res_mask(out), dtype=bool) for out in outputs]
                elapsed = (time.perf_counter() - start) * 1000 / max(len(dets), 1)
            hw = gts[objects[0].obj_id].shape
            ignored = [annotation_mask(a["segmentation"], *hw) for a in annotations[image_id]
                       if a["category_id"] == objects[0].category_id and f"coco:{a['id']}" not in record_ids]
            result = match(masks, [gts[r.obj_id] for r in objects], ignore_masks=ignored)
            prediction_for = {g: p for p, g, _ in result.pairs}
            for g, record in enumerate(objects):
                p = prediction_for.get(g)
                common = dict(run_id=run_id, obj_id=record.obj_id, image_id=image_id, method="b0_none",
                              step=0, prompt_origin=source, novelty=record.novelty,
                              size_bin=record.size_bin, thinness=record.thinness)
                if p is None:
                    rows.append(ResultRow(**common, iou=0.0, boundary_iou=0.0, detected=False))
                    continue
                detection, mask, gt = dets[p], masks[p], gts[record.obj_id]
                value = iou(mask, gt)
                prompt = Prompt(box=list(detection["box"]), origin=source)
                severity = severity_columns(describe(prompt, record, image_records, mask_cache=gts))
                rows.append(ResultRow(**common, iou=value, boundary_iou=boundary_iou(mask, gt),
                                      detected=True, det_score=float(detection["score"]), latency_ms=elapsed,
                                      pred_iou=float(outputs[p].iou_score) if outputs else None,
                                      n_decoder_calls=0 if source == "sam3_text_mask" else 1, **severity))
                if min_iou <= value <= max_iou:
                    failures.append({
                        "schema_version": 1, "obj_id": record.obj_id, "image_id": image_id,
                        "source": source, "category_id": record.category_id,
                        "size_bin": record.size_bin, "iou": value,
                        "prompt": {"box": list(map(float, detection["box"])), "points": [],
                                   "origin": source, "phrase": phrase},
                        "initial_mask_rle": encode_rle(mask),
                        "replay_mode": "text_mask" if source == "sam3_text_mask" else "interactive_box",
                        "detection_line": detection["detection_line"],
                        "det_score": float(detection["score"]), "severity": severity,
                    })
        if log_every and n % log_every == 0:
            print(f"[p2 mining] {n}/{len(by_image)} images, {len(failures)} failures", flush=True)
    return rows, failures


def run_mining(train_file, val_file, lvis_file, records_file, detections_file, output_dir, *,
               source: str, seed: int = 0, min_iou: float = 0.3, max_iou: float = 0.85,
               image_dirs=(), checkpoint=None, segmenter=None) -> dict:
    """Run the mining handoff. manifest.json is published only after all outputs."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if source not in SOURCES or not 0 <= min_iou <= max_iou <= 1:
        raise ValueError("Invalid source or failure IoU interval")
    files = {"coco_train": train_file, "coco_val": val_file, "lvis_val": lvis_file,
             "records": records_file, "detections": detections_file,
             "detector_manifest": Path(detections_file).with_suffix(".manifest.json")}
    hashes = {key: file_sha256(path) for key, path in files.items()}
    train, val, lvis = [json.loads(Path(p).read_text(encoding="utf-8")) for p in (train_file, val_file, lvis_file)]
    val_ids, lvis_ids = [im["id"] for im in val["images"]], [im["id"] for im in lvis["images"]]
    records = list(read_records(records_file))
    split = validate_training_records(records, train, val_ids, lvis_ids)
    detections, detector = load_verified_detections(detections_file, records_file, records)
    if source == "grounding_dino" and not detector.get("model_id"):
        raise ValueError("Grounding DINO mining requires its independent detector manifest")
    if source.startswith("sam3_text") and detector.get("backend") != "sam3":
        raise ValueError("SAM 3 text mining requires a SAM 3 export manifest")
    random.seed(seed)
    np.random.seed(seed)
    segmenter_info = None
    if source != "sam3_text_mask":
        if segmenter is None:
            if checkpoint is None:
                raise ValueError("A SAM 3 checkpoint is required for box mining")
            from promptcorrect.segmenters.sam3 import Sam3Segmenter
            import torch
            torch.manual_seed(seed)
            segmenter_info = {"checkpoint_sha256": file_sha256(checkpoint), "fill_small_holes": False}
            segmenter = Sam3Segmenter(ckpt_path=str(checkpoint), image_dirs=list(image_dirs),
                                      fill_small_holes=False, track_presence=False)
        else:
            segmenter_info = {"injected": type(segmenter).__name__}
    rows, failures = mine_failures(records, train, val_ids, lvis_ids, detections, source=source,
                                  run_id=output_dir.name, segmenter=segmenter, min_iou=min_iou, max_iou=max_iou)
    output_dir.mkdir(parents=True, exist_ok=False)
    with new_text_file(output_dir / "failures.jsonl") as stream:
        for failure in failures:
            stream.write(json.dumps(failure, allow_nan=False) + "\n")
    write_results(rows, output_dir)
    save_run_config(RunConfig(run_id=output_dir.name, git_commit=resolve_git_commit(), seed=seed,
                              backend="sam3", train_data="real", perturbations=[], max_steps=0,
                              splits_file=str((output_dir / "splits.json").resolve())), output_dir)
    with new_text_file(output_dir / "splits.json") as stream:
        json.dump({**split, "train": sorted({r.image_id for r in records})}, stream, indent=2)
    with new_text_file(output_dir / "detector_manifest.json") as stream:
        json.dump(detector, stream, indent=2, allow_nan=False)
    manifest = {
        "schema_version": 1, "run_id": output_dir.name, "source": source, "seed": seed,
        "min_iou": min_iou, "max_iou": max_iou, "thresholds_inclusive": True,
        "n_objects": len(rows), "n_detected": sum(r.detected for r in rows),
        "n_failures": len(failures), "size_bins": dict(Counter(f["size_bin"] for f in failures)),
        "sources_sha256": hashes, "segmenter": segmenter_info,
        "artifacts_sha256": {name: file_sha256(output_dir / name) for name in (
            "failures.jsonl", "results.parquet", "config.yaml", "splits.json", "detector_manifest.json")},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
    }
    with new_text_file(output_dir / "manifest.json") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    return manifest
