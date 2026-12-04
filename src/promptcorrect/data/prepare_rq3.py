"""Reproducible, leakage-safe COCO train/val and LVIS-val handoff. Owner: P2."""

from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import random
import subprocess

from .io import new_text_file
from .lvis import build_lvis_records, draft_category_review, validate_category_review
from .prepare import file_sha256
from .records import build_coco_records, write_records
from .splits import training_split, write_split


def _read(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _write(value: dict, path: str | Path) -> None:
    with new_text_file(path) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _write_inventory(records, path: Path, n_images: int) -> dict:
    counts, sizes, categories, images = Counter(), Counter(), Counter(), set()
    novelty_sizes = {"seen": Counter(), "unseen": Counter()}

    def counted():
        for record in records:
            counts[record.novelty] += 1
            sizes[record.size_bin] += 1
            novelty_sizes[record.novelty][record.size_bin] += 1
            categories[str(record.category_id)] += 1
            images.add(record.image_id)
            yield record

    write_records(counted(), path)
    return {"n_selected_images": n_images, "n_images_with_objects": len(images),
            "n_objects": sum(counts.values()), "novelty": dict(counts),
            "size_bins": dict(sizes), "categories": dict(categories),
            "novelty_by_size": {key: dict(value) for key, value in novelty_sizes.items()}}


def prepare_lvis(coco_val_file: str | Path, lvis_val_file: str | Path,
                 review_file: str | Path, output_dir: str | Path) -> dict:
    """Prepare only approved LVIS evaluation records; reuse existing COCO data."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    inputs = {"coco_val": coco_val_file, "lvis_val": lvis_val_file, "category_review": review_file}
    hashes = {key: file_sha256(path) for key, path in inputs.items()}
    coco, lvis, review = _read(coco_val_file), _read(lvis_val_file), _read(review_file)
    if review.get("sources_sha256", {}).get("coco") != hashes["coco_val"] or review.get(
        "sources_sha256", {}
    ).get("lvis") != hashes["lvis_val"]:
        raise ValueError("Category review was drafted for different COCO-val/LVIS annotations")
    if not review.get("team_review", {}).get("p3") or not review.get("team_review", {}).get("p5"):
        raise ValueError("Record P3 and P5 category-policy agreement before production use")
    novelty = validate_category_review(review, coco["categories"], lvis["categories"])
    output_dir.mkdir(parents=True, exist_ok=False)
    _write(review, output_dir / "category_review.json")
    exclusions = []
    inventory = _write_inventory(build_lvis_records(lvis, novelty, excluded_annotations=exclusions),
                                 output_dir / "objects_lvis_val.jsonl", len(lvis["images"]))
    _write({"annotations": exclusions}, output_dir / "excluded_annotations.json")
    artifacts = ("category_review.json", "objects_lvis_val.jsonl", "excluded_annotations.json")
    manifest = {
        "schema_version": 1, "dataset": "lvis_val", "sources_sha256": hashes,
        "inventory": {"objects_lvis_val.jsonl": inventory}, "excluded_annotations": exclusions,
        "artifacts_sha256": {name: file_sha256(output_dir / name) for name in artifacts},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "filter": "iscrowd == 0 and not (box_w < 32 and box_h < 32); exclude empty rasterized LVIS masks",
        "novelty_policy": review.get("policy", "explicit reviewed category decisions"),
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pycocotools")},
    }
    _write(manifest, output_dir / "manifest.json")
    return manifest


def write_category_review(coco_file: str | Path, lvis_file: str | Path,
                          synsets_file: str | Path, output: str | Path) -> dict:
    """Write an unreviewed candidate map; annotation files stay outside git."""
    draft = draft_category_review(_read(coco_file)["categories"],
                                  _read(lvis_file)["categories"], _read(synsets_file))
    draft["sources_sha256"] = {
        "coco": file_sha256(coco_file), "lvis": file_sha256(lvis_file),
        "coco_synsets": file_sha256(synsets_file),
    }
    _write(draft, output)
    return {"n_categories": len(draft["categories"]),
            "n_exact_synset_candidates": sum(r["novelty"] == "seen" for r in draft["categories"]),
            "review_complete": False}


def prepare_training(coco_train_file: str | Path, coco_val_file: str | Path,
                     lvis_val_file: str | Path, output_dir: str | Path, *,
                     train_count: int | None = None, seed: int = 0) -> dict:
    """Prepare leakage-safe COCO training records without waiting for RQ3 labels.

    LVIS image exclusion needs only its images, independently of the semantic
    category review. No LVIS objects or evaluation labels are emitted here.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    files = {"coco_train": coco_train_file, "coco_val": coco_val_file, "lvis_val": lvis_val_file}
    annotations = {key: _read(path) for key, path in files.items()}
    if any(not value["images"] for value in annotations.values()):
        raise ValueError("Train, val and LVIS-val must each contain images")
    split = training_split(
        (im["id"] for im in annotations["coco_train"]["images"]),
        (im["id"] for im in annotations["coco_val"]["images"]),
        (im["id"] for im in annotations["lvis_val"]["images"]))
    eligible = len(split["train"])
    if train_count is not None:
        if not 0 < train_count <= eligible:
            raise ValueError("train_count must be positive and no larger than the leakage-safe pool")
        split["train"] = sorted(random.Random(seed).sample(split["train"], train_count))
    output_dir.mkdir(parents=True, exist_ok=False)
    write_split(split, output_dir / "splits.json")
    categories, sizes, image_ids = Counter(), Counter(), set()

    def counted():
        for record in build_coco_records(annotations["coco_train"], split["train"]):
            categories[str(record.category_id)] += 1
            sizes[record.size_bin] += 1
            image_ids.add(record.image_id)
            yield record

    write_records(counted(), output_dir / "objects_train.jsonl")
    manifest = {
        "schema_version": 1, "seed": seed, "train_count": train_count,
        "n_eligible_train_images": eligible, "n_selected_images": len(split["train"]),
        "n_images_with_objects": len(image_ids), "n_objects": sum(sizes.values()),
        "size_bins": dict(sizes), "categories": dict(categories),
        "n_lvis_val_excluded_from_train": len(split["lvis_val_excluded_from_train"]),
        "sources_sha256": {key: file_sha256(path) for key, path in files.items()},
        "artifacts_sha256": {name: file_sha256(output_dir / name)
                             for name in ("splits.json", "objects_train.jsonl")},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
    }
    _write(manifest, output_dir / "manifest.json")
    return manifest


def prepare_rq3(coco_train_file: str | Path, coco_val_file: str | Path,
                lvis_val_file: str | Path, review_file: str | Path,
                output_dir: str | Path, *, train_count: int | None = None,
                seed: int = 0) -> dict:
    """Build fixed splits and records; manifest.json marks a completed directory.

    Full COCO val and LVIS val are retained. Optional training subsampling occurs
    only AFTER excluding ALL LVIS-val images, including images with no retained
    objects. No images or checkpoints are needed. Existing directories are refused.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    inputs = {"coco_train": coco_train_file, "coco_val": coco_val_file,
              "lvis_val": lvis_val_file, "category_review": review_file}
    hashes = {key: file_sha256(path) for key, path in inputs.items()}
    review = _read(review_file)
    lvis = _read(lvis_val_file)
    val = _read(coco_val_file)
    train = _read(coco_train_file)
    if train["categories"] != val["categories"]:
        # Ordering is irrelevant, but category identity must agree.
        if sorted(train["categories"], key=lambda c: c["id"]) != sorted(val["categories"], key=lambda c: c["id"]):
            raise ValueError("COCO train/val categories disagree")
    if review.get("sources_sha256", {}).get("coco") != hashes["coco_val"] or review.get(
        "sources_sha256", {}
    ).get("lvis") != hashes["lvis_val"]:
        raise ValueError("Category review was drafted for different COCO-val/LVIS annotations")
    novelty = validate_category_review(review, val["categories"], lvis["categories"])
    split = training_split((im["id"] for im in train["images"]),
                           (im["id"] for im in val["images"]),
                           (im["id"] for im in lvis["images"]))
    n_eligible = len(split["train"])
    if train_count is not None:
        if not 0 < train_count <= n_eligible:
            raise ValueError("train_count must be positive and no larger than the leakage-safe pool")
        split["train"] = sorted(random.Random(seed).sample(split["train"], train_count))
    # Reserve the directory; a failed run never has a completion manifest.
    output_dir.mkdir(parents=True, exist_ok=False)
    write_split(split, output_dir / "splits.json")
    _write(review, output_dir / "category_review.json")
    exclusions = []
    builders = {
        "objects_train.jsonl": (build_coco_records(train, split["train"]), len(split["train"])),
        "objects_val.jsonl": (build_coco_records(val, split["val"]), len(split["val"])),
        "objects_lvis_val.jsonl": (build_lvis_records(lvis, novelty, excluded_annotations=exclusions), len(lvis["images"])),
    }
    inventory = {}
    for filename, (records, n_images) in builders.items():
        inventory[filename] = _write_inventory(records, output_dir / filename, n_images)
    _write({"annotations": exclusions}, output_dir / "excluded_annotations.json")
    manifest = {
        "schema_version": 1, "seed": seed, "train_count": train_count,
        "n_eligible_train_images": n_eligible,
        "n_lvis_val_excluded_from_train": len(split["lvis_val_excluded_from_train"]),
        "sources_sha256": hashes, "inventory": inventory,
        "artifacts_sha256": {name: file_sha256(output_dir / name) for name in
                             ["splits.json", "category_review.json", "excluded_annotations.json", *builders]},
        "excluded_annotations": exclusions,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "filter": "iscrowd == 0 and not (box_w < 32 and box_h < 32); exclude empty rasterized LVIS masks",
        "novelty_policy": "explicit reviewed category decisions; relative to COCO corrector training",
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pycocotools")},
        "thinness": "squared pixel-edge perimeter (including holes) / decoded mask area",
        "neighbors": "retained same-class centers at Euclidean distance <= reference box width",
    }
    _write(manifest, output_dir / "manifest.json")
    return manifest
