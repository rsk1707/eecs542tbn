"""Leakage-safe LVIS-train records for corrector training, seen categories only (CPU). Owner: P1 (reuses P2's builders).

Poster follow-up 4: train the corrector on LVIS-train and evaluate on held-out LVIS-val. The shift we want to remove is
the dataset shift (finer masks, many small objects), NOT the category novelty, so:

* only the *seen* categories of the reviewed COCO/LVIS policy (360) become training objects; the 843 unseen categories
  never appear as training targets, so "unseen" in the LVIS-val evaluation still means unseen by the corrector. They can
  still appear in the pixels as background context, exactly as non-COCO objects do in COCO training images;
* training images are LVIS-train images that are COCO train2017 images and are neither LVIS-val nor COCO-val images
  (CLAUDE.md decision 4.5, extended to the new training set); the build fails if the final choice overlaps either.

Objects use P2's LVIS record builder (same filter, masks, size bins, thinness as the evaluation records).
Neighbour counts and the `describe()` contamination columns of the samples only see the retained seen-category objects.
"""

from __future__ import annotations

import random
from collections import Counter

from promptcorrect.data.lvis import build_lvis_records, validate_category_review
from promptcorrect.types import ObjectRecord


def candidate_images(lvis_train: dict, lvis_val_ids, coco_val_ids) -> tuple[list[int], dict]:
    """LVIS-train images that are COCO train2017 images and not in LVIS-val / COCO-val, plus counts for the manifest."""
    lvis_val_ids, coco_val_ids = set(lvis_val_ids), set(coco_val_ids)
    keep, info = [], Counter()
    for im in lvis_train["images"]:
        info["n_lvis_train_images"] += 1
        if "/train2017/" not in im.get("coco_url", ""):
            info["dropped_not_coco_train2017"] += 1
        elif im["id"] in lvis_val_ids:
            info["dropped_in_lvis_val"] += 1
        elif im["id"] in coco_val_ids:
            info["dropped_in_coco_val"] += 1
        else:
            keep.append(im["id"])
    return sorted(keep), dict(info)


def build_lvis_train_records(lvis_train: dict, review: dict, coco_categories: list[dict], lvis_val_ids, coco_val_ids,
                             n_images: int, seed: int = 0) -> tuple[list[ObjectRecord], dict]:
    """Records of seen-category objects in `n_images` random leakage-safe LVIS-train images (each with >= 1 object).

    `review` is the bound P3/P5 category review (same file the LVIS-val evaluation records use).
    """
    novelty = validate_category_review(review, coco_categories, lvis_train["categories"])
    seen = {c for c, n in novelty.items() if n == "seen"}
    pool, info = candidate_images(lvis_train, lvis_val_ids, coco_val_ids)
    in_pool = set(pool)
    # same cheap filter as the record builder (no rasterizing): seen category, not crowd, not tiny in both box sides
    anns = [a for a in lvis_train["annotations"]
            if a["category_id"] in seen and a["image_id"] in in_pool and not a.get("iscrowd", 0)
            and not (a["bbox"][2] < 32 and a["bbox"][3] < 32)]
    with_objects = sorted({a["image_id"] for a in anns})
    if n_images > len(with_objects):
        raise ValueError(f"asked for {n_images} images but only {len(with_objects)} leakage-safe images have "
                         "seen-category objects")
    chosen = sorted(random.Random(seed).sample(with_objects, n_images))
    cs = set(chosen)
    # P2's builder on a seen-only copy of the annotations (it needs every category's novelty, which we keep)
    records = list(build_lvis_records({**lvis_train, "annotations": [a for a in anns if a["image_id"] in cs]},
                                      novelty, chosen))
    check_no_leakage(records, lvis_val_ids, coco_val_ids, seen)
    info.update({"n_seen_categories": len(seen), "n_pool_images_with_seen_objects": len(with_objects),
                 "n_images": len(chosen), "n_images_with_records": len({r.image_id for r in records}),
                 "n_objects": len(records), "seed": seed, "size_bins": dict(Counter(r.size_bin for r in records)),
                 "n_categories_used": len({r.category_id for r in records})})
    return records, info


def check_no_leakage(records: list[ObjectRecord], lvis_val_ids, coco_val_ids, seen_categories) -> None:
    """The guarantees above, re-checked on the final records."""
    images = {r.image_id for r in records}
    if images & set(lvis_val_ids):
        raise ValueError("training images overlap LVIS-val")
    if images & set(coco_val_ids):
        raise ValueError("training images overlap COCO-val")
    if any(r.category_id not in seen_categories or r.novelty != "seen" for r in records):
        raise ValueError("an unseen-category object reached the training records")
