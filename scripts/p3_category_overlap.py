"""Evidence for the LVIS seen/unseen review: how often each LVIS-val category's objects are also COCO objects. Owner: P3.

LVIS images are COCO images, so an LVIS object whose mask largely coincides with a COCO-annotated object (any COCO
category) was in effect labelled for COCO-trained models, whatever its LVIS name. For every LVIS-val annotation this
finds the best mask IoU with a COCO train/val annotation on the same image, then summarises per LVIS category:
the share of objects matching a COCO object at IoU >= 0.5 and the COCO category they mostly match. CPU only.

    python scripts/p3_category_overlap.py --paths configs/paths/greatlakes.yaml \
        --proposal data/lvis_category_proposal.json --out category_overlap.csv

It produces evidence for the review; it does not decide or mark anything reviewed (P2/P3/P5 do that).
"""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

from promptcorrect.data.prepare import rooted_path


def rles(anns, h, w):
    out = []
    for a in anns:
        s = a["segmentation"]
        if isinstance(s, list):
            out.append(mask_utils.merge(mask_utils.frPyObjects(s, h, w)))
        else:
            out.append(mask_utils.frPyObjects(s, h, w) if isinstance(s["counts"], list) else s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--proposal", required=True)
    ap.add_argument("--lvis", default="lvis/lvis_v1_val.json", help="relative to data_root")
    ap.add_argument("--coco", nargs="+", default=["coco/annotations/instances_train2017.json",
                                                  "coco/annotations/instances_val2017.json"])
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lvis = json.loads(rooted_path(args.paths, "data_root", args.lvis).read_text())
    coco_by_image, coco_names = defaultdict(list), {}
    for f in args.coco:
        c = json.loads(rooted_path(args.paths, "data_root", f).read_text())
        coco_names |= {k["id"]: k["name"] for k in c["categories"]}
        for a in c["annotations"]:
            coco_by_image[a["image_id"]].append(a)
        del c
    size = {im["id"]: (im["height"], im["width"]) for im in lvis["images"]}
    lvis_by_image = defaultdict(list)
    for a in lvis["annotations"]:
        lvis_by_image[a["image_id"]].append(a)

    best = {}  # lvis annotation id -> (iou, coco category id)
    for n, (image_id, anns) in enumerate(lvis_by_image.items(), 1):
        coco = coco_by_image.get(image_id, [])
        if not coco:
            best |= {a["id"]: (0.0, None) for a in anns}
            continue
        h, w = size[image_id]
        ious = np.asarray(mask_utils.iou(rles(anns, h, w), rles(coco, h, w), [0] * len(coco)))
        for i, a in enumerate(anns):
            j = int(ious[i].argmax())
            best[a["id"]] = (float(ious[i, j]), coco[j]["category_id"])
        if n % 2000 == 0:
            print(f"{n}/{len(lvis_by_image)} images", flush=True)

    proposal = {r["lvis_category_id"]: r for r in json.loads(open(args.proposal).read())["categories"]}
    per_cat = defaultdict(list)
    for a in lvis["annotations"]:
        per_cat[a["category_id"]].append(best[a["id"]])
    rows = []
    for cid, hits in per_cat.items():
        matched = [c for i, c in hits if i >= args.thr]
        top, top_n = Counter(matched).most_common(1)[0] if matched else (None, 0)
        p = proposal[cid]
        rows.append({"lvis_category_id": cid, "name": p["name"], "proposed": p["novelty"],
                     "proposed_coco": ";".join(coco_names[i] for i in p["coco_category_ids"]), "n_val": len(hits),
                     f"coco_match@{args.thr}": round(len(matched) / len(hits), 4),
                     "top_coco": coco_names.get(top), "top_coco_share": round(top_n / len(hits), 4),
                     "median_best_iou": round(float(np.median([i for i, _ in hits])), 4)})
    df = pd.DataFrame(rows).sort_values(["proposed", f"coco_match@{args.thr}"], ascending=[True, False])
    df.to_csv(args.out, index=False)
    for nov, d in df.groupby("proposed"):
        print(f"{nov}: {len(d)} categories with val objects, {d.n_val.sum()} objects; "
              f"share of objects matching a COCO object: {np.average(d[f'coco_match@{args.thr}'], weights=d.n_val):.3f}")


if __name__ == "__main__":
    main()
