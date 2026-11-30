"""Mine real COCO TRAIN failures with exact matched prompts (GPU for box sources)."""

import argparse
import json

from promptcorrect.data.mining import SOURCES, run_mining
from promptcorrect.data.prepare import rooted_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--coco-train", default="coco/annotations/instances_train2017.json")
    parser.add_argument("--coco-val", default="coco/annotations/instances_val2017.json")
    parser.add_argument("--lvis-val", default="lvis/lvis_v1_val.json")
    parser.add_argument("--records", required=True, help="relative to data_root")
    parser.add_argument("--detections", required=True, help="relative to cache_root; requires adjacent manifest")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--images", nargs="+", default=["coco/train2017"])
    parser.add_argument("--checkpoint", default="sam3/sam3.pt", help="relative to ckpt_root")
    parser.add_argument("--min-iou", type=float, default=0.3)
    parser.add_argument("--max-iou", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    data = lambda p: rooted_path(args.paths, "data_root", p)
    manifest = run_mining(
        data(args.coco_train), data(args.coco_val), data(args.lvis_val), data(args.records),
        rooted_path(args.paths, "cache_root", args.detections),
        rooted_path(args.paths, "runs_root", args.run_id), source=args.source, seed=args.seed,
        min_iou=args.min_iou, max_iou=args.max_iou,
        image_dirs=[data(p) for p in args.images],
        checkpoint=rooted_path(args.paths, "ckpt_root", args.checkpoint),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
