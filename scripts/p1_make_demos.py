"""Qualitative demo figures for the poster (GPU, a few minutes). Owner: P1.

    sbatch --account=eecs542f26s001_class --time=00:40:00 --mem=64G --job-name=demos slurm/run_gpu.sbatch \
        scripts/p1_make_demos.py --paths $HOME/paths_personal.yaml --corrector-train-run p5v1_train_0 \
        --calib-run p5v1_calib_0

Picks objects from the finished run `results/rq0_v1_fb_1/results.parquet` (GT boxes): where corrector v1 fixes a failing
mask, where it abstains but an ideal click would help, and where its click makes a mask worse. Replays those objects on SAM 3
exactly like `run_rq0.py` (one v1 click and one ideal click, previous logits fed back) and draws them. Writes the combined
figure, one figure per case and `cases.json` (recorded vs replayed IoUs) to --out. Not a new experiment: no numbers on the
poster come from this script except the per-example IoUs printed on the panels.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run_rq0.load_policies

from run_rq0 import load_policies  # noqa: E402

from promptcorrect.config import set_seed  # noqa: E402
from promptcorrect.corrector.samples import load_coco_image  # noqa: E402
from promptcorrect.data.prepare import rooted_path  # noqa: E402
from promptcorrect.data.records import read_records  # noqa: E402
from promptcorrect.viz.demos import render_cases, replay_image, select_cases, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--results", type=Path, default=Path("results/rq0_v1_fb_1/results.parquet"))
    ap.add_argument("--records", default="objects_val.jsonl", help="relative to data_root (the run's records)")
    ap.add_argument("--images", nargs="+", default=["coco/val2017"])
    ap.add_argument("--corrector-train-run", required=True)
    ap.add_argument("--calib-run", required=True)
    ap.add_argument("--n-per-case", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/demos"))
    ap.add_argument("--select-only", action="store_true", help="print the selected objects and stop (CPU, no SAM 3)")
    args = ap.parse_args()
    set_seed(args.seed)

    cases = select_cases(pd.read_parquet(args.results), n_per_case=args.n_per_case, seed=args.seed)
    for c in cases:
        print(f"{c.key:18s} {c.obj_id:14s} {c.size_bin:7s} recorded {c.recorded}")
    if args.select_only:
        return

    records = list(read_records(rooted_path(args.paths, "data_root", args.records)))
    by_image = defaultdict(list)
    for r in records:
        by_image[r.image_id].append(r)

    images = [rooted_path(args.paths, "data_root", d) for d in args.images]
    load_image = load_coco_image(images)
    ns = SimpleNamespace(corrector_train_run=args.corrector_train_run, calib_run=args.calib_run, v0_train_run=None)
    policies, _ = load_policies(args.paths, ns, feedback=True)

    from promptcorrect.segmenters.sam3 import Sam3Segmenter  # GPU deps only past this point

    segmenter = Sam3Segmenter(image_dirs=images, track_presence=False)
    for image_id in sorted({c.image_id for c in cases}):
        targets = {c.obj_id for c in cases if c.image_id == image_id}
        res = replay_image(segmenter, policies["corrector_v1"], load_image(image_id), by_image[image_id], targets)
        for c in cases:
            if c.obj_id in res:
                c.replay = res[c.obj_id]
                rec, rep = c.recorded["s0"], c.replay["iou0"]
                print(f"{c.obj_id}: step-0 IoU recorded {rec:.3f} replayed {rep:.3f}")
    paths = render_cases(cases, args.out)
    write_manifest(cases, args.out / "cases.json", str(args.results))
    print("wrote", *paths, args.out / "cases.json", sep="\n  ")


if __name__ == "__main__":
    main()
