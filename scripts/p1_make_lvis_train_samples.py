"""Corrector training samples from LVIS-train, seen categories only (poster follow-up 4). Owner: P1.

Same sample format, perturbations, crop settings and generator as P4's `scripts/p4_make_samples.py` (so P5's training and
calibration scripts take it unchanged); only the object pool differs: seen-category objects of leakage-safe LVIS-train
images (promptcorrect/data/lvis_train.py). Two stages, one run id:

    # 1. CPU (about 10 min, no GPU): choose images, build records, check leakage, print the inventory
    sbatch --account=eecs542f26s001_class --mem=32G --time=01:00:00 --job-name=lvis_recs slurm/run_cpu.sbatch \
        scripts/p1_make_lvis_train_samples.py --paths configs/paths/greatlakes_personal.yaml --run-id lvis_samples_0 --records-only
    # 2. GPU: SAM 3 states for every object x (clean box + 2 perturbed boxes); reuses the records of stage 1
    sbatch --account=eecs542f26s001_class --time=04:00:00 --mem=64G --job-name=lvis_samples slurm/run_gpu.sbatch \
        scripts/p1_make_lvis_train_samples.py --paths configs/paths/greatlakes_personal.yaml --run-id lvis_samples_0

Then train / calibrate / evaluate with P5's one-job script (new prefix, so nothing of v1 is overwritten):
    sbatch ... scripts/p5_run_v1.py --paths configs/paths/greatlakes_personal.yaml --prefix lvis1 --suffix 0 \
        --samples lvis_samples_0
Smoke test: add `--max-images 20` to stage 2 with another run id.
"""

import argparse
import json

from promptcorrect.config import RunConfig, resolve_git_commit, save_run_config, set_seed
from promptcorrect.corrector.samples import generate_samples, load_coco_image
from promptcorrect.data.lvis_train import build_lvis_train_records
from promptcorrect.data.prepare import file_sha256, rooted_path
from promptcorrect.data.records import read_records, write_records
from promptcorrect.perturb.box import TRAIN_RANGES, TYPES
from promptcorrect.perturb.training import SeverityMeta, make_prompt_fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--records-only", action="store_true", help="stage 1 only (CPU)")
    ap.add_argument("--review", default="p2_lvis_review_20261202.json", help="bound category review, relative to data_root")
    ap.add_argument("--lvis-train", default="lvis/lvis_v1_train.json", help="relative to data_root")
    ap.add_argument("--lvis-val", default="lvis/lvis_v1_val.json", help="relative to data_root")
    ap.add_argument("--coco-val", default="coco/annotations/instances_val2017.json", help="relative to data_root")
    ap.add_argument("--images", default="coco/train2017", help="relative to data_root")
    ap.add_argument("--n-images", type=int, default=4000)
    ap.add_argument("--n-perturbed", type=int, default=2)
    ap.add_argument("--types", nargs="+", default=list(TYPES), choices=TYPES)
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--context", type=float, default=0.5)
    ap.add_argument("--max-objects-per-image", type=int, default=8)
    ap.add_argument("--max-images", type=int, help="process only the first N chosen images (quick test)")
    ap.add_argument("--backend", default="sam3", choices=("sam3", "zoom"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = rooted_path(args.paths, "runs_root", args.run_id)
    if (out_dir / "meta.jsonl").exists():
        raise FileExistsError(f"{out_dir}/meta.jsonl exists; choose a new --run-id")
    set_seed(args.seed)
    files = {k: rooted_path(args.paths, "data_root", getattr(args, k))
             for k in ("review", "lvis_train", "lvis_val", "coco_val")}
    rec_file, rec_manifest = out_dir / "records.jsonl", out_dir / "records_manifest.json"

    if rec_manifest.exists():  # stage 1 already done: reuse it exactly
        records = list(read_records(rec_file))
        info = json.loads(rec_manifest.read_text())
        print(f"[lvis-samples] reusing {len(records)} records from {rec_file}", flush=True)
    else:
        print("[lvis-samples] loading annotations ...", flush=True)
        load = lambda p: json.loads(p.read_text(encoding="utf-8"))
        lvis_train, lvis_val, coco_val, review = (load(files[k]) for k in ("lvis_train", "lvis_val", "coco_val", "review"))
        records, info = build_lvis_train_records(
            lvis_train, review, coco_val["categories"], (im["id"] for im in lvis_val["images"]),
            (im["id"] for im in coco_val["images"]), args.n_images, seed=args.seed)
        del lvis_train, lvis_val, coco_val
        out_dir.mkdir(parents=True, exist_ok=True)
        write_records(records, rec_file)
        info = {**info, "inputs": {k: file_sha256(p) for k, p in files.items()},
                "image_ids": sorted({r.image_id for r in records}),
                "checks": "no LVIS-val image, no COCO-val image, only seen-category objects (re-checked on the final records)"}
        rec_manifest.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "image_ids"}, indent=2), flush=True)
    if args.records_only:
        return

    from promptcorrect.segmenters.zoom import build_sam3_backend

    prompt_fn = make_prompt_fn("synthetic", seed=args.seed, n_perturbed=args.n_perturbed, include_clean=True,
                               types=tuple(args.types))
    images = rooted_path(args.paths, "data_root", args.images)
    segmenter = build_sam3_backend(args.backend, [images])
    stats = generate_samples(
        segmenter, records, load_coco_image([images]), out_dir, crop_size=args.crop_size, context=args.context,
        max_objects_per_image=args.max_objects_per_image, seed=args.seed, max_images=args.max_images,
        prompt_fn=prompt_fn, extra_meta=SeverityMeta())

    commit = resolve_git_commit()
    save_run_config(RunConfig(run_id=args.run_id, git_commit=commit, seed=args.seed, backend=args.backend,
                              train_data="synthetic", perturbations=list(args.types), max_steps=0,
                              splits_file="none (see manifest)"), out_dir)
    manifest = {**stats, "n_objects": len(records), "split": {k: v for k, v in info.items() if k != "image_ids"},
                "image_ids": info["image_ids"], "git_commit": commit, "segmenter_backend": args.backend, "train_data": "synthetic",
                "pool": "LVIS-train, seen categories only", "prompts_per_object": {
                    "clean": True, "n_perturbed": args.n_perturbed, "types": args.types,
                    "level_ranges": {t: TRAIN_RANGES[t] for t in args.types},
                    "rng": "object_rng(seed, obj_id, 'train'): independent of image order"},
                "notes": "SAM 3 hole filling off; crop window and box channel built from the prompt box; neighbours "
                         "for the severity columns are the retained seen-category objects only"}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "image_ids"}, indent=2))


if __name__ == "__main__":
    main()
