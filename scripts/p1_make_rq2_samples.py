"""RQ2 training samples from P2's mined real failures (GPU). Owner: P1 (uses P4's variants, P2's hook, P5's generator).

    sbatch --account=eecs542f26s001_class --time=01:00:00 --mem=64G --job-name=rq2_samples slurm/run_gpu.sbatch \
        scripts/p1_make_rq2_samples.py --paths configs/paths/greatlakes_personal.yaml --train-data real \
        --run-id rq2_samples_real_0

--train-data real | matched | mixed (see promptcorrect/perturb/training.py). The object pool is P4's record file of
the synthetic samples (all 16,693 objects, no per-image cap, so every mined failure is kept); every object gets its
clean GT box and each mined object gets the extra prompts of the variant. Inputs are read from explicit paths
(shared scratch, read-only); the output goes to `runs_root` of --paths, so a personal paths file keeps the new
files out of the full shared fileset.
"""

import argparse
import json
from pathlib import Path

from promptcorrect.config import RunConfig, resolve_git_commit, save_run_config, set_seed
from promptcorrect.corrector.samples import generate_samples, load_coco_image
from promptcorrect.data.prepare import file_sha256, rooted_path
from promptcorrect.data.real_prompts import RealFailurePrompts
from promptcorrect.data.records import read_records, write_records
from promptcorrect.perturb.box import TRAIN_RANGES, TYPES
from promptcorrect.perturb.training import VariantMeta, make_prompt_fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--train-data", required=True, choices=("real", "matched", "mixed"))
    ap.add_argument("--mining-run", required=True, help="P2 mining run directory (absolute), e.g. $PC_ROOT/runs/p2_real_dino_0")
    ap.add_argument("--records", required=True, help="record file the mining ran on (absolute), e.g. $PC_ROOT/runs/p4_samples_synth_0/records.jsonl")
    ap.add_argument("--n-perturbed", type=int, default=1, help="synthetic boxes per mined object (matched / mixed)")
    ap.add_argument("--types", nargs="+", default=list(TYPES), choices=TYPES)
    ap.add_argument("--images", default="coco/train2017", help="relative to data_root")
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--context", type=float, default=0.5)
    ap.add_argument("--max-images", type=int, help="process only the first N images (quick test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = rooted_path(args.paths, "runs_root", args.run_id)
    if (out_dir / "meta.jsonl").exists():
        raise FileExistsError(f"{out_dir}/meta.jsonl exists; choose a new --run-id")
    set_seed(args.seed)

    real = RealFailurePrompts(args.mining_run, args.records)  # checks the record and failure hashes
    records = list(read_records(args.records))
    missing = set(real.failures) - {r.obj_id for r in records}
    if missing:
        raise ValueError(f"{len(missing)} mined failures are not in {args.records}")
    prompt_fn = make_prompt_fn(args.train_data, real=real, seed=args.seed, n_perturbed=args.n_perturbed,
                               types=tuple(args.types))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_records(records, out_dir / "records.jsonl")
    print(f"[rq2] {args.train_data}: {len(records)} objects, {len(real.failures)} mined failures", flush=True)

    from promptcorrect.segmenters.sam3 import Sam3Segmenter

    images = rooted_path(args.paths, "data_root", args.images)
    segmenter = Sam3Segmenter(image_dirs=[images], track_presence=False)
    stats = generate_samples(
        segmenter, records, load_coco_image([images]), out_dir, crop_size=args.crop_size, context=args.context,
        max_objects_per_image=None, seed=args.seed, max_images=args.max_images,
        prompt_fn=prompt_fn, extra_meta=VariantMeta(real))

    commit = resolve_git_commit()
    save_run_config(RunConfig(run_id=args.run_id, git_commit=commit, seed=args.seed, backend="sam3",
                              train_data=args.train_data, perturbations=list(args.types), max_steps=0,
                              splits_file="none (see manifest)"), out_dir)
    manifest = {**stats, "n_objects": len(records), "n_mined_failures": len(real.failures), "git_commit": commit,
                "train_data": args.train_data, "mining_run": real.manifest["run_id"],
                "mining_manifest_sha256": real.manifest_sha256,
                "prompts_per_object": {"clean": True, "real": args.train_data in ("real", "mixed"),
                                       "n_perturbed": args.n_perturbed if args.train_data != "real" else 0,
                                       "types": args.types, "level_ranges": {t: TRAIN_RANGES[t] for t in args.types}},
                "inputs": {"records_sha256": file_sha256(args.records), "mining_run": str(Path(args.mining_run))},
                "notes": "SAM 3 hole filling off; same object pool and clean boxes for real / matched / mixed; "
                         "crop window and box channel built from the prompt box"}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
