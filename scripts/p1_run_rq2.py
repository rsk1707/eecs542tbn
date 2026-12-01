"""RQ2 for ONE training variant in ONE Slurm job. Owner: P1.

samples (P2's mined failures, variant real | matched | mixed) -> train -> calibrate -> eval on perturbed demo boxes
(P5's scripts/p5_run_v1.py) -> v1 on real detector boxes (P3's scripts/run_rq0.py). A step whose output exists is
skipped, so a job that died can be resubmitted with the same command.

    export PC_ROOT=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/srikrish/eecs542tbn
    sbatch --account=eecs542f26s001_class --time=05:00:00 --mem=96G --job-name=rq2_real slurm/run_gpu.sbatch \
        scripts/p1_run_rq2.py --paths configs/paths/greatlakes_personal.yaml --variant real --suffix 0

Run ids: rq2_samples_<variant>_<s>, rq2<variant>_{train,calib,eval}_<s>, rq2<variant>_rq0_<s>. Outputs go to runs_root
of --paths (use a personal paths file: the shared scratch fileset is full). Quick check: --smoke.
"""

import argparse
import subprocess
import sys
import time

from promptcorrect.data.prepare import rooted_path

SHARED = "/scratch/eecs542f26s001_class_root/eecs542f26s001_class/srikrish/eecs542tbn"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--variant", required=True, choices=("real", "matched", "mixed"))
    ap.add_argument("--suffix", default="0")
    ap.add_argument("--shared-root", default=SHARED, help="shared eecs542tbn dir holding the P2 / P4 inputs (read-only)")
    ap.add_argument("--mining-run", default="runs/p2_real_dino_0", help="relative to --shared-root")
    ap.add_argument("--records", default="runs/p4_samples_synth_0/records.jsonl", help="relative to --shared-root")
    ap.add_argument("--smoke", action="store_true", help="tiny run: 20 images, 2 epochs, 10 eval images (nothing indexed)")
    args = ap.parse_args()

    v, s = args.variant, args.suffix
    samples = f"rq2_samples_{v}_{s}" + ("_smoke" if args.smoke else "")
    prefix = f"rq2{v}" + ("smoke" if args.smoke else "")
    smoke = args.smoke
    steps = [
        ("samples", rooted_path(args.paths, "runs_root", samples) / "manifest.json",
         ["scripts/p1_make_rq2_samples.py", "--run-id", samples, "--train-data", v,
          "--mining-run", f"{args.shared_root}/{args.mining_run}", "--records", f"{args.shared_root}/{args.records}",
          *(["--max-images", "20"] if smoke else [])]),
        ("v1", rooted_path(args.paths, "runs_root", f"{prefix}_eval_{s}") / "results.parquet",
         ["scripts/p5_run_v1.py", "--samples", samples, "--prefix", prefix, "--suffix", s,
          *(["--train-args", "--max-samples 3000 --epochs 2", "--calib-args", "--max-images 20",
             "--eval-args", "--max-images 10 --no-index"] if smoke else [])]),
        ("rq0", rooted_path(args.paths, "runs_root", f"{prefix}_rq0_{s}") / "results.parquet",
         ["scripts/run_rq0.py", "--run-id", f"{prefix}_rq0_{s}", "--methods", "oracle_clicks", "b3_unc_click",
          "--max-clicks", "1", "--corrector-train-run", f"{prefix}_train_{s}", "--calib-run", f"{prefix}_calib_{s}",
          *(["--max-images", "10"] if smoke else [])]),
    ]
    for name, done_file, cmd in steps:
        if done_file.exists():
            print(f"[rq2] {name}: {done_file} exists, skipping", flush=True)
            continue
        full = [sys.executable, *cmd, "--paths", args.paths]
        print(f"[rq2] {name}: {' '.join(full)}", flush=True)
        t0 = time.time()
        subprocess.run(full, check=True)
        print(f"[rq2] {name} done in {time.time() - t0:.0f}s", flush=True)
    print(f"[rq2] all done: {samples}, {prefix}_*_{s}", flush=True)


if __name__ == "__main__":
    main()
