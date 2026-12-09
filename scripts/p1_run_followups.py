"""One-job pipeline for poster follow-ups 2 and 3 (GPU, resumable). Owner: P1.

    sbatch --account=eecs542f26s001_class --time=08:00:00 --mem=96G --job-name=followups slurm/run_gpu.sbatch \
        scripts/p1_run_followups.py --paths configs/paths/greatlakes_personal.yaml

Runs these stages in order, each skipped if its output already exists (so a failed or timed-out job is simply
resubmitted with the same command and continues):
  1 zoom_samples   P4's synthetic samples (same 3,000 COCO train images and prompts) made from zoomed SAM 3 states
  2 zoom_train     corrector v1 recipe on those samples                      -> zoom1_train_0
  3 zoom_calib     calibration with the zoom segmenter                       -> zoom1_calib_0
  4 by_size        per-size click thresholds for zoom1 and for plain v1 (CPU, from the calibration rows)
  5 zoom_eval      COCO val eval (clean + perturbed boxes), zoom backend, v1 and size-aware v2 -> zoom1_eval_size_0
               (a new id: the plain-thresholds-only run zoom1_eval_0 from `p5_run_v1.py --backend zoom` stays as it is)
  6 plain_size_eval  same eval, plain SAM 3, plain v1 weights with size-aware thresholds       -> size1_eval_plain_0
  7 real_plain     real detector boxes / SAM 3 text, plain SAM 3, v1 and v2   -> size1_real_0_plain
  8 real_zoom      same, zoom SAM 3 with the zoom-trained corrector (v1 and v2) -> zoom1_real_0_zoom
Nothing existing is overwritten (all run ids are new). `--only a b` runs just those stages.
"""

import argparse
import shlex
import subprocess
import sys
import time

from promptcorrect.data.prepare import rooted_path

STAGES = ("zoom_samples", "zoom_train", "zoom_calib", "by_size", "zoom_eval", "plain_size_eval", "real_plain",
          "real_zoom")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--only", nargs="+", choices=STAGES, help="run only these stages")
    ap.add_argument("--max-images", type=int, help="smoke test: limit every GPU stage (use with --suffix smoke)")
    ap.add_argument("--suffix", default="0", help="run-id suffix (samples: p1_samples_zoom_<suffix>, zoom1_*_<suffix>, ...)")
    args = ap.parse_args()
    P, s = args.paths, args.suffix
    rid = lambda name: f"{name}_{s}"  # noqa: E731
    run = lambda r, *p: rooted_path(P, "runs_root", r).joinpath(*p)  # noqa: E731
    lim = ["--max-images", str(args.max_images)] if args.max_images else []
    ep = ["--epochs", "2"] if args.max_images else []
    zs, zt, zc, ze = rid("p1_samples_zoom"), rid("zoom1_train"), rid("zoom1_calib"), rid("zoom1_eval_size")
    se, rp, rz = rid("size1_eval_plain"), rid("size1_real"), rid("zoom1_real")
    py = ["scripts/%s.py"]
    P1 = "p5v1_calib_0"  # frozen plain v1 calibration (read only)
    stages = {
        "zoom_samples": (run(zs, "manifest.json"), [py[0] % "p4_make_samples", "--run-id", zs, "--backend", "zoom", *lim]),
        "zoom_train": (run(zt, "manifest.json"), [py[0] % "p5_train_corrector", "--run-id", zt, "--samples", zs,
                                                  "--quality-head", "true", *ep]),
        "zoom_calib": (run(zc, "calibration.json"), [py[0] % "p5_calibrate_v1", "--run-id", zc, "--train-run", zt,
                                                      "--backend", "zoom", *lim]),
        "by_size": (None, None),
        "zoom_eval": (run(ze, "results.parquet"), [py[0] % "p5_eval_v1", "--run-id", ze, "--train-run", zt,
                                                   "--calib-run", zc, "--backend", "zoom", "--size-calib",
                                                   f"{zc}_by_size", "--no-index", *lim]),
        "plain_size_eval": (run(se, "results.parquet"), [py[0] % "p5_eval_v1", "--run-id", se, "--train-run",
                                                         "p5v1_train_0", "--calib-run", P1, "--backend", "sam3",
                                                         "--size-calib", f"{P1}_by_size", "--no-index", *lim]),
        "real_plain": (run(f"{rp}_plain", "results.parquet"), [py[0] % "p1_run_zoom", "--run-id", rp, "--modes", "plain",
                                                               "--corrector-train-run", "p5v1_train_0", "--calib-run", P1,
                                                               "--size-calib", f"{P1}_by_size", *lim]),
        "real_zoom": (run(f"{rz}_zoom", "results.parquet"), [py[0] % "p1_run_zoom", "--run-id", rz, "--modes", "zoom",
                                                             "--corrector-train-run", zt, "--calib-run", zc,
                                                             "--size-calib", f"{zc}_by_size", *lim]),
    }
    for name in args.only or STAGES:
        done, cmd = stages[name]
        t0 = time.time()
        if name == "by_size":
            for calib in (zc, P1):
                full = [sys.executable, "scripts/p1_calibrate_by_size.py", "--paths", P, "--calib-run", calib]
                print(f"[followups] {name}: {shlex.join(full)}", flush=True)
                subprocess.run(full, check=True)
            continue
        if done.exists():
            print(f"[followups] {name}: {done} exists, skipping", flush=True)
            continue
        if name == "zoom_samples" and run(zs, "meta.jsonl").exists():
            sys.exit(f"[followups] {zs} has meta.jsonl but no manifest.json (an interrupted run): delete that directory and resubmit")
        full = [sys.executable, *cmd, "--paths", P]
        print(f"[followups] {name}: {shlex.join(full)}", flush=True)
        subprocess.run(full, check=True)
        print(f"[followups] {name} done in {time.time() - t0:.0f}s", flush=True)
    print("[followups] all done", flush=True)


if __name__ == "__main__":
    main()
