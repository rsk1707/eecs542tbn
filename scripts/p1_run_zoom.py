"""Zoom probe (poster follow-up 2, GPU): the same objects, prompts and methods with plain SAM 3 and with zoom-in re-prompting. Owner: P1.

One job, one SAM 3 model, two passes over the same objects (`<run-id>_plain`, `<run-id>_zoom`), so step-0 masks, methods
and thresholds are the only things that differ. Methods: one ideal click, the uncertainty-click rule and, if given, corrector v1
(trained on plain states, with logit feedback) -- i.e. "zoom without retraining". Compare with
`scripts/p1_compare_zoom.py` (CPU) afterwards.

    export PC_ROOT=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/srikrish/eecs542tbn
    sbatch --account=eecs542f26s001_class --time=03:00:00 --job-name=zoom_probe slurm/run_gpu.sbatch \
        scripts/p1_run_zoom.py --paths configs/paths/greatlakes_personal.yaml --run-id zoom_probe_0 \
        --corrector-train-run p5v1_train_0 --calib-run p5v1_calib_0

Quick check first: add `--max-images 20` and another run id. `--modes zoom` skips the plain pass (then compare with a
plain run from the same code commit, not with `rq0_v1_fb_1`: step-0 masks differ a little between runs).
Zoom settings: `--context` (window side = longest box side x (1 + 2 context)), `--min-side` pixels, `--min-zoom`.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from promptcorrect.config import RunConfig, resolve_git_commit, save_run_config, set_seed
from promptcorrect.data.prepare import file_sha256, rooted_path
from promptcorrect.data.records import read_records
from promptcorrect.eval.results import RESULTS_FILE, to_frame, write_results
from promptcorrect.eval.rq0 import BASELINES, DETECTION_FILE, SOURCES, load_detections, run_rq0

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_rq0 import load_policies, summary  # noqa: E402  (P3's script; reused as is)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--run-id", required=True, help="prefix; writes <run-id>_plain and <run-id>_zoom")
    ap.add_argument("--modes", nargs="+", default=["plain", "zoom"], choices=("plain", "zoom"))
    ap.add_argument("--records", default="objects_val.jsonl", help="relative to data_root")
    ap.add_argument("--annotations", default="coco/annotations/instances_val2017.json", help="relative to data_root")
    ap.add_argument("--images", nargs="+", default=["coco/val2017"], help="relative to data_root")
    ap.add_argument("--detections", default="detections/{}/val.jsonl", help="relative to cache_root; {} = detector")
    ap.add_argument("--sources", nargs="+", default=["gt", "grounding_dino", "sam3_text"], choices=SOURCES)
    ap.add_argument("--methods", nargs="+", default=["oracle_clicks", "b3_unc_click"], choices=("oracle_clicks",) + BASELINES)
    ap.add_argument("--max-clicks", type=int, default=1)
    ap.add_argument("--no-prev-mask", action="store_true")
    ap.add_argument("--corrector-train-run")
    ap.add_argument("--calib-run")
    ap.add_argument("--size-calib", help="by-size calibration run (<calib-run>_by_size): adds corrector_v2 (v1 weights, "
                                         "per-size thresholds); needs --corrector-train-run")
    ap.add_argument("--context", type=float, default=0.5)
    ap.add_argument("--min-side", type=int, default=128)
    ap.add_argument("--min-zoom", type=float, default=1.25)
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.corrector_train_run and not args.calib_run:
        ap.error("--corrector-train-run needs --calib-run")
    if args.size_calib and not args.corrector_train_run:
        ap.error("--size-calib needs --corrector-train-run")
    ids = {m: f"{args.run_id}_{m}" for m in args.modes}
    for rid in ids.values():  # fail before the GPU work
        if (rooted_path(args.paths, "runs_root", rid) / RESULTS_FILE).exists():
            raise FileExistsError(f"{rid} exists; choose a new --run-id")
    set_seed(args.seed)

    records_file = rooted_path(args.paths, "data_root", args.records)
    ann_file = rooted_path(args.paths, "data_root", args.annotations)
    det_files = {name: rooted_path(args.paths, "cache_root", args.detections.format(name))
                 for name in {DETECTION_FILE[s] for s in args.sources if s != "gt"}}
    records = list(read_records(records_file))
    annotations = json.loads(ann_file.read_text(encoding="utf-8"))
    detections = {name: load_detections(f) for name, f in det_files.items()}

    from promptcorrect.corrector.samples import load_coco_image
    from promptcorrect.segmenters.sam3 import Sam3Segmenter
    from promptcorrect.segmenters.zoom import ZoomSegmenter

    images = [rooted_path(args.paths, "data_root", d) for d in args.images]
    ns = SimpleNamespace(corrector_train_run=args.corrector_train_run, calib_run=args.calib_run, v0_train_run=None)
    policies, corrector_info = load_policies(args.paths, ns, feedback=not args.no_prev_mask)
    if args.size_calib:
        from promptcorrect.corrector.size_aware import add_size_policy

        corrector_info["corrector_v2"] = add_size_policy(
            policies, "corrector_v1", rooted_path(args.paths, "runs_root", args.size_calib) / "calibration_by_size.json",
            feedback=not args.no_prev_mask)
    inner = Sam3Segmenter(image_dirs=images, track_presence=False)

    for mode in args.modes:
        seg = inner if mode == "plain" else ZoomSegmenter(inner, context=args.context, min_side=args.min_side,
                                                          min_zoom=args.min_zoom)
        rid = ids[mode]
        out_dir = rooted_path(args.paths, "runs_root", rid)
        t0 = time.time()
        rows = run_rq0(seg, records, annotations, detections, run_id=rid, sources=tuple(args.sources),
                       methods=tuple(args.methods), max_clicks=args.max_clicks, use_prev_mask=not args.no_prev_mask,
                       max_images=args.max_images, seed=args.seed, policies=policies,
                       load_image=load_coco_image(images))
        seconds = time.time() - t0
        write_results(rows, out_dir)
        save_run_config(RunConfig(run_id=rid, git_commit=resolve_git_commit(), seed=args.seed, backend="sam3",
                                  max_steps=args.max_clicks), out_dir)
        df = to_frame(rows)
        manifest = {
            "mode": mode, "sources": args.sources, "methods": args.methods + list(policies), "correctors": corrector_info,
            "max_clicks": args.max_clicks, "use_prev_mask": not args.no_prev_mask, "max_images": args.max_images,
            "seconds": round(seconds, 1), "n_rows": len(df), "n_objects": int(df.obj_id.nunique()),
            "zoom": None if mode == "plain" else {
                "context": args.context, "min_side": args.min_side, "min_zoom": args.min_zoom,
                "n_encodes": seg.n_encodes, "n_zoomed_prompts": seg.n_zoomed, "n_unzoomed_prompts": seg.n_plain},
            "inputs": {"records_sha256": file_sha256(records_file), "annotations_sha256": file_sha256(ann_file),
                       **{f"{n}_sha256": file_sha256(f) for n, f in det_files.items()}},
            "notes": "zoom wrapper returns full-resolution logits for zoomed prompts; SAM 3 hole filling off; "
                     "corrector trained on plain (unzoomed) states unless the train run says otherwise",
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"== {rid} ==")
        print(summary(df))
        print(json.dumps(manifest["zoom"] or {"mode": mode, "seconds": manifest["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
