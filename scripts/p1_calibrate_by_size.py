"""Per-size-bin click thresholds from an existing calibration run (CPU, seconds). Owner: P1. Poster follow-up 3.

    python scripts/p1_calibrate_by_size.py --paths configs/paths/greatlakes_personal.yaml --calib-run p5v1_calib_0

Reads `calib_rows.parquet` of P5's calibration run (held-out TRAINING images only) and the samples run's `meta.jsonl`,
chooses (error threshold, tau) separately for small / medium / large prompt boxes under the same harm limit, and writes
`calibration_by_size.json` and `by_size_summary.csv` into a NEW run directory `--out-run` (default
`<calib-run>_by_size`; the shared calibration run is only read, never modified). See promptcorrect/corrector/size_aware.py.
"""

import argparse
import json

import pandas as pd

from promptcorrect.corrector.calibrate import threshold_curve
from promptcorrect.corrector.size_aware import BINS, choose_by_size
from promptcorrect.data.prepare import rooted_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--calib-run", required=True)
    ap.add_argument("--out-run", help="default: <calib-run>_by_size")
    ap.add_argument("--max-harm", type=float, default=0.05)
    ap.add_argument("--good-iou", type=float, default=0.75)
    ap.add_argument("--min-good", type=int, default=150)
    args = ap.parse_args()

    calib_dir = rooted_path(args.paths, "runs_root", args.calib_run)
    out_dir = rooted_path(args.paths, "runs_root", args.out_run or f"{args.calib_run}_by_size")
    out_file = out_dir / "calibration_by_size.json"
    if out_file.exists():
        print(f"[by-size] {out_file} exists, nothing to do")
        return
    manifest = json.loads((calib_dir / "manifest.json").read_text())
    metas = [json.loads(l) for l in rooted_path(args.paths, "runs_root", manifest["samples_run"])
             .joinpath("meta.jsonl").read_text().splitlines() if l.strip()]
    calib = pd.read_parquet(calib_dir / "calib_rows.parquet")
    fallback = json.loads((calib_dir / "calibration.json").read_text())
    table = choose_by_size(calib, metas, max_harm=args.max_harm, good_iou=args.good_iou, min_good=args.min_good,
                           fallback=fallback)
    table["calib_run"], table["samples_run"] = args.calib_run, manifest["samples_run"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(table, indent=2) + "\n")
    rows = []
    for name in ("feedback", "nofeedback"):
        for b in BINS:
            t = table[name][b]
            rows.append({"feedback": name == "feedback", "size": b, **{k: t.get(k) for k in (
                "err_threshold", "tau", "fallback", "n_good", "n_fail", "clicked_pct", "delta_all", "delta_fail",
                "delta_good", "harm_good_pct", "clicked_fail_pct", "clicked_good_pct")}})
    summary = pd.DataFrame(rows)
    summary.round(4).to_csv(out_dir / "by_size_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
