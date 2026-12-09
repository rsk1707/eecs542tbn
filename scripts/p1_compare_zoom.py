"""Compare the plain and zoom passes of `scripts/p1_run_zoom.py` (CPU, seconds). Owner: P1.

    python scripts/p1_compare_zoom.py --plain <runs_root>/zoom_probe_0_plain/results.parquet \
        --zoom <runs_root>/zoom_probe_0_zoom/results.parquet --out results/zoom_probe_0

Writes tables (`paired_final_iou.csv`, per-mode difficulty and corrector tables) under --out/tables. Copy the two
`results.parquet` files into `results/zoom_probe_0_{plain,zoom}/` (about 1.5 MB each) so the numbers can be rebuilt.
"""

import argparse
from pathlib import Path

import pandas as pd

from promptcorrect.viz.zoom_compare import run_compare


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plain", type=Path, required=True)
    ap.add_argument("--zoom", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="coco_val")
    args = ap.parse_args()
    tables = run_compare(pd.read_parquet(args.plain), pd.read_parquet(args.zoom), args.out, args.label)
    p = tables["paired_final_iou"]
    cols = ["source", "method", "size", "n", "iou_plain", "iou_zoom", "iou_diff", "iou_diff_lo", "iou_diff_hi"]
    print(p[(p["size"] != "all") & (p["shape"] == "all")][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
