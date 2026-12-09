"""Size-wise analysis of the committed results (CPU, about a minute). Owner: P1.

    python scripts/p1_size_analysis.py [--results results] [--out results/size_analysis]

Reads `results/{rq0_v1_fb_1,rq3_lvis_gt_0,rq2{real,matched,mixed}_rq0_0,demo_rq0_1}` and writes tables (with image-clustered
bootstrap CIs) and figures. Needs no GPU and no data.
"""

import argparse
from pathlib import Path

from promptcorrect.viz.size_analysis import run_all
from promptcorrect.viz.size_figures import make_figures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/size_analysis"))
    args = ap.parse_args()
    tables = run_all(args.results, args.out)
    for p in make_figures(tables, args.out / "figures"):
        print("wrote", p)
    for k in tables:
        print("wrote", args.out / "tables" / f"{k}.csv")


if __name__ == "__main__":
    main()
