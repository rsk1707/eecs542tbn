"""RQ3 poster figure from the committed summary table (CPU, seconds). Owner: P1 (P3's run `rq3_lvis_gt_0`).

    python scripts/make_rq3_figure.py [--table results/rq3_lvis_gt_0/tables/harm_by_start_novelty.csv]
                                      [--out results/final/figures/rq3_lvis.png]
"""

import argparse
from pathlib import Path

import pandas as pd

from promptcorrect.viz.rq3_figure import rq3_figure


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, default=Path("results/rq3_lvis_gt_0/tables/harm_by_start_novelty.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/final/figures/rq3_lvis.png"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rq3_figure(pd.read_csv(args.table), args.out)
    print(f"wrote {args.out} from {args.table}")


if __name__ == "__main__":
    main()
