"""Figures drawn at poster-column width, for the poster canvas (CPU, seconds). Owner: P1 (P3's tables).

    python scripts/make_poster_column_figures.py [--out results/final/figures/poster]

Writes gain_vs_harm.png, transfer.png (centre column, 10.2 in wide) and failure_bars.png (side column, 7.6 in wide), at the
printed text size. Uses the same tables and styles as `make_final_results.py`.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_final_results as mfr  # noqa: E402

from promptcorrect.viz import poster_column as pc  # noqa: E402
from promptcorrect.viz.rq0_poster import LABEL  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/final/figures/poster"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h = mfr.load(args.results, "harm_by_start")
    pc.gain_vs_harm(h, mfr.ROWS, list(mfr.RUNS), args.out / "gain_vs_harm.png")
    pc.transfer(h, mfr.RULES, mfr.SOURCE, args.out / "transfer.png")
    pc.transfer(h, mfr.RULES, mfr.SOURCE, args.out / "transfer_side.png", width=pc.SIDE_W, height=4.0, short=True)
    import pandas as pd

    pc.rq3(pd.read_csv(args.results / "rq3_lvis_gt_0" / "tables" / "harm_by_start_novelty.csv"), args.out / "rq3_side.png")
    pc.failure_bars(args.results / "demo_rq0_1" / "tables", args.out / "failure_bars.png", LABEL)
    for p in sorted(args.out.glob("*.png")):
        print("wrote", p)


if __name__ == "__main__":
    main()
