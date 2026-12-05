"""Poster-sized RQ0 figures from the committed tables of `demo_rq0_1` (CPU, seconds). Owner: P1 (P3's run).

    python scripts/make_rq0_poster_figures.py [--tables results/demo_rq0_1/tables] [--out results/final/figures]
"""

import argparse
from pathlib import Path

from promptcorrect.viz.rq0_poster import make_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=Path("results/demo_rq0_1/tables"))
    ap.add_argument("--out", type=Path, default=Path("results/final/figures"))
    args = ap.parse_args()
    for p in make_all(args.tables, args.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
