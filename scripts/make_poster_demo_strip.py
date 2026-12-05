"""Poster demo strip from the per-case demo images (CPU, seconds). Owner: P1.

    python scripts/make_poster_demo_strip.py [--demos results/demos] [--out results/final/figures/poster/demo_strip.png]
                                             [--picks v1_helps:1 v1_abstains:1]

Cuts the four photo panels out of each `<case>_<k>.png` written by `scripts/p1_make_demos.py` and recomposes the rows at the
width of the poster's centre column with 14 pt titles (IoUs from `cases.json`). Run `p1_make_demos.py` first (GPU).
"""

import argparse
from pathlib import Path

from promptcorrect.viz.poster_demo import compose


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", type=Path, default=Path("results/demos"))
    ap.add_argument("--out", type=Path, default=Path("results/final/figures/poster/demo_strip.png"))
    ap.add_argument("--picks", nargs="+", default=["v1_helps:1", "v1_abstains:1"], help="case:k pairs, one row each")
    ap.add_argument("--width-in", type=float, default=10.2)
    args = ap.parse_args()
    picks = [(p.rsplit(":", 1)[0], int(p.rsplit(":", 1)[1])) for p in args.picks]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    compose(args.demos, picks, args.out, args.width_in)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
