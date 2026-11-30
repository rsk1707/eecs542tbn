"""Generate a complete offline LVIS semantic proposal (nltk + local WordNet)."""

import argparse
import json

from promptcorrect.data.category_review import write_semantic_proposal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvis-categories", required=True, help="JSON catalog or LVIS annotations")
    parser.add_argument("--coco-synsets", required=True)
    parser.add_argument("--wordnet-dir", required=True, help="extracted WordNet corpus directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--overrides", help="versioned semantic corrections to taxonomy candidates")
    args = parser.parse_args()
    print(json.dumps(write_semantic_proposal(args.lvis_categories, args.coco_synsets,
                                           args.wordnet_dir, args.output, overrides_file=args.overrides), indent=2))


if __name__ == "__main__":
    main()
