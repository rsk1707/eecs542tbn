"""Offline semantic category proposals and binding to production annotations.

WordNet provides candidates for review. It cannot establish team agreement or
prove that unmatched categories have never appeared in corrector training.
"""

import hashlib
import json
from pathlib import Path

from .io import new_text_file
from .lvis import draft_category_review, validate_category_review
from .prepare import file_sha256


def catalog_sha256(categories: list[dict]) -> str:
    """Bind only category identity so the proposal survives annotation packaging."""
    catalog = [{k: c[k] for k in ("id", "name", "synset")} for c in sorted(categories, key=lambda c: c["id"])]
    return hashlib.sha256(json.dumps(catalog, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def semantic_proposal(coco_categories: list[dict], lvis_categories: list[dict],
                      coco_synsets: dict, wordnet) -> dict:
    """Propose conservative exclusion of exact, narrower and broader overlaps.

    `wordnet` is an offline WordNetCorpusReader (or an equivalent test double).
    The rows always remain unreviewed. A reader may return None for custom
    dataset synsets missing from WordNet; non-exact missing LVIS entries stay
    undecided. Unexpected lookup failures propagate.
    """
    proposal = draft_category_review(coco_categories, lvis_categories, coco_synsets)
    coco = {v["coco_cat_id"]: wordnet.synset(v["synset"]) for v in coco_synsets.values()}

    def ancestors(synset):
        return {n.name() for n in synset.closure(lambda s: s.hypernyms() + s.instance_hypernyms())}

    coco_ancestors = {ident: ancestors(synset) if synset is not None else set()
                      for ident, synset in coco.items()}
    coco_names = {v["coco_cat_id"]: v["synset"] for v in coco_synsets.values()}
    for row in proposal["categories"]:
        synset = wordnet.synset(row["synset"])
        parent_names = ancestors(synset) if synset is not None else set()
        evidence = []
        for ident, reference in sorted(coco.items()):
            if row["synset"] == coco_names[ident]:
                relation = "exact"
            elif reference is not None and reference.name() in parent_names:
                relation = "lvis_subclass"
            elif synset is not None and synset.name() in coco_ancestors[ident]:
                relation = "lvis_superclass"
            else:
                continue
            evidence.append({"coco_category_id": ident, "coco_synset": coco_names[ident], "relation": relation})
        row.update(coco_category_ids=[e["coco_category_id"] for e in evidence],
                   novelty="seen" if evidence else "unseen" if synset is not None else None, evidence=evidence,
                   review_notes=("Proposed taxonomy overlap; semantic review pending" if evidence else
                                 "No taxonomy overlap found; semantic review pending"))
    proposal.update(status="proposed; P3/P5 agreement pending", lvis_catalog_sha256=catalog_sha256(lvis_categories),
                    policy="exclude exact and ancestor/descendant COCO synset overlap; manually review all other overlap")
    proposal["coco_synsets_missing_from_wordnet"] = [coco_names[i] for i, s in coco.items() if s is None]
    return proposal


def bind_category_review(proposal_file: str | Path, coco_file: str | Path,
                         lvis_file: str | Path, output: str | Path) -> dict:
    """Bind an already reviewed proposal to actual official annotation files.

    This deliberately does NOT mark any row reviewed. Approval/semantic review
    must be recorded in the proposal before this command can publish a review.
    """
    proposal = json.loads(Path(proposal_file).read_text(encoding="utf-8"))
    coco = json.loads(Path(coco_file).read_text(encoding="utf-8"))
    lvis = json.loads(Path(lvis_file).read_text(encoding="utf-8"))
    if proposal["lvis_catalog_sha256"] != catalog_sha256(lvis["categories"]):
        raise ValueError("Proposal category catalog differs from LVIS annotations")
    validate_category_review(proposal, coco["categories"], lvis["categories"])
    if not proposal.get("team_review", {}).get("p3") or not proposal.get("team_review", {}).get("p5"):
        raise ValueError("Record P3 and P5 category-policy agreement in team_review before production use")
    proposal["sources_sha256"] = {"coco": file_sha256(coco_file), "lvis": file_sha256(lvis_file),
                                   "proposal": file_sha256(proposal_file)}
    proposal["status"] = "reviewed"
    with new_text_file(output) as stream:
        json.dump(proposal, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return {"n_categories": len(proposal["categories"]), "review_complete": True}


def write_semantic_proposal(lvis_categories_file: str | Path, coco_synsets_file: str | Path,
                            wordnet_dir: str | Path, output: str | Path, *,
                            overrides_file: str | Path | None = None) -> dict:
    """Generate an offline review artifact; nltk is only needed for this step."""
    from nltk.corpus.reader import WordNetCorpusReader
    from nltk.corpus.reader.wordnet import WordNetError
    from nltk import data as nltk_data

    lvis = json.loads(Path(lvis_categories_file).read_text(encoding="utf-8"))
    categories = lvis["categories"] if isinstance(lvis, dict) else lvis
    synsets = json.loads(Path(coco_synsets_file).read_text(encoding="utf-8"))
    coco = [{"id": v["coco_cat_id"], "name": k} for k, v in synsets.items()]
    corpus_dir = str(Path(wordnet_dir).resolve())
    nltk_data.path.append(corpus_dir)
    if Path(corpus_dir).parent.name == "corpora":
        nltk_data.path.append(str(Path(corpus_dir).parent.parent))
    wordnet = WordNetCorpusReader(corpus_dir, None)
    class OptionalSynsets:
        def synset(self, name):
            try:
                return wordnet.synset(name)
            except WordNetError:
                return None

    proposal = semantic_proposal(coco, categories, synsets, OptionalSynsets())
    if overrides_file is not None:
        overrides = json.loads(Path(overrides_file).read_text(encoding="utf-8"))["categories"]
        by_id = {r["lvis_category_id"]: r for r in proposal["categories"]}
        if len({r["id"] for r in overrides}) != len(overrides):
            raise ValueError("Duplicate category overrides")
        for override in overrides:
            matches = override["coco_category_ids"]
            if set(matches) - {c["id"] for c in coco}:
                raise ValueError("Unknown COCO ID in category override")
            row = by_id[override["id"]]
            row.update(coco_category_ids=matches, novelty="seen" if matches else "unseen",
                       review_notes=override["reason"] + " P3/P5 review pending.",
                       taxonomy_candidate_ids=[e["coco_category_id"] for e in row["evidence"]])
        proposal["overrides_sha256"] = file_sha256(overrides_file)
    proposal["sources"] = {
        "coco_synsets_url": "https://github.com/lvis-dataset/lvis-api/blob/master/data/coco_to_synset.json",
        "lvis_categories_url": "https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/lvis_v1_categories.py",
        "wordnet_url": "https://wordnet.princeton.edu/", "wordnet_version": wordnet.get_version(),
        "coco_synsets_sha256": file_sha256(coco_synsets_file),
        "lvis_categories_sha256": file_sha256(lvis_categories_file),
        "wordnet_data_noun_sha256": file_sha256(Path(wordnet_dir) / "data.noun"),
    }
    with new_text_file(output) as stream:
        stream.write("{\n")
        for key, value in proposal.items():
            if key != "categories":
                stream.write(f"  {json.dumps(key)}: {json.dumps(value, sort_keys=True)},\n")
        stream.write('  "categories": [\n')
        for i, row in enumerate(proposal["categories"]):
            stream.write("    " + json.dumps(row, sort_keys=True) + ("," if i < len(categories) - 1 else "") + "\n")
        stream.write("  ]\n}\n")
    return {"n_categories": len(categories),
            "n_proposed_seen": sum(r["novelty"] == "seen" for r in proposal["categories"]),
            "n_proposed_unseen": sum(r["novelty"] == "unseen" for r in proposal["categories"]),
            "review_complete": False}
