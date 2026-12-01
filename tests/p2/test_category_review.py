from copy import deepcopy
import json
from pathlib import Path

import pytest

from promptcorrect.data.category_review import bind_category_review, catalog_sha256, semantic_proposal
from test_lvis import lvis_fixture, reviewed_fixture
from test_prepare_rq3 import inputs


class Synset:
    def __init__(self, name, parents=()):
        self.label, self.parents = name, parents

    def name(self):
        return self.label

    def hypernyms(self):
        return list(self.parents)

    def instance_hypernyms(self):
        return []

    def closure(self, relation):
        visited = set()
        todo = relation(self)
        while todo:
            node = todo.pop()
            if node not in visited:
                visited.add(node)
                yield node
                todo.extend(relation(node))


def test_taxonomy_proposal_catches_subclasses_and_superclasses_without_claiming_review():
    animal = Synset("animal.n.01")
    dog = Synset("dog.n.01", [animal])
    bulldog = Synset("bulldog.n.01", [dog])
    spoon = Synset("spoon.n.01")
    synsets = {s.name(): s for s in [animal, dog, bulldog, spoon]}
    wordnet = type("WordNet", (), {"synset": lambda self, name: synsets[name]})()
    categories = [{"id": i, "name": s.name(), "synset": s.name()}
                  for i, s in enumerate([dog, bulldog, animal, spoon], 1)]
    proposal = semantic_proposal([{"id": 18, "name": "dog"}], categories,
                                 {"dog": {"coco_cat_id": 18, "synset": "dog.n.01"}}, wordnet)
    rows = proposal["categories"]
    assert [r["novelty"] for r in rows] == ["seen", "seen", "seen", "unseen"]
    assert [r["evidence"][0]["relation"] for r in rows[:3]] == ["exact", "lvis_subclass", "lvis_superclass"]
    assert all(r["reviewed"] is False for r in rows)
    categories[0]["synset"] = "missing.n.01"
    with pytest.raises(KeyError):
        semantic_proposal([{"id": 18, "name": "dog"}], categories,
                          {"dog": {"coco_cat_id": 18, "synset": "dog.n.01"}}, wordnet)


def test_bind_requires_actual_review_and_records_annotation_hashes(tmp_path):
    paths = inputs(tmp_path)
    proposal = reviewed_fixture()
    proposal["lvis_catalog_sha256"] = catalog_sha256(lvis_fixture()["categories"])
    file = tmp_path / "proposal.json"
    file.write_text(json.dumps(proposal))
    with pytest.raises(ValueError, match="agreement"):
        bind_category_review(file, paths[1], paths[2], tmp_path / "bound.json")
    proposal["team_review"] = {"p3": "Fixture approval reference", "p5": "Fixture approval reference"}
    proposal["categories"][0]["reviewed"] = False
    file.write_text(json.dumps(proposal))
    with pytest.raises(ValueError, match="reviewed"):
        bind_category_review(file, paths[1], paths[2], tmp_path / "bound.json")
    proposal["categories"][0]["reviewed"] = True
    file.write_text(json.dumps(proposal))
    result = bind_category_review(file, paths[1], paths[2], tmp_path / "bound.json")
    assert result["review_complete"] is True
    assert json.loads((tmp_path / "bound.json").read_text())["status"] == "reviewed"
    changed = deepcopy(lvis_fixture()["categories"])
    changed[0]["name"] = "stale"
    assert catalog_sha256(changed) != proposal["lvis_catalog_sha256"]


def test_committed_proposal_covers_v1_catalog_and_flags_known_overlap():
    proposal = json.loads(Path("data/lvis_category_proposal.json").read_text())
    rows = {r["name"]: r for r in proposal["categories"]}
    assert len(rows) == len(proposal["categories"]) == 1203
    assert all(r["reviewed"] is False for r in rows.values())
    assert rows["bulldog"]["coco_category_ids"] == [18]
    assert rows["dog"]["novelty"] == "seen"
    assert rows["spoon"]["coco_category_ids"] == [50]
    assert rows["soccer_ball"]["coco_category_ids"] == [37]
    assert rows["cougar"]["novelty"] == "unseen"
    assert rows["pancake"]["novelty"] == "unseen"
    catalog = [{"id": r["lvis_category_id"], "name": r["name"], "synset": r["synset"]}
               for r in rows.values()]
    assert catalog_sha256(catalog) == proposal["lvis_catalog_sha256"]
