# P2 reference: completed data and detector work

Owner: Shresth Tiwary (P2). Updated: 2026-12-05.

P2 supplies the object records, leakage-safe image splits, detector exports and
real training failures consumed by evaluation and corrector training. COCO
preparation and the Grounding DINO failure handoff are complete and verified.
P3/P5 approved the final LVIS mapping; **146,926 LVIS records** have passed
all-record verification. See [the LVIS production handoff](p2_lvis_production.md).

This document covers merged P2 work ([PR #1](https://github.com/rsk1707/eecs542tbn/pull/1),
[PR #8](https://github.com/rsk1707/eecs542tbn/pull/8)) and the completion work in
[PR #11](https://github.com/rsk1707/eecs542tbn/pull/11). See
[the production handoff](p2_completion.md) for batch commands, job IDs and timings.

## Where each teammate should start

| Consumer | Ready to use | Reference / next action |
|---|---|---|
| P1 — infrastructure | Existing shared data, checkpoints and venv were used successfully; completed P2 GPU jobs used 0.981389 allocated GPU-hours | [Job accounting](p2_completion.md#completed-job-accounting); no environment rebuild is needed |
| P3 — evaluation/report | Full COCO val records, detector provenance, step-0 ResultRows for every mining input object, committed shared summary tables; approved LVIS labels | Use the artifact table below and [LVIS handoff](p2_lvis_production.md); mining summaries describe a training pool |
| P4 — RQ2 variants | 4,869 failures with exact boxes, original masks, severity and detector provenance | Use `RealFailurePrompts` below for real/mixed/matched variants; match actual failure IDs and counts |
| P5 — training | A callable compatible with existing `generate_samples(prompt_fn=..., extra_meta=...)` hooks; approved LVIS labels | Preserve the held-out training-image split; use saved metadata to distinguish mining IoU from regenerated-state IoU. See [LVIS handoff](p2_lvis_production.md) for RQ3 inputs |

## Completed capabilities and code locations

| Capability | What it does | Implementation / entrypoint |
|---|---|---|
| COCO object records and geometry | Builds namespaced `coco:` records with original-image boxes, RLE masks, size bins, thinness and neighbors; reads/writes JSONL | [records.py](../src/promptcorrect/data/records.py), [geometry.py](../src/promptcorrect/data/geometry.py) |
| Reproducible demo and training splits | Fixes demo IDs and excludes every LVIS-val image before selecting COCO training images | [splits.py](../src/promptcorrect/data/splits.py), [prepare_p2_demo.py](../scripts/prepare_p2_demo.py); committed [demo split](../data/splits_demo.json) |
| Full-data preparation | Produces COCO train independently of category review; approved LVIS-only preparation reuses existing COCO data; combined RQ3 preparation and novelty-by-size inventories are also supported | [prepare_rq3.py](../src/promptcorrect/data/prepare_rq3.py), [prepare_p2_rq3.py](../scripts/prepare_p2_rq3.py): `prepare-train`, `prepare-lvis`, `draft-review`, `bind-review`, `prepare` |
| Grounding DINO adapter/export | Runs the frozen independent detector, queries each retained image/category once and writes original-image boxes/scores plus a completion manifest | [grounding_dino.py](../src/promptcorrect/detectors/grounding_dino.py), [export.py](../src/promptcorrect/detectors/export.py), [export_p2_detections.py](../scripts/export_p2_detections.py) |
| SAM 3 text export support | Exports through P1's Segmenter text interface, retaining masks and backend provenance | [sam3_text.py](../src/promptcorrect/detectors/sam3_text.py), [export_sam3_text.py](../scripts/export_sam3_text.py) |
| Local COCO/LVIS image resolution | Resolves COCO `file_name` and LVIS `coco_url` across both COCO image folders; checks dimensions and confines paths to supplied roots | [images.py](../src/promptcorrect/data/images.py); Grounding DINO `--images` accepts one or multiple roots |
| Real training-failure mining | Validates canonical training records and detector query coverage; uses P3 matching/metrics and P4 severity, then persists exact matched prompts and initial masks | [mining.py](../src/promptcorrect/data/mining.py), [mine_p2_failures.py](../scripts/mine_p2_failures.py) |
| Training prompt handoff | Verifies source-record/failure hashes and replays each saved interactive box through existing P5 hooks | [real_prompts.py](../src/promptcorrect/data/real_prompts.py): `RealFailurePrompts` |
| LVIS category proposal and review binding | Provides all 1,203 semantic proposals, 50 explicit overrides, source hashes and validation that requires completed review before production labels | [category_review.py](../src/promptcorrect/data/category_review.py), [lvis.py](../src/promptcorrect/data/lvis.py), [propose_p2_categories.py](../scripts/propose_p2_categories.py) |
| Official-data filter regression fix | Applies the existing tiny-box exclusion before validating retained geometry, allowing tiny zero-height official annotations to be filtered | [records.py](../src/promptcorrect/data/records.py), [regression tests](../tests/p2/test_records.py) |
| LVIS zero-pixel GT audit | Excludes masks with no rasterized pixels, records every exclusion, and preserves valid thin objects; one official mast annotation is affected | [lvis.py](../src/promptcorrect/data/lvis.py), [production audit](p2_lvis_production.md#official-annotation-repair-and-retry) |

ObjectRecord, Prompt, Segmenter and ResultRow remain the shared contracts in
[interfaces.md](interfaces.md). P2 imports P3's matcher, IoU, Boundary IoU and
result writer, and P4's severity implementation. P4 owns variant construction;
P5 owns corrector training. Grounding DINO is the completed independent-detector
production path; the text-source mining options are implemented but have no
full training-mining production result claimed here.

## Completed production artifacts

All scratch paths below are relative to:

```bash
export PC_ROOT=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/srikrish/eecs542tbn
```

| Artifact | Location under `$PC_ROOT` | Completed contents / evidence in Git |
|---|---|---|
| Full COCO train | `data/p2_coco_train_full_s1/` | `objects_train.jsonl`, split and manifest; **577,832 objects**, 103,287 selected images (101,792 with retained objects); [manifest](../data/coco_train_full.manifest.json) |
| Full COCO val | `data/p2_coco_val_full_s0/` | `objects_val.jsonl` and provenance; **28,391 objects**, 5,000 selected images; [manifest](../data/coco_val_full.manifest.json) |
| Full reviewed LVIS val | `data/p2_lvis_val_full_s0/` | **146,926 objects** (75,154 seen / 71,772 unseen), 19,809 selected images; [manifest](../data/lvis_val_full.manifest.json), [all-record verification](../data/lvis_val_full.verification.json) |
| Existing P4 candidate records used for mining | `runs/p4_samples_synth_0/records.jsonl` | **16,693 objects / 2,988 images**, checked against official train annotations; [input audit](../data/p2_inputs.manifest.json) |
| Full detector export | `cache/detections/grounding_dino/p2_train_p4_s0.jsonl` and adjacent `.manifest.json` | **13,230 detections / 7,984 unique image/category queries**, box threshold 0.35, text threshold 0.25; [compact provenance](../data/p2_grounding_dino_train.provenance.json) |
| Full real-failure handoff | `runs/p2_real_dino_0/` | **4,869 failures** from 10,958 matched objects among all 16,693 inputs; [completion manifest](../results/p2_real_dino_0/manifest.json), [verification receipt](../results/p2_real_dino_0/verification.json) |
| Smoke handoff | `runs/p2_real_dino_smoke_0/` | 20 images, 142 objects, 32 failures; [shared summary](../results/p2_real_dino_smoke_0/tables.txt) |
| Actual v1 training-category audit | Existing P4/P5 sample metadata | All **80 COCO categories** occur in the 35,130 training samples (3,885 samples held out by image); [coverage manifest](../data/p5v1_category_coverage.manifest.json) |

Full train excludes all **15,000 LVIS-val images** that overlap COCO train.
The miner additionally rejects any COCO-val or LVIS-val image and mismatched
canonical records. Size inventories are:

| Dataset / selection | Small | Medium | Large | Total |
|---|---:|---:|---:|---:|
| Full COCO train | 146,773 | 253,276 | 177,783 | 577,832 |
| Full COCO val | 7,320 | 12,392 | 8,679 | 28,391 |
| Mined real failures | 1,164 | 2,198 | 1,507 | 4,869 |

The full mining/verification revision is clean commit
`1e1f2514f456aac23ffdd8f27e5268cb73a38bfd`. Later documentation commits do not
change the recorded production revision. Large records, masks, weights and
per-object Parquet stay on scratch; Git contains compact provenance and tables.

## Using the real-failure handoff

`runs/p2_real_dino_0/` contains:

| File | Use |
|---|---|
| `failures.jsonl` | Selected objects with `obj_id`, image/category/size, initial IoU, exact prompt box/phrase, predicted-mask RLE, detection line/score and severity |
| `results.parquet` | P3 step-0 `b0_none` rows for **every input object**, including misses |
| `config.yaml`, `splits.json` | Resolved run settings, source revision and image split |
| `detector_manifest.json`, `manifest.json` | Detector provenance and input/output hashes; the completion manifest identifies a finished run |
| `verification.json`, `verification_script.py` | Successful independent all-object handoff verification and the script whose hash is in the receipt |
| `summary/` | Tables generated by P3's summarizer |

Failures satisfy **inclusive `0.3 <= initial mask IoU <= 0.85`**. Missed objects
remain in baseline results and never become training prompts. The production
verification checked all artifact hashes, every saved RLE against shared IoU,
the prompt hook and image disjointness.

Use the original source-record file: its hash must match the mining manifest.
This example prepares inputs for P5's existing sample generator:

```python
import os
from pathlib import Path

from promptcorrect.data.real_prompts import RealFailurePrompts
from promptcorrect.data.records import read_records

root = Path(os.environ["PC_ROOT"])
records_file = root / "runs/p4_samples_synth_0/records.jsonl"
prompt_fn = RealFailurePrompts(root / "runs/p2_real_dino_0", records_file)
records = [r for r in read_records(records_file) if r.obj_id in prompt_fn.failures]

# Pass these to P5's generate_samples with the configured Segmenter/image loader:
# records=records, prompt_fn=prompt_fn, extra_meta=prompt_fn.extra_meta,
# max_objects_per_image=None
```

Disable the default eight-object cap to retain the selected failures. Preserve
P5's held-out training-image split. `mining_iou` describes the saved original
state; regenerated sample IoU can differ with SAM 3 batch composition. The hook
supports interactive-box replay and rejects `sam3_text_mask` runs, which need
an initial-state loader.

For RQ2 fairness, the original synthetic selection contains **13,005 objects**,
whereas the mining candidate pool contains 16,693. Of the mined failures,
**3,878 occur in that original selection and 991 do not**. Construct matched
synthetic variants using the actual mined object IDs/counts; sharing the
candidate-record file alone does not give identical training object sets.

## Evaluation and report references

Use [P3-generated full mining tables](../results/p2_real_dino_0/tables.txt),
[tables by size](../results/p2_real_dino_0/tables/failure_by_size.csv) and the
[shared run index](../results/runs_index.csv). These describe a **training
mining pool**, not held-out performance or evidence of corrector improvement.
[The production handoff](p2_completion.md#report-ready-methods-text-no-new-result-claim)
contains methods text; [interfaces.md](interfaces.md) defines the formats.

Validation completed: **182 passed, 6 skipped** locally and on Great Lakes,
including **56 P2 tests** and the tiny-box regression. The production GPU runs
and all-object verification provide separate end-to-end evidence. See the
[verification receipt](../results/p2_real_dino_0/verification.json) and
[job accounting](p2_completion.md#completed-job-accounting).

## LVIS category agreement and production preparation

The [proposal](../data/lvis_category_proposal.json) contains **242 overlapping /
961 unseen candidates**, with [50 semantic overrides](../data/lvis_category_overrides.json).
All 1,203 rows in that original proposal remain unreviewed. The accepted mapping
is a separate [P3/P5-reviewed file](../data/lvis_category_review_p3.json):
**360 seen / 843 unseen**, with all rows reviewed and both agreement references
recorded. P3's 25% COCO-overlap rule moves 118 original candidates to seen and
keeps `pipe` seen. Report that threshold with RQ3 results.

P5's approval is in commit `e367576` (2026-12-02). Binding, preparation and independent verification completed using the
accepted file. See [p2_lvis_production.md](p2_lvis_production.md) for
jobs, artifact paths and final inventory status. RQ3 evaluation uses P3/P5's
evaluation code and checkpoints; dataset preparation does not measure corrector
performance or train real/mixed variants.
