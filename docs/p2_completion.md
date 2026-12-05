# P2 completion handoff — updated 2026-12-05

For a teammate-facing overview of completed P2 work, code locations, artifact
paths and consumption examples, start with [the P2 reference](p2_reference.md).
P3/P5 category approval and the LVIS production follow-up are recorded in
[p2_lvis_production.md](p2_lvis_production.md).

## Current status

PRs #1 and #8 are merged. Corrector v1 (PR #10) and P4's synthetic samples
(PR #9) are also on `main`. The remaining P2 code now includes semantic category
proposals, full-data preparation, real training-failure mining, a training hook,
and the COCO/LVIS local image resolver.

**Production update (2026-12-01):** passwordless SSH and shared
scratch access were verified. The initial Great Lakes CPU suite passed (181 passed,
6 skipped, job 67030991). The official-data audit passed (job 67030993): P4's
16,693 records in 2,988 images match canonical COCO train records and exclude all
COCO/LVIS validation images. A separate audit reproduced P5's held-out-image
split (35,130 training / 3,885 held-out samples) and confirmed that all 80 COCO
categories occur in the actual training samples. Small provenance artifacts are
`data/p2_inputs.manifest.json` and `data/p5v1_category_coverage.manifest.json`.

Full COCO val preparation completed (job 67031065): 5,000 selected images,
28,391 retained objects (7,320 small / 12,392 medium / 8,679 large), at
`$PC_ROOT/data/p2_coco_val_full_s0/`. These are dataset inventory counts, not
evaluation results. The 20-image GPU smoke pipeline also completed: 142 objects,
75 matched detections, 32 failures in the inclusive 0.3–0.85 range, at
`$PC_ROOT/runs/p2_real_dino_smoke_0/` (jobs 67031016 / 67031049).

Full training preparation initially stopped on a tiny zero-height COCO box
before applying the existing O1 filter (job 67031064). The filter-order fix
passes 182 local and Great Lakes CPU tests (6 skipped; cluster job 67031467).
The successful preparation retry (job 67031223, immutable commit `1e1f251`)
wrote **577,832 records** from 103,287 eligible images (101,792 with retained
objects), excluding all 15,000 overlapping LVIS-val images. Size counts are
146,773 small / 253,276 medium / 177,783 large. Outputs are at
`$PC_ROOT/data/p2_coco_train_full_s1/`; the small provenance manifest is
`data/coco_train_full.manifest.json`.

Full detector export (67031250) completed with **13,230 detections across 7,984
image/category queries**. Compact provenance is in
`data/p2_grounding_dino_train.provenance.json`; its hash points to the complete
adjacent manifest on scratch. Failure mining (67031260) and CPU handoff
verification (67032404) use the same immutable checkout and P4's original pool.
Both jobs completed successfully. Mining scored all **16,693 objects** in 2,988
images, matched 10,958 objects and saved **4,869 failures** (1,164 small / 2,198
medium / 1,507 large). The complete handoff is at
`$PC_ROOT/runs/p2_real_dino_0/`. Verification checked every artifact hash,
recomputed shared IoU from every saved failure RLE, verified the P5 prompt hook
and confirmed training/validation image disjointness. Small manifests, the
verification receipt and P3-generated summary tables are committed under
`results/p2_real_dino_0/`, with a TRAIN-only entry in `results/runs_index.csv`.
P3/P5 have now approved a separate reviewed mapping (360 seen / 843 unseen).
LVIS preparation and all-record verification completed: 75,154 seen / 71,772 unseen objects.
See [p2_lvis_production.md](p2_lvis_production.md) for counts by size and receipts.

| P2 task | Code/review artifact | Production requirement |
|---|---|---|
| COCO/LVIS categories | Original proposal plus accepted `data/lvis_category_review_p3.json`: 360 seen / 843 unseen | P3/P5 approval complete; annotation binding passed |
| Full COCO/LVIS records | COCO train/val and 146,926 reviewed LVIS records complete, with verified novelty **by size bin** | [LVIS production status](p2_lvis_production.md) |
| Real training failures | Full export, mining and handoff verification complete; 4,869 failures saved | Ready for P4/P5 consumption |
| P4/P5 consumption | `RealFailurePrompts` uses existing `prompt_fn`/`extra_meta` hooks | P4 owns real/mixed/matched variants; P5 owns retraining |
| LVIS image resolution | `data/images.py` handles `coco_url`, both image splits and existing COCO file names; shared image access verified | Ready for LVIS evaluation |

## Category decisions and approval

**2026-12-02:** P3's reviewed mapping is accepted by P5 (commit `e367576`):
360 seen / 843 unseen categories; both agreement references are in
`data/lvis_category_review_p3.json`. P3's 25% overlap rule moves 118 categories
to seen; `pipe` remains seen. Binding to the official annotations passed.
The original proposal and its reproducibility details below remain available
as provenance; use the accepted review for production.

The committed proposal contains **242 proposed overlapping categories and 961
proposed unseen categories**. These are category-vocabulary counts, not measured
dataset counts or accepted RQ3 labels. Every row remains `reviewed: false`.

The proposal starts with the [official LVIS COCO-to-synset mapping](https://github.com/lvis-dataset/lvis-api/blob/master/data/coco_to_synset.json)
and [LVIS v1 metadata maintained by Detectron2](https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/lvis_v1_categories.py).
It uses [WordNet 3.0](https://wordnet.princeton.edu/) ancestor/descendant relations
to flag possible category overlap, then applies the versioned semantic overrides.
WordNet is a proposal aid; annotation meaning still controls the final decision.
The source and corpus hashes are in the proposal. The custom `stop_sign.n.01`
entry is missing from WordNet and is handled only by exact dataset-synset matching.

Examples requiring a semantic decision include COCO's broad sports-ball label,
young animals, train cars, household tables and display monitors. Overrides also
reject misleading taxonomy matches: wild cougar is not a domestic cat; pancakes,
waffles and tortillas are not COCO's cake dessert. Conservative exclusions such
as coffee-table/dining-table overlap are explicitly identified for review.

The existing project plan (`docs/next_steps.md`, P2 task 1) requires agreement
with P3/P5. That agreement and all reviewed rows are now recorded in the separate
accepted file. `bind-review` validates category identities and attaches actual
annotation hashes; it does not mark categories reviewed automatically.

To reproduce the proposal, install nltk locally and provide an extracted WordNet
3.0 corpus under an `nltk_data/corpora/wordnet` directory. The category input may
be the actual LVIS annotation JSON or a JSON category catalog:

```bash
PYTHONPATH=src python scripts/propose_p2_categories.py \
  --lvis-categories /path/to/lvis_categories.json \
  --coco-synsets /path/to/coco_to_synset.json \
  --wordnet-dir /path/to/nltk_data/corpora/wordnet \
  --overrides data/lvis_category_overrides.json --output /tmp/lvis_proposal.json
```

No nltk installation or WordNet corpus is needed to use an already reviewed file
for production preparation.

## Production run sequence

Run from the feature checkout on Great Lakes after SSH login. Verify the existing
shared venv, input files and ACLs first. Reuse the venv; do not rebuild it. All
relative paths below use `configs/paths/greatlakes.yaml`.

```bash
export PC_ROOT=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/srikrish/eecs542tbn

# Bind the accepted P3/P5 review to the annotations (use fresh output names).
sbatch --account=eecs542f26s001_class --job-name=p2_bind slurm/run_cpu.sbatch \
  scripts/prepare_p2_rq3.py --paths configs/paths/greatlakes.yaml bind-review \
  --proposal data/lvis_category_review_p3.json --output rq3_category_review.json

# Submit after bind-review succeeds; reuse the completed COCO datasets.
# Preparation refuses existing output dirs: use a fresh output name.
sbatch --account=eecs542f26s001_class --job-name=p2_lvis --mem=12G --time=01:00:00 \
  slurm/run_cpu.sbatch scripts/prepare_p2_rq3.py --paths configs/paths/greatlakes.yaml \
  prepare-lvis --category-review rq3_category_review.json --output-dir NEW_lvis_directory
```

Report `inventory.objects_lvis_val.jsonl.novelty_by_size` from the completion
manifest. Check the training category coverage before claiming a category was
seen by a particular trained checkpoint. RQ3 evaluation uses P3/P5's code and
checkpoints, not an independently implemented metric or training loop.

Training failure mining can proceed **without** category-policy approval: image
leakage exclusion is independent of semantic labels. Prefer the existing P4
`$PC_ROOT/runs/p4_samples_synth_0/records.jsonl` as input so RQ2 uses the same
training image/object pool. The miner checks those records against official COCO
train annotations and rejects any COCO-val/LVIS-val image. Absolute input paths
are accepted by the existing paths resolver.

The P4 records are the **candidate pool**, not the exact v1 sample selection:
there are 16,693 retained records, while P4's eight-object cap selected 13,005
objects for its 39,015 synthetic samples. For matched RQ2 variants, use the actual
mined failure IDs/counts; reusing this record file alone does not establish that
the final training samples have identical object sets. Of the 4,869 failures,
3,878 objects occur in the original synthetic samples and 991 do not. The
verification receipt records the original sample-metadata hash and this overlap.

Alternatively, prepare a fresh pool:

```bash
sbatch --account=eecs542f26s001_class --job-name=p2_train --mem=32G \
  slurm/run_cpu.sbatch scripts/prepare_p2_rq3.py --paths configs/paths/greatlakes.yaml \
  prepare-train --train-count 3000 --seed 0 --output-dir p2_train_s0

# After training records exist, export real detector boxes on a GPU compute node.
sbatch --account=eecs542f26s001_class --job-name=p2_train_det --time=03:00:00 \
  slurm/run_gpu.sbatch scripts/export_p2_detections.py --paths configs/paths/greatlakes.yaml \
  --annotations coco/annotations/instances_train2017.json \
  --records p2_train_s0/objects_train.jsonl --images coco/train2017 --device cuda \
  --model-id "$PC_ROOT/ckpt/grounding-dino-base" \
  --output detections/grounding_dino/p2_train_s0.jsonl

# After that export succeeds, score/match its initial masks and persist failures.
sbatch --account=eecs542f26s001_class --job-name=p2_mine --time=03:00:00 \
  slurm/run_gpu.sbatch scripts/mine_p2_failures.py --paths configs/paths/greatlakes.yaml \
  --source grounding_dino --records p2_train_s0/objects_train.jsonl \
  --detections detections/grounding_dino/p2_train_s0.jsonl --run-id p2_real_dino_0
```

The commands above are reproduction examples; the completed production run used
the existing P4 records and immutable commit `1e1f251`. Use fresh output names
for any intentional rerun. Do not run inference on login nodes.

### Completed job accounting

Slurm accounting was checked on 2026-12-01. All jobs below completed with exit
code 0 except the documented first training-preparation attempt.

| Job | Work | Elapsed | Allocated GPU-hours |
|---|---|---|---|
| 67030991 | Initial CPU suite | 00:02:05 | 0 |
| 67030993 | Canonical input/leakage audit | 00:01:11 | 0 |
| 67031016 | Smoke detector export, one A40 | 00:03:14 | 0.053889 |
| 67031049 | Smoke mining, one A40 | 00:02:12 | 0.036667 |
| 67031064 | First train preparation, failed on filter order | 00:00:27 | 0 |
| 67031065 | Full COCO val preparation | 00:00:40 | 0 |
| 67031223 | Full COCO train preparation retry | 00:12:37 | 0 |
| 67031250 | Full detector export, one A40 | 00:39:38 | 0.660556 |
| 67031260 | Full mining, one A40 | 00:13:49 | 0.230278 |
| 67031467 | Fixed-revision CPU suite | 00:01:48 | 0 |
| 67032404 | Full handoff verification and summaries | 00:00:18 | 0 |

The four P2 GPU jobs used **3,533 allocated GPU-seconds = 0.981389 GPU-hours**.
This measures allocation time, not GPU utilization or monetary cost.

For SAM 3 text, export the same training records with the existing
`export_sam3_text.py` (`--images coco/train2017`, a fresh train output name), then
mine with `--source sam3_text` (interactive box replay, GPU) or `sam3_text_mask`
(original text masks, CPU template). The two sources are different initial
states and must not be conflated.

For LVIS Grounding DINO export, use `--annotations lvis/lvis_v1_val.json`, the
prepared LVIS records and `--images coco` or both `coco/train2017 coco/val2017`.
The resolver reads local files only and validates original image dimensions.

## Failure handoff format

Each completed mining run contains `failures.jsonl`, P3 `results.parquet` (one
step-0 row per input object, including missed objects), `config.yaml`, the used
image split, an exact copy of detector provenance, and `manifest.json`.

Each failure retains the namespaced object ID, image ID, source, actual prompt
box/phrase, original mask RLE, original detection JSONL **line number**, detector
score, initial mask IoU and P4 severity. The completion manifest hashes the
detector file and every input/output. Hash mismatches, missing query coverage and
duplicate queries are rejected before inference. The default inclusive range is
`0.3 <= initial mask IoU <= 0.85`; misses do not become training examples.

P2 imports P3's `match`, `iou`, `boundary_iou`, `write_results`, and P4's
`describe`; it does not reimplement those functions or change their interfaces.
This supplies matched-prompt provenance without waiting for ResultRow columns.
After a real model run, use P3's summarizers/index for report metrics. No mining
inventory count should be presented as model-evaluation evidence by itself.

P4/P5 can use the existing sample-generation hooks without modifying the sampler:

```python
from promptcorrect.data.real_prompts import RealFailurePrompts
from promptcorrect.data.records import read_records

prompt_fn = RealFailurePrompts(mining_run_dir, records_file)
records = [r for r in read_records(records_file) if r.obj_id in prompt_fn.failures]
# generate_samples(segmenter, records, load_image, out_dir,
#                  prompt_fn=prompt_fn, extra_meta=prompt_fn.extra_meta,
#                  max_objects_per_image=None, ...)
```

The hook rejects text-mask runs, because regenerating an interactive box would
change those initial masks. It preserves `mining_iou` separately from the newly
generated state's IoU: batch composition can slightly change SAM 3 outputs.
P4 owns variant construction and count/object matching; preserve P5's held-out
training-image split for calibration and never mine demo validation failures.

## Report-ready methods text (no new result claim)

We represent each object with its dataset-namespaced annotation ID, original
image ID, category, box and original-resolution COCO RLE. We exclude crowds and
objects whose box width and height are both below 32 pixels, retaining long thin
objects. LVIS masks with zero rasterized pixels are excluded with their IDs and
reason in the preparation manifest; the official mast annotation `151441` is
the sole such retained candidate. COCO training selection excludes every LVIS validation image before
subsampling. LVIS prompts use the first category synonym. To mine real training
errors, we query GT-present categories and use the shared mask-IoU Hungarian
matcher to associate detections with retained objects, including the shared
crowd/filtered-object ignore policy. Matched initial masks in the specified IoU
range become candidates, with the actual prompt and detector provenance retained.
Unseen-category claims use the P3/P5-reviewed mapping and the trained corrector's
observed category coverage. Preparation status is in `p2_lvis_production.md`;
dataset inventories do not establish RQ3 corrector performance.

## Validation performed

Local Linux, Python 3.12, NumPy 1.26.4 and CPU PyTorch 2.15.0:
`PYTHONPATH=src OMP_NUM_THREADS=1 python -m pytest -o addopts='' -q` passed with
**182 passed, 6 skipped** after the filter-order regression fix; the fixed
revision also passed all 182 tests on Great Lakes. The pre-existing P5 overfit test emitted one warning
about converting a tensor requiring gradients to a scalar. P2 alone passed all
56 tests including the new regression. CLI help and `git diff --check` also passed.
The separate completed GPU jobs and all-object verification establish the
production handoff described above; CPU tests alone do not establish inference
behavior. The mining summaries describe a training pool, not held-out evaluation
or learned-corrector performance.

The LVIS production fix adds an explicit empty-raster exclusion audit and an
LVIS-only command. Its local full suite passed **190 tests, 6 skipped**,
including **59 P2 tests**. Final LVIS counts and independent verification are
recorded in [p2_lvis_production.md](p2_lvis_production.md).
