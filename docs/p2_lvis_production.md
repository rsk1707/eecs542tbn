# P2 LVIS production handoff — verified 2026-12-05

## Approved category policy

P3 and P5 agreed on the reviewed mapping in
[`data/lvis_category_review_p3.json`](../data/lvis_category_review_p3.json):
**360 seen / 843 unseen categories**. P3's review and overlap evidence are in
[`p3_category_review.md`](p3_category_review.md). P5's sign-off is recorded in
[`e367576`](https://github.com/rsk1707/eecs542tbn/commit/e367576fa546db7119b5eca0ff3ff2bfcc10cc1e),
authored by Sharvani on 2026-12-02 and included in this follow-up branch.

The policy starts with P2's semantic proposal. A proposed-unseen category moves
to seen when at least **25%** of its raw LVIS-val objects match a COCO object
at **mask IoU >= 0.5**. This moves 118 categories to seen; `pipe` stays seen.
These category counts include vocabulary entries absent from validation images.
Filtered object counts are reported below from the completed preparation manifest.

For RQ3, unseen means unseen by the **corrector**. P5's actual v1 training
samples cover all 80 COCO categories
([coverage audit](../data/p5v1_category_coverage.manifest.json)). Report the 25%
overlap threshold with the RQ3 result.

## Official annotation repair and retry

The first full preparation stopped at LVIS annotation `151441`, category 676
(`mast`), image 463120. Its continuous box is 0.99 x 44.49 pixels and its
annotation area is 22.34, but official `pycocotools` polygon rasterization yields
**zero pixels**. It survives the existing long-thin-object filter, but has no
mask on which to define IoU or thinness.

CPU audit 121069 checked all **146,927** retained candidates and found exactly
one empty rasterized mask, this annotation. LVIS preparation now excludes empty
rasterized masks and records each ID, image, category and reason in
`excluded_annotations.json` and the completion manifest. Valid long, thin
objects remain. COCO's strict empty-mask error is unchanged. Regression tests
cover that distinction.

The new `prepare-lvis` command prepares LVIS independently, so the retry reuses
the already completed COCO datasets. Full `prepare` also collects LVIS
exclusions. Shared record and evaluation interfaces are unchanged.

## Run and artifact locations

```bash
export PC_ROOT=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/srikrish/eecs542tbn
```

The immutable retry checkout is `/home/shresth/eecs542tbn-p2-lvis-run2`, clean
commit `e1beff5`. The shared venv and official annotations are reused. All work
runs in Slurm's standard CPU partition; no GPU hours are used.

| Job | Work | Status |
|---|---|---|
| 119862 | Bind P3/P5 review to official annotations | Completed, exit 0, 00:00:21 |
| 119886 | Initial combined preparation | Failed on the zero-pixel LVIS mask after 00:15:13; no completion manifest |
| 120039 | Audit dependent on initial preparation | Cancelled after dependency failure; did not run |
| 121009 | Inspect the offending annotation | Completed; source polygon and zero decoded area confirmed |
| 121069 | Audit all retained LVIS annotations | Completed; exactly one empty rasterized mask |
| 121303 | LVIS-only preparation retry | Completed, exit 0, 00:03:19 |
| 121373 | Independent per-record verification | Completed, exit 0, 00:00:20; all checks passed |

The bound review is `$PC_ROOT/data/p2_lvis_review_20261202.json`.
The retry writes `$PC_ROOT/data/p2_lvis_val_full_s0/`:

| File | Consumer / purpose |
|---|---|
| `objects_lvis_val.jsonl` | P3/P5 LVIS evaluation records, `lvis:` IDs and reviewed novelty labels |
| `category_review.json` | Bound P3/P5 decisions, agreement references and annotation/proposal hashes |
| `excluded_annotations.json` | IDs, image/category and reason for every zero-pixel GT-mask exclusion |
| `manifest.json` | Completion marker, source/output hashes and inventory including novelty by size |
| `verification.json`, `verification_script.py` | Independent audit receipt and source, written after verification passes |

COCO train remains at `$PC_ROOT/data/p2_coco_train_full_s1/objects_train.jsonl`
(577,832 objects), and COCO val at
`$PC_ROOT/data/p2_coco_val_full_s0/objects_val.jsonl` (28,391 objects). Their
manifests and split are linked from [p2_reference.md](p2_reference.md).
The failed `$PC_ROOT/data/p2_rq3_full_s0/` is preserved for audit and must not be
used as a completed LVIS dataset. Existing output directories are never overwritten.

## Reproduction

From a clean checkout, use fresh output names and submit the second job after
the binding job succeeds:

```bash
sbatch --account=eecs542f26s001_class --mem=8G --time=00:15:00 \
  slurm/run_cpu.sbatch scripts/prepare_p2_rq3.py \
  --paths configs/paths/greatlakes.yaml bind-review \
  --proposal data/lvis_category_review_p3.json --output NEW_review.json

sbatch --account=eecs542f26s001_class --mem=12G --time=01:00:00 \
  slurm/run_cpu.sbatch scripts/prepare_p2_rq3.py \
  --paths configs/paths/greatlakes.yaml prepare-lvis \
  --category-review NEW_review.json --output-dir NEW_lvis_directory
```

## Evaluation and verification handoff

Read `inventory.objects_lvis_val.jsonl.novelty_by_size` from the final manifest
for the filtered LVIS inventory. Preparation does not measure correction gains.
P3's `scripts/run_rq0.py` accepts
`--records p2_lvis_val_full_s0/objects_lvis_val.jsonl`,
`--annotations lvis/lvis_v1_val.json` and
`--images coco/train2017 coco/val2017`. Use `--sources gt` for GT-box evaluation
without a detector export. Shared aggregation writes `harm_by_start_novelty`
when both seen and unseen rows are present. Evaluation launches and checkpoint
selection remain with P3/P5.

The independent audit verifies all source/output hashes and P3/P5 approval,
then reproduces every saved GT RLE from the official polygons. It checks every
row's ID, image, category, phrase, novelty, box, area and size bin, complete ID
coverage, duplicates, aggregate inventories and the explicit empty-mask
exclusion. It also verifies the original COCO record hashes and checks that
training images exclude every LVIS/COCO validation image.

Local suite after the fix: **190 passed, 6 skipped**, including **59 P2 tests**.
After integration with current main, the full suite passed **193 tests, 6 skipped**.
The full suite emits the existing P5 scalar-conversion warning.

Production verification passed on 2026-12-02; its receipt and the final
manifest were retrieved and hash-checked locally on 2026-12-05. Every saved GT
mask reproduces official polygon rasterization. All input/output hashes,
approvals, row inventories, the exclusion and training/validation image
separation passed. Reused COCO record hashes also match their completed runs.

## Final LVIS inventory

The run selected **19,809 images**; **19,218** contain retained objects. After
the standard crowd/tiny-box filters and one audited empty-raster exclusion,
**146,926 LVIS records** are ready for evaluation:

| Reviewed label | Small | Medium | Large | Total objects |
|---|---:|---:|---:|---:|
| Seen | 26,855 | 31,033 | 17,266 | 75,154 |
| Unseen | 30,488 | 32,359 | 8,925 | 71,772 |
| Total | 57,343 | 63,392 | 26,191 | 146,926 |

These are filtered dataset inventories. The 360/843 figures describe the full
reviewed category vocabulary. They are not corrector performance measurements.
Compact evidence is committed as
[the completion manifest](../data/lvis_val_full.manifest.json) and
[the verification receipt](../data/lvis_val_full.verification.json). Large
records remain at the shared scratch paths above.
