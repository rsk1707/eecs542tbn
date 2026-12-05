# Poster numbers and where they come from (freeze, 2026-12-05)

Every number on the poster must come from one of the rows below. If a number is not here, it has no source: do not use it.
Within one run, compare methods like for like (same objects, same step-0 mask). Across runs step-0 masks differ slightly
(SAM 3 batch noise), except the RQ2 runs, which match `rq0_v1_fb_1` per object.

| Poster claim | Source | Run id(s) | Caveat |
|---|---|---|---|
| RQ0: failure rates of a clean GT box, Grounding DINO boxes, SAM 3 text boxes (IoU < 0.5 / 0.75), missed detections | `results/demo_rq0_1/tables/`, figures `failure_bars.png`, `click_curves.png`, `noc85.png` | `demo_rq0_1` | 2,937 COCO val objects in 487 images; missed detections count as IoU 0; thresholds Grounding DINO 0.35, SAM 3 text 0.5 |
| Sensitivity: IoU vs box shift / scale / truncation | `results/sweep_results/figures/` | `demo_sens_1` (job 64788454) | 200 images, 1,390 objects; not in `runs_index.csv` (tables live in the run folder), cite the job id |
| Headroom: ideal clicks vs rules | `results/demo_rq0_baselines_1/tables/`, `results/final/headline.csv` | `demo_rq0_baselines_1`, `rq0_v1_{fb,nofb}_1` | rules never feed logits back; ideal clicks reported with and without feedback |
| RQ1: v1 vs rules vs ideal click, one step | `results/final/headline.{csv,md}`, `results/final/figures/` | `rq0_v1_fb_1`, `rq0_v1_nofb_1`, `p5v1_eval_0`, `p5v1_eval_0_nofb` | gain only with logit feedback; mostly large objects; recovers about 8-20% of an ideal click on real boxes |
| RQ4: harm on good masks (start >= 0.75) | same table, "harm (good)" column | same runs | v1 0.8-2.6% on COCO sources (rules 3-22%, v0 16-49%) |
| RQ2: synthetic vs real / matched / mixed training | `results/final/headline.md` rows "corrector v1 (real/matched/mixed) +fb"; `results/rq2*_rq0_0/tables/` | `rq2real_rq0_0`, `rq2matched_rq0_0`, `rq2mixed_rq0_0` (training runs `rq2*_train_0`, `rq2*_calib_0`) | one seed; differences from synthetic-only v1 are within noise for `real`, slightly negative for `matched` / `mixed`; lower harm is mostly lower click rate (thresholds differ per variant) |
| RQ3: seen vs unseen LVIS categories | `results/rq3_lvis_gt_0/tables/harm_by_start_novelty.csv` | `rq3_lvis_gt_0` | first 5,000 LVIS-val images (38,046 objects), GT boxes; "unseen" = unseen by the corrector, not SAM 3; 25% COCO-overlap rule moved 118 categories to seen; gap seen vs unseen is small, v1 hurts on both (dataset shift) |
| LVIS inventory (146,926 objects: 75,154 seen / 71,772 unseen) | P2 manifest and verification job 121373 (all checks passed) | `p2_lvis_val_full_s0` (`$PC_ROOT/data/`) | counts are for the full LVIS-val set after the 1 empty-mask exclusion; RQ3 uses the first 5,000 images only |
| Real failures mined for RQ2 (4,869: 1,164 small / 2,198 medium / 1,507 large) | `results/p2_real_dino_0/` | `p2_real_dino_0` | IoU 0.3-0.85 vs GT from Grounding DINO boxes on COCO train |

Figures made for the poster (all regenerable, CPU unless noted):

- `results/final/figures/rq0_{failure_bars,click_curves,unreached,overconfidence}.png`: poster-sized RQ0 figures from the committed
  tables of `demo_rq0_1` (`python scripts/make_rq0_poster_figures.py`). `rq0_unreached` shows `not_reached@85` from `noc.csv` /
  `noc_failures.csv`; `rq0_overconfidence` compares `pred_iou` with `mean_iou_detected` from `failure.csv`.
- `results/final/figures/{gain_vs_harm,transfer,v1_by_size}.png`: `python scripts/make_final_results.py`.
- Sensitivity curves (`results/sweep_results/figures/`) keep their original slide styling; the per-object data is not in git.

- `results/final/figures/rq3_lvis.png`: RQ3 bar chart, `python scripts/make_rq3_figure.py` from `harm_by_start_novelty.csv` of `rq3_lvis_gt_0` (fonts sized for the poster).
- `results/demos/` (GPU, minutes): before/after examples, `scripts/p1_make_demos.py`. Objects are picked from `rq0_v1_fb_1` by rule (v1 fixes a
  failing mask / abstains where an ideal click would help / makes a failing mask worse / damages a good mask) with a seeded draw among the top 25;
  `cases.json` lists each object with recorded and replayed IoUs. These are illustrations, not evidence: say "examples chosen by the rules above"
  next to them, and show the failure rows too.

Honest one-line summary for the poster: failures are real and ideal clicks would fix many; a small learned corrector gives a
small, safe gain on COCO (never harms good masks much), but the gain does not transfer to real detector boxes or LVIS and training
on real failures does not change that.

GPU use for the final stretch (allocated hours, approximate): P2 about 1.0, RQ2 variants about 2.9 (jobs 141456-8) plus smoke
runs, RQ3 about 1.5 (P3), v1 / RQ0 reruns 16-18 min each. The earlier training and RQ0 runs are in their `CLAUDE.md` entries.

Poster layout (2026-12-05): the poster is the shared Claude artifact (`project/Main.dc.html`); a copy of its source is `docs/poster_main.dc.html`
(images there are `/_blob/` ids in the artifact's asset store). The figures on it are drawn at the width of their column, so the text is
the printed size: `scripts/make_poster_column_figures.py` (gain_vs_harm, transfer_side, rq3_side, failure_bars) and
`scripts/make_poster_demo_strip.py` (demo_strip, cut from `results/demos/`), all into `results/final/figures/poster/`.
