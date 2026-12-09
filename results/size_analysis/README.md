# Size-wise analysis (poster follow-up 1)

Regenerate: `python scripts/p1_size_analysis.py` (CPU, under a minute, no GPU). Code: `src/promptcorrect/viz/size_analysis.py`,
`size_figures.py`; tests: `tests/p1/test_size_analysis.py` (one test reproduces P3's committed `harm_by_start_size.csv` row).
Inputs are the committed per-object files `results/{rq0_v1_fb_1, rq3_lvis_gt_0, rq2{real,matched,mixed}_rq0_0}/results.parquet`
and the tables of `demo_rq0_1`. All intervals are 95% percentile bootstrap intervals that resample **images** (2,000 draws,
seed 0). The three prompt sources reuse the same objects, so they are analysed separately, never pooled. One seed per run, one
correction step, LVIS = first 5,000 val images with GT boxes. Size = COCO's three bins (`size_bin`); the results carry no
finer size axis.

## Question 1: are small objects genuinely harder?

**Yes, on every source, and the gap is large.** First mask below IoU 0.75 (`tables/difficulty.csv`, `difficulty_gaps.csv`):

| Source | small | medium | large | small - large (pp, CI) |
|---|---|---|---|---|
| COCO, GT box | 36.9% | 17.6% | 13.3% | 23.6 (18.6 to 28.4) |
| COCO, Grounding DINO (misses count) | 72.8% | 49.8% | 28.5% | 44.3 (38.4 to 50.0) |
| COCO, SAM 3 text (misses count) | 54.9% | 30.2% | 21.6% | 33.3 (27.9 to 38.7) |
| LVIS, GT box | 35.4% | 9.3% | 6.7% | 28.7 (26.7 to 30.8) |

- For Grounding DINO, 79% of the small-object failures are objects it never found (`missed_share_of_fail75`), 47% for large.
- One ideal click gains less on small failing masks (+0.046 to +0.056 on COCO) than on medium (+0.077 to +0.087) or large
  (+0.120 to +0.169). With five ideal clicks, 48-52% of small objects never reach IoU 0.85 (large: 8-11%) (`ideal_click_noc_by_size.csv`, `demo_rq0_1`).
- **The size effect is a size x shape effect.** Split by `thinness` (squared contour length / area, tertiles) the failure
  rate of *compact* objects does not fall with size (COCO GT: 15.4% small, 7.8% medium, 14.0% large; LVIS: 3.0 / 1.4 / 3.8%).
  The gap lives in thin objects: COCO GT small-thin 63.4% (CI 56.7 to 69.5) vs medium-thin 29.0% vs large-thin 17.3%; LVIS
  small-thin 69.6%. So "small objects are hard" means "small *and thin or ragged* objects are hard"; pure resolution loss on a
  compact blob is not what fails. Caveat: pixel-edge thinness is inflated by pixelation on small masks, so shape and size are not
  fully separable here.
- The small-object failure rate is almost the same on COCO (36.9%) and LVIS (35.4%), while medium and large objects fail far less
  on LVIS. COCO's coarse polygons therefore do not explain the small-object failures. (LVIS small masks may still be noisy; not tested.)

## Question 2: does v1 help only on large objects?

**Yes.** Mean IoU gain on failing masks (step-0 IoU < 0.75), v1 with logit feedback (`tables/corrector_by_size.csv`):

| Setting | small | medium | large | large - small (CI) |
|---|---|---|---|---|
| COCO GT box | -0.004 (-0.010 to +0.003) | +0.007 (-0.005 to +0.019) | **+0.085** (+0.050 to +0.118) | +0.089 (+0.052 to +0.122) |
| COCO Grounding DINO | **-0.008** (-0.015 to -0.002) | -0.004 | **+0.048** (+0.024 to +0.074) | +0.056 (+0.031 to +0.083) |
| COCO SAM 3 text | **-0.006** (-0.012 to -0.002) | -0.000 | **+0.041** (+0.019 to +0.064) | +0.047 (+0.025 to +0.071) |
| LVIS seen | **-0.017** (-0.022 to -0.012) | **-0.013** | **+0.045** (+0.013 to +0.080) | +0.062 (+0.028 to +0.098) |
| LVIS unseen | **-0.018** (-0.021 to -0.015) | **-0.022** | +0.018 (-0.016 to +0.055) | +0.036 (+0.002 to +0.072) |

- Bold = interval excludes zero. The large-minus-small gap is significant in every setting. v1 does **harm** failing small objects on
  Grounding DINO, SAM 3 text and LVIS.
- It is not just more room on large objects. v1 recovers 34-50% of the ideal-click gain on large objects (GT 50%, DINO 36%,
  text 34%) and about 0 or less on small ones (`recovery` column). Within the same starting-IoU bin on GT boxes: large
  [0.5, 0.65) +0.089 (+0.039 to +0.140), medium +0.009, small -0.007 (`corrector_start_iou_strata.csv`).
- When v1 clicks on a failing mask it improves it 61-79% of the time on large objects and 21-40% on small ones, and harms 18-31%
  (large) vs 51-68% (small): on small objects its clicks are worse than a coin flip.
- Training on real or matched failures (RQ2 variants) gives the same pattern: positive only on large objects
  (`corrector_by_size.csv`, sets "trained on ...").
- **Shape matters as much as size** (`corrector_thinness_strata.csv`, top third of thinness vs the rest). The gain is confined to
  *large, non-thin* objects: GT +0.149 (+0.101 to +0.195), Grounding DINO +0.075, SAM 3 text +0.062, LVIS +0.205. Large thin
  objects gain about nothing (-0.004 / 0.000 / +0.005) and on LVIS lose 0.060.
- **Near-miss masks are not helped at any size.** For start IoU in [0.65, 0.75) v1's gain is at or below zero for every size on
  every source; its gains come from large (and some medium) masks starting below 0.65.
- Net effect over *all* objects by size, GT box: small -0.0028, medium -0.0023, large +0.0069 (+0.0004 to +0.0131), overall
  +0.0002. A post-hoc rule "act only on large objects" would give about +0.0019 mean IoU on COCO GT (not tuned on held-out data,
  and still negative on LVIS), so size-gating alone mostly removes harm and cannot lift the average much.

## What this means for the next steps

1. The hypothesis is confirmed, with one refinement: v1 works only where the failure is a gross, spatially large error on a
   large compact object. Small and thin objects are where most failures are and where clicks do not help.
2. A size-aware click decision (follow-up 3) will mainly cut harm; it will not create gain. The gain has to come from changing
   what SAM sees (zoom-in, follow-up 2) or what the corrector is trained on (follow-up 4).
3. Measure improvements on **small-thin** and **near-miss** subsets explicitly, not only on the size bins.
