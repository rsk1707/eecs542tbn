# RQ2 runs: train on real mined failures (P1)

**Written 2026-12-01.** Code: `perturb/training.py` (variants), `scripts/p1_make_rq2_samples.py`, `scripts/p1_run_rq2.py`.
Variants use P2's `RealFailurePrompts` (4,869 Grounding DINO failures, `docs/p2_reference.md`) and P5's v1 pipeline
unchanged. CPU tests (`tests/p4/test_training_samples.py`) cover the prompts and the sample metadata, including P2's
real hook on a hand-built mining run; **the GPU path has not been run yet**.

## The variants (all share the same object pool and clean boxes)

Pool = the 16,693 objects of `p4_samples_synth_0/records.jsonl` (the file the mining ran on), no per-image cap. Every
object contributes its clean GT box (the good masks the corrector must leave alone, RQ4). Mined objects add:

| variant | extra prompts of each of the 4,869 mined objects | samples |
|---|---|---|
| `real` | the detector box that failed, replayed exactly | 16,693 + 4,869 |
| `matched` | one synthetic shift / scale / truncate box (same objects, same count as `real`) | 16,693 + 4,869 |
| `mixed` | both (`mixed` = `real` + `matched`) | 16,693 + 9,738 |

`real` vs `matched` isolates where the wrong box comes from; `mixed` asks whether real adds to synthetic. The original
`p4_samples_synth_0` (13,005 objects x 3 boxes) stays the synthetic baseline, but it is a different size and object set,
so use `matched` for the like-for-like comparison. Each sample's meta has `prompt_source` (gt / synthetic / real); real rows
carry `mining_iou`, `det_score` and the stored severity.

## Where output goes (scratch is full)

Everything new is written to `runs_root` of the paths file you pass. Use `configs/paths/greatlakes_personal.yaml`:
edit `runs_root` to your own directory first (the placeholder fails on purpose). Inputs stay on the shared scratch, read
only. Do not copy shared runs; the scripts take absolute input paths. Outputs are few large files (npz shards, parquet).

## Run (one job per variant, A40)

```bash
export PC_ROOT=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/srikrish/eecs542tbn
git checkout p1/rq2-variants && git pull
# smoke test first (~15-30 min incl. queue; ids end in _smoke, nothing is indexed)
sbatch --account=eecs542f26s001_class --time=01:00:00 --mem=64G --job-name=rq2_smoke slurm/run_gpu.sbatch \
    scripts/p1_run_rq2.py --paths configs/paths/greatlakes_personal.yaml --variant real --smoke
# then the real runs (resubmit the same command if one dies; finished steps are skipped)
for v in real matched mixed; do
  sbatch --account=eecs542f26s001_class --time=05:00:00 --mem=96G --job-name=rq2_$v slurm/run_gpu.sbatch \
      scripts/p1_run_rq2.py --paths configs/paths/greatlakes_personal.yaml --variant $v --suffix 0
done
```

Steps and ids (suffix 0): `rq2_samples_<v>_0` -> `rq2<v>_{train,calib,eval}_0` (P5's v1 recipe: thresholds chosen on
held-out *training* images; eval on the 2,937 demo val objects with perturbed boxes) -> `rq2<v>_rq0_0` (P3's `run_rq0`:
v1 with feedback, the ideal click and `b3_unc_click` on GT / Grounding DINO / SAM 3 text boxes, one step).
Time and GPU-hours per variant are **unmeasured**; the earlier v1 run took 52 min, and this training set is about half
the size.

## Reading the result

Compare `rq2real_rq0_0`, `rq2matched_rq0_0`, `rq2mixed_rq0_0` and `rq0_v1_fb_1` (trained on P4's synthetic set) with
P3's `harm_by_start` tables (failing / good masks, gain, harm, % acted) on the Grounding DINO and SAM 3 text boxes. The
training failures are Grounding DINO's, so SAM 3 text is the transfer test. Compare within a run (SAM 3 batch noise changes
step-0 masks by a hair across runs). If `real` does not beat `matched` or the synthetic baseline, report that: RQ2's answer
is then "real failures do not help", with the measured numbers.

## Results (2026-12-02)

All three variants ran on the GPU (jobs 141456-141458, about 2.9 GPU-hours in total). None beats synthetic-only v1 on real detector
boxes beyond noise; `matched` and `mixed` are slightly worse. Table, bootstrap and caveats: `CLAUDE.md` section 12, decisions log
2026-12-02. Per-object results and tables: `results/rq2{real,matched,mixed}_rq0_0/`.
