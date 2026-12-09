# CLAUDE.md — Shared project context (EECS 542 / CSE542)

> **For every team member's AI agent: read this whole file before doing anything.**
> It is the single source of truth for project goals, scope, roles, interfaces and conventions.
> Five people are working in parallel with five separate agents; this file is how we avoid drift.
> If something here is wrong or outdated, fix it via a small PR (see "Keeping this file current").

Last updated: 2026-12-08 (post-poster follow-ups started; the 2026-12-05 freeze applied to the poster, see the 2026-12-08 entry)

---

## 1. What we are building

**Title:** Learning to Correct Prompts for Frozen Segmentation Foundation Models

Promptable segmenters (SAM 3) turn a prompt (box, clicks, or text) into a mask. Output quality depends heavily on the prompt, and in automatic pipelines (detector -> segmenter) nobody fixes a bad prompt. We train a **small corrector network** that looks at the frozen segmenter's current mask, uncertainty and prompt, and proposes **corrective clicks / box adjustments** that are fed back to the frozen segmenter. **SAM 3 is never fine-tuned.**

Team: Divya Shekar, Shresth Tiwary, Sharvani Sinha, Srikrishnan Ravichandran, Aman Soni.

### Source-of-truth documents
| Document | Status |
|---|---|
| `EECS542_Project_Proposal.pdf` (what we submitted) | **Canonical.** RQ0–RQ4 below come from here. |
| `CV_Project_Description.pdf` (AI-written background) | Background/ideas only. Its H1–H6, stopping policy, SAM 3 Agent baseline etc. are **stretch**, not commitments. |
| `CV_Project_Plan.pdf` (AI-suggested split) | Superseded by sections 3–5 here (timeline is now 6 weeks, not 10). |

If these disagree with this file, **this file wins**.

## 2. Research questions (the thing we must answer)

- **RQ0 (preliminary):** How often do current prompts give poor masks (SAM 3 text detections; independent-detector boxes -> SAM 3)? How much correction is needed (clicks to reach 85/90 IoU with *ideal* clicks; IoU gap)? Separate prompt-fixable failures from model-limit failures. Includes a **go/no-go** check on headroom.
- **RQ1:** Does a learned corrector beat no correction, random extra clicks, and simple rules (e.g. refit box to current mask)?
- **RQ2:** Does training on synthetic prompt errors transfer to real detector failures?
- **RQ3:** Does it generalize to object categories the corrector never saw (COCO-train -> LVIS non-COCO categories)?
- **RQ4:** Does it leave good prompts alone (harm rate on clean prompts)?

Metrics: mask IoU, Boundary IoU, share of objects above IoU 0.75 (and 0.5/0.9), harm rate (% of objects made worse), ΔIoU vs. perturbation severity, #clicks / latency.

## 3. Scope

**In scope (commitments):** RQ0–RQ4 on COCO (train) / LVIS (unseen-category eval), SAM 3 as the frozen segmenter, one independent detector (LLMDet preferred, Grounding DINO as fallback), synthetic perturbations + mined real failures, baselines (no correction, random clicks, SAM multimask, box-refit / uncertainty-click heuristics), ideal-click oracle as upper bound.

**Stretch (only if ahead of schedule):** learned stopping policy, SAM 3 Agent baseline, SAM 2.1 transfer run, DINOv3 features ablation, ThinObject-5K / DIS5K, SA-Co/Gold, end-to-end gradients.

**Out of scope:** RefCOCO, interactive-segmentation benchmarks (GrabCut/DAVIS/SBD), video, fine-tuning any foundation model.

## 4. Key design decisions (do not silently change)

1. Foundation models (SAM 3, detector) are **frozen**. Only the corrector trains.
2. All code talks to the segmenter through the **`Segmenter` interface** (`src/promptcorrect/segmenters/base.py`). A `DummySegmenter` (GT mask, slightly eroded/dilated) lets everyone develop and unit-test **locally without a GPU**. SAM 3 and SAM 2.1 are drop-in implementations.
3. Primary evaluation unit is **one object**: a (possibly corrupted / detector-produced) box -> mask -> IoU vs GT. Text-prompt evaluation with Hungarian matching of predicted instances to GT is a secondary setting.
4. Perturbations are parameterized **relative to the GT box** (shift as fraction of box size, scale, truncation, etc.) and each has a severity measure, so synthetic and real errors are comparable.
5. **LVIS leakage:** some LVIS-val images are COCO-train2017 images. Exclude LVIS-val image IDs from corrector training or RQ3 is contaminated. "Unseen" means unseen *by the corrector*, not by SAM 3.
6. Real failures = masks with IoU roughly 0.3–0.85 vs GT from SAM 3 text / detector boxes.
7. Every number in the report must come from a `ResultRow` written by the shared eval code (section 7). No ad-hoc numbers from notebooks.

## 5. Roles

Roles are **self-selected**. Each role owns a directory under `src/promptcorrect/` and is the only one who changes its interfaces (others open an issue/PR comment). Everyone writes the report section for their own part; the P3 owner also edits the report.

### Role claim board (edit the Owner column to claim a role)

| Role | Owner | Owns | Leads | Est. effort* |
|---|---|---|---|---|
| **P1 — Segmenters & infra** | Srikrishnan | `container/`, GreatLakes setup, `segmenters/`, feature cache, `slurm/`, GPU budget tracking | supports everyone | 3–4 days |
| **P2 — Data & detectors** | Shresth | `data/`, `detectors/`, COCO/LVIS records, seen/unseen split, mined real failures | RQ3 | 2–3 days |
| **P3 — Eval & oracle** | Divya | `eval/`, metrics, matching, ideal-click simulator, result tables/figures, report editing | RQ0, RQ4 | 3–4 days |
| **P4 — Perturbations & baselines** | Aman | `perturb/`, `baselines/`, sensitivity sweeps, training-data variants and ablation launches | RQ2 | 3–4 days |
| **P5 — Corrector model** | Sharvani (and Srikrishnan to split any extra work) | `corrector/`: architecture, losses, training loop | RQ1 | 6–8 days |

\*Rough coding days over the 6 weeks, excluding report writing. P5 is the heaviest and the hardest to estimate.

**How to claim a role**
1. Read the role descriptions below and talk it over in the team chat.
2. Put your name in the Owner column in a small PR (or commit directly to `main`; this is the one exception). One person per role. Two people can share a role only if the team agrees, and it must be written here.
3. Update the Status & decisions log (section 12) with the date.
4. If you later want to swap, tell the team first, then edit the table.

**AI agents: never claim, change or assume a role for a user.** Only edit the Owner column when your user explicitly tells you which role they chose. If the role is still UNCLAIMED, ask the user.

### Role descriptions (to help you choose)

**P1 — Segmenters & infra** (systems / HPC / debugging comfort)
- Builds and maintains the shared Python environment, the GreatLakes shared directory and the Slurm templates.
- Writes the SAM 3 (and SAM 2.1) `Segmenter` wrappers and the feature cache, and measures time and memory.
- Everyone's GPU runs depend on this role, so it has the most handoffs. Hit your milestones early.
- Good fit if you like Linux, clusters, PyTorch internals and unblocking people.

**P2 — Data & detectors** (data wrangling, light model use)
- Sets up COCO and LVIS, builds object records and the seen/unseen category split (hand-check the COCO<->LVIS mapping and the LVIS-val image-leakage issue).
- Wraps the independent detector (LLMDet, or Grounding DINO if LLMDet won't install) and mines real SAM 3 / detector failures.
- Leads RQ3 (unseen categories). The lightest role in coding terms, with a few annoying data details.
- Good fit if you like datasets, annotation formats and careful bookkeeping.

**P3 — Eval & oracle** (metrics, analysis, writing)
- Writes metrics (IoU, Boundary IoU, success rates, harm rate), the prediction-to-GT matching, and the ideal-click simulator.
- Owns the results table format (`ResultRow`), the figures, and the final report editing. All numbers pass through this code.
- Leads RQ0 (including the go/no-go) and RQ4 (harm rate).
- Good fit if you like experimental design, careful measurement, plotting and writing.

**P4 — Perturbations & baselines** (geometry, experiment design)
- Builds the box/point perturbation generators with normalized severity measures, the sensitivity sweeps, and the rule-based baselines (random clicks, box refit, uncertainty click).
- Builds the training-data variants (synthetic / real / mixed / matched) and launches the ablation runs.
- Leads RQ2 (synthetic -> real transfer). Much of it runs on CPU against the dummy segmenter.
- Good fit if you like geometry, data generation and designing clean experiments.

**P5 — Corrector model** (deep learning / training)
- Designs the small corrector network (error map and click head first; box head later), the losses, the dataloader and the training loop, including multi-step rollouts.
- Leads RQ1 (learned vs. simple rules). Highest effort and highest risk; depends on cached features from P1 and training data from P4.
- Good fit if you want the core modeling work and are comfortable debugging training.

### Notes
- P5's job is the heaviest. P4 builds the data variants (`train_data: synthetic | real | mixed | matched` config flag) so P5 only owns model + training loop.
- P3 and P4 both feed one RQ0 write-up (P3 = ideal-click study, P4 = sensitivity sweeps).
- Nobody should block anyone: if you need something from another role, use the dummy segmenter / fake data to keep going and agree the interface in the PR.

## 6. Timeline (6 weeks, ~2 coding days per person per week)

Everyone codes on the **same two days each week** so handoffs happen within a session. End each session by submitting Slurm jobs; read results next session.

| Week | Focus |
|---|---|
| 1 | **Demo sprint (2.5 days):** scaffold + GreatLakes setup; RQ0 preliminary numbers on ~500–1000 COCO val images; sensitivity curves; baselines vs. oracle; corrector v0 (stretch); slides. |
| 2 | Full-val RQ0 + **go/no-go (hold firmly)**; mine real failures on a COCO-train subset; feature cache. |
| 3 | Corrector v1 on synthetic errors; all baselines done. |
| 4 | RQ2 data variants; RQ3 (unseen), RQ4 (harm rate); multi-step rollout if v1 works. |
| 5 | Freeze final runs; figures; start writing. |
| 6 | Write-up and presentation. **No new experiments.** |

### Demo-sprint deliverables (proposal presentation, 6–7 min)
Exact per-person plan, gates and contingencies: [`docs/demo_sprint.md`](docs/demo_sprint.md).

1. Problem slide with a before/after failure example.
2. RQ0 failure rates (IoU < 0.5 / 0.75 / 0.9) for SAM 3 text and detector-box -> SAM.
3. Sensitivity curves (IoU vs. box shift / scale).
4. Headroom: oracle-click clicks-to-85/90 vs. box-refit and random-click baselines.
5. Corrector v0 preliminary result *if it works*; otherwise architecture + honest status.
6. Plan, go/no-go criterion, risks.

## 7. Shared interfaces (contracts)

**Full spec: [`docs/interfaces.md`](docs/interfaces.md)** (read it before touching anything that crosses roles). Once `src/promptcorrect/types.py` exists, the code and that doc must agree. Changing a contract requires agreement from all roles that consume it.

| Interface | Owner | Summary |
|---|---|---|
| ObjectRecord | P2 | `obj_id ("coco:123"), image_id, source, category_id, category_name, novelty (seen/unseen), gt_box, gt_mask (RLE), area, size_bin, thinness, n_neighbors` |
| Prompt | P4 | `box (xyxy or None), points [(x, y, label)], mask_logits, origin, perturbation`; severity via `describe(prompt, obj)` |
| Segmenter | P1 | `set_image(image_id)`, `predict(prompts, multimask) -> [SegOutput(mask_logits, iou_score, presence_score)]`, `detect_text(phrase)`, `to_full_res(logits)` |
| Cache layout | P1 | `cache/manifest.json`, `cache/features/{backend}/{image_id}.safetensors` (fp16), `cache/detections/{model}/{split}.jsonl` |
| Results row | P3 | one row per `(obj_id, method, step)`: `iou, boundary_iou`, severity fields, `latency_ms`; Parquet |
| Run config | P2 | YAML: `run_id, git_commit, seed, backend, train_data, perturbations, max_steps, splits_file` |

Global conventions: boxes are `xyxy` absolute pixels in the original image; masks are COCO RLE on disk and low-res logits (`> 0`) in memory; object IDs are strings (`coco:…` / `lvis:…`); JSONL for records, Parquet for results, safetensors for features. One implementation each of `iou`/`boundary_iou`/`match` (P3), `describe` (P4) and `Segmenter` (P1). The interface doc also lists open issues (O1–O13) that need a team decision.

## 8. Compute: GreatLakes HPC

- Course account has (per RMP): **GPU 371 h, SPGPU 562 h, Standard 4,053 h, Largemem 1,318 h** (confirm units; ~930 GPU-hours total vs ~150 planned).
- **SPGPU (A40, 48 GB)** for SAM 3. `gpu` (V100) only for small tests. **Standard** for CPU-only work (eval, perturbation generation, metrics). Don't use Largemem.
- Never run heavy work on login nodes. Use `sbatch` / `srun`. Always pass `--account=eecs542f26s001_class`. Log GPU-hours you use in the team channel.
- **Storage:** all shared data on `/scratch`, in the owner's (Srikrishnan's) scratch folder, shared with the four teammates via per-user ACLs (`setfacl`, access + default ACLs for all five uniqnames). Do **not** use group permissions (`chmod g+...`): the account `eecs542f26s001_class` is class-wide, so the group is every student.
  ```
  /scratch/eecs542f26s001_class_root/eecs542f26s001_class/srikrish/eecs542tbn/
      data/        # COCO, LVIS (read-only after download)
      cache/       # features, detections
      ckpt/        # model weights
      venv -> venv-<date>/   # shared Python 3.12 environment (slurm/setup_env.sbatch)
      src_deps/    # SAM 3 / SAM 2.1 checkouts used by the environment
      hf_cache/    # HF_HOME
      runs/        # per-run outputs, checkpoints, logs
  ```
  Scratch purges files not accessed for ~60 days. Commit small result tables/figures to `results/`. Keep code/configs only in `$HOME`.
- **Team uniqnames (for ACLs and `squeue`):** srikrish (Srikrishnan, P1), shresth (Shresth, P2), shdivya (Divya, P3), amansoni (Aman, P4), sharvani (Sharvani, P5). Access to `$PC_ROOT` is per-user ACLs (access + default) for these five; teammates also need `--x` on Srikrishnan's scratch folder. Check with `getfacl $PC_ROOT`.
- **Environment = one shared Python 3.12 venv on scratch** (`$PC_ROOT/venv`), built by `slurm/setup_env.sbatch`; details in `docs/environment.md`. GreatLakes cannot build containers (`--fakeroot` fails: no subuid mapping), so `container/` is an unused recipe. Dependency versions live in `pyproject.toml`.
- Run pattern (from the repo root):
  ```
  export PC_ROOT=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/srikrish/eecs542tbn
  source $PC_ROOT/venv/bin/activate
  export PYTHONPATH=$PWD/src PC_PATHS=greatlakes
  python scripts/<script>.py --config configs/experiments/<x>.yaml
  ```
- HF access to SAM 3 is **already granted**. Put your own `HF_TOKEN` in your shell, never in the repo. Point `HF_HOME` to scratch.
- Workflow: code locally -> push to GitHub -> `git pull` on GreatLakes -> run via Slurm.

Slurm account: `eecs542f26s001_class`. Remaining placeholder: `srikrish` (Srikrishnan's uniqname; appears in `configs/paths/greatlakes.yaml` and the paths above) — to be filled in.

## 9. Repo layout

```
configs/{paths,experiments}/   # paths/{local,greatlakes}.yaml: data/cache/ckpt/runs roots (PC_PATHS env picks one)
container/                     # promptcorrect.def + check_env.py (def unused on GreatLakes; check_env.py is used)
docs/                          # interfaces.md, demo_sprint.md, environment.md (container.md: unused)
src/promptcorrect/
    types.py  config.py        # shared contracts; paths, RunConfig, seeding
    testing.py                 # make_synthetic_objects() for CPU tests (no COCO needed)
    data/                      # P2: geometry.py (RLE/box helpers), records.py (JSONL I/O; builder is a TODO)
    segmenters/                # P1: base.py (interface), dummy.py (done), sam3.py / sam21.py (TODO), make_segmenter()
    detectors/ perturb/ baselines/ eval/ corrector/ viz/   # stubs with owner + TODO signatures
scripts/                       # thin CLI entrypoints only (no logic); download_hf.py
slurm/                         # download_data.sbatch (more templates: P1, Day 1)
tests/                         # CPU tests on DummySegmenter, no GPU (pytest)
results/                       # small CSV/PNG only (not created yet)
```

Local dev: `pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[dev]" && pytest` (see README).
`DummySegmenter(objects)` needs only `ObjectRecord`s; use `promptcorrect.testing.make_synthetic_objects()` for fake ones. Its click behaviour is documented in its module docstring. Its IoUs are meaningless scientifically; it exists to test logic.

## 10. Conventions

- Branch per person/feature (`p3/oracle-clicks`), small PRs into `main`, at least one other person skims it. Don't push directly to `main` except trivial doc fixes.
- Stay inside your role's directory. Touching another role's code -> tell them / PR comment.
- No hardcoded paths: read `configs/paths/*.yaml`. No data, weights, caches or `.sif` files in git.
- Logic lives in `src/`; `scripts/` only parse args and call into `src/`.
- Windows users: line endings must be LF (`.gitattributes` enforces it); CRLF breaks `.sbatch` files on Linux.
- Fix random seeds and log them. Each experiment is a config file + git commit hash.
- Every module should have at least a basic test that runs on the dummy segmenter on a CPU.
- Python 3.12, PyTorch (see docs/environment.md). Type hints on public functions; keep comments sparse and useful.

## 11. Rules for AI agents working in this repo

1. Read this file first. Respect the roles in section 5 (and never claim one on a user's behalf) and the decisions in section 4.
2. Do not change shared interfaces (section 7) without the team's agreement; if a change seems necessary, say so and propose it rather than editing it silently.
3. Never fabricate results or claim something was run when it wasn't. Report failures plainly.
4. Mark anything you have not verified (for example SAM 3 API behavior) as an assumption, and add it to the open-questions list when it matters to others.
5. No secrets (HF tokens, SSH keys, uniqnames beyond what's needed) in commits.
6. Don't commit large files or run heavy jobs on login nodes.
7. Prefer small, reviewable changes. Don't refactor other people's modules.

## 12. Status & open questions (update continuously)

**Next steps (read this first, 2026-11-19): [`docs/next_steps.md`](docs/next_steps.md)**: schedule (start Nov 21, freeze Dec 5, poster Dec 7), target table for RQ1/RQ4, per-role tasks, gates and the cut line.

**Status (2026-12-05, freeze):** all experiments are done and merged into `main`: P2's COCO/LVIS production and mined real failures (LVIS inventory verified by job 121373), P3's final RQ1/RQ4 table with the RQ2 rows (`results/final/`) and RQ3 on LVIS, P1's RQ2 variants, P5's corrector v1. Poster numbers and their sources: [`docs/poster_numbers.md`](docs/poster_numbers.md). Headline: v1 is safe on COCO (low harm), but its small gain does not transfer to real detector boxes or to LVIS, and training on real failures does not change that. Open: P2's evidence-only commits on `p2/lvis-production` are not merged. No more experiments.

**Known assumptions to verify:**
- ~~SAM 3 interactive point/box API works on A40.~~ **Verified 2026-10-25** (smoke test, 23/23 checks): see `docs/interfaces.md` section 3 for the measured facts (288x288 low-res logits, presence only on the text path, ~0.1 s encode, 5.8 ms per single-box decoder call and 1.9 ms per box when batched, 5 GB GPU memory; whole demo experiments take minutes of GPU time).
- Per-image feature cache size (estimate ~10 MB fp16; unmeasured). Check against scratch quota.
- LLMDet's mmdet-based install may not fit the shared environment; Grounding DINO via `transformers` is the fallback.
- COCO <-> LVIS category mapping is reviewed by P3/P5 (360 seen / 843 unseen); report the 25% COCO-overlap policy with RQ3 results.
- SAM 3 text-path Hungarian matching design (secondary setting). Note: at the default confidence 0.5 a class with 3 GT instances produced 5 detections, and the threshold changes RQ0 failure rates: decide and record the threshold used.

**Decisions log**
- 2026-12-08: **Poster follow-ups (P1), experiment 1: size-wise analysis of the frozen results** (`results/size_analysis/`, branch `p1/size-analysis`, CPU only, `scripts/p1_size_analysis.py`, code in `viz/size_analysis.py`). Small objects are genuinely harder on every source (first mask < 0.75, small vs large: GT box 36.9% vs 13.3%, Grounding DINO 72.8% vs 28.5%, SAM 3 text 54.9% vs 21.6%, LVIS GT 35.4% vs 6.7%; image-clustered bootstrap CIs in the README). v1's gain on failing masks is confined to large objects (GT +0.085, Grounding DINO +0.048, SAM 3 text +0.041; small -0.004 / -0.008 / -0.006, significantly negative on DINO, text and LVIS); the large-minus-small gap is significant in every setting. Refinement: it is a size x shape effect. Compact objects fail at similar rates at every size; the failures sit in thin objects (COCO GT small-thin 63%), and v1's gain is confined to large, non-thin objects. Near-miss masks (start IoU 0.65-0.75) get no gain at any size. Post-hoc size-gating would add only about +0.002 mean IoU on COCO GT, so a size-aware click decision mainly cuts harm. Caveats: thinness is inflated by pixelation on small masks; one seed; one step. Experiments 2 (zoom-in re-prompting), 3 (size-aware click decision) and 4 (train on LVIS-train, seen categories only, same 5,000 LVIS-val eval images) are planned under new run ids; the frozen poster numbers are not changed.
- 2026-12-04: **RQ3 (P3): corrector v1 does not help on LVIS, for seen or unseen categories.** Run `rq3_lvis_gt_0` (job 268198, commit a3ce115, 1 h 33 min on one GPU): first 5,000 LVIS-val images of P2's `p2_lvis_val_full_s0` (38,046 objects; P2's audit job 121373 passed), novelty from the P3/P5 review (25% COCO-overlap rule; 360 seen / 843 unseen categories), GT boxes, one step with logit feedback for v1 (`p5v1_train_0`, thresholds from `p5v1_calib_0`), `b3_unc_click` and the ideal click. Leakage check: none of v1's 2,988 training/calibration images is an LVIS-val image. Step 0: 18.8% of masks below 0.75 (7,165), mostly small objects. Failing masks, seen / unseen: v1 -0.011 / -0.017 (acts on 59%), uncertainty click -0.016 / -0.020, ideal click +0.100 / +0.084; harm on good masks v1 4.5% / 5.5%. v1 helps only large objects (+0.045 seen, +0.018 unseen) and hurts small and medium ones, which make up 90% of LVIS failures. Unseen minus seen v1 gain on failing masks -0.0055 (bootstrap CI -0.0109 to -0.0001): a small gap; the size-mix shift does not explain it (gap within size bins: large -0.027, medium -0.008, small -0.001). Since seen categories fail too, the LVIS result is mostly a dataset/size shift (finer LVIS masks, many small objects), not category novelty. Tables and `results.parquet` in `results/rq3_lvis_gt_0/`. Caveats: first 5,000 images, not a random sample; one seed; GT boxes only.
- 2026-12-04: **P3 checked P1's RQ2 numbers and added the variants to the final table.** Every RQ2 figure in the 2026-12-02 entry matches `results/rq2*_rq0_0/tables/harm_by_start.csv`. P3 recomputed the paired bootstrap from the committed `results.parquet` files (failing masks, missed detections counted as zero gain, 5,000 resamples) and got the same differences and CIs: real minus synthetic +0.0007 / -0.0004 / +0.0023, all CIs include zero; matched -0.0033 on SAM 3 text and mixed -0.0099 on GT boxes are significant. The step-0 IoUs are identical per object to `rq0_v1_fb_1`, so the comparison is exact, not just within-run. Over *all* objects `real` comes out slightly ahead on GT boxes (+0.0027, CI +0.0006 to +0.0048) and SAM 3 text (+0.0020, CI +0.0007 to +0.0033), because it clicks less on good masks, not because it fixes failures better. The poster claim stays **weak transfer**. `scripts/make_final_results.py` adds the rows `corrector v1 (real|matched|mixed) +fb` (real prompts only) to `results/final/headline.{csv,md}`; figures unchanged.
- 2026-12-02: P5 approved P3's reviewed LVIS mapping in `e367576` (360 seen / 843 unseen, `pipe` kept seen). Binding to official annotations passed (119862). Initial full preparation (119886) stopped on `lvis:151441`, a subpixel mast polygon rasterizing to zero pixels; the all-candidate audit (121069) found exactly one such object among 146,927 candidates. P2's fix records empty-raster exclusions without removing valid thin objects or weakening COCO validation; local suite 190 passed / 6 skipped. LVIS-only retry 121303 published a completion manifest at `$PC_ROOT/data/p2_lvis_val_full_s0/`; audit 121373 was submitted. SSH stalled during retrieval, so final counts/receipt remain unverified. Inspect those existing jobs/outputs after reconnecting; do not resubmit blindly. Details: `docs/p2_lvis_production.md`.
- 2026-12-02: **RQ2 results (P1): training on P2's mined real failures does not beat synthetic-only v1 beyond noise.** Runs `rq2{real,matched,mixed}_{train,calib,eval,rq0}_0` and samples `rq2_samples_{v}_0` (branch `p1/rq2-variants`, code commit 1b707a6; jobs 141456 / 141457 / 141458, 57 / 56 / 60 min on one A40 each, **about 2.9 GPU-hours** plus a 20-image smoke test). The runs live in P1's personal `runs_root` (`/home/srikrish/pc_runs`, class scratch is full); tables and `results.parquet` are committed under `results/rq2{real,matched,mixed}_rq0_0/` and the eval runs are in `results/runs_index.csv`. Pool = P4's 16,693 objects, clean GT box for all, plus per variant for the 4,869 mined objects: `real` the replayed Grounding DINO box, `matched` one synthetic box on the same IDs, `mixed` both. Same v1 architecture and recipe as `p5v1_*`; rq0 = one step, logit feedback, oracle + `b3_unc_click` + corrector, same step-0 masks as `rq0_v1_fb_1`. Mean IoU gain on masks starting below 0.75 (GT box / Grounding DINO / SAM 3 text; harm on good masks in brackets): synthetic-only v1 +0.017 / +0.011 / +0.006 (2.6 / 1.2 / 0.8%); `real` +0.017 / +0.009 / +0.009 (0.8 / 0.8 / 0.3%); `matched` +0.016 / +0.004 / +0.001; `mixed` +0.007 / +0.003 / +0.002 (0.2 / 0.1 / 0.1%); one ideal click +0.086 / +0.089 / +0.079. A paired bootstrap over objects (including missed detections, which dilutes the gains) puts `real` minus synthetic at +0.0007 (GT), -0.0004 (Grounding DINO), +0.0023 (SAM 3 text, CI -0.0005 to +0.0052): all include zero; `matched` is significantly lower on SAM 3 text (-0.0033) and `mixed` on GT boxes (-0.0099). Harm falls mostly because the calibrated thresholds (err, predicted-IoU) differ by variant (real 0.5/0.67, matched 0.7/0.63, mixed 0.3/0.52), so these correctors click less, not because they are more accurate. Poster claim for RQ2: **weak synthetic-to-real transfer, and replaying mined real failures does not fix it**; do not claim real data helps. Caveats: one seed per variant, no leakage check of mined failures against the calibration images, `matched` and `mixed` eval runs record `+dirty` in the index (same code commit; likely untracked job logs in the repo directory, unverified). Details: `docs/rq2_runs.md`.
- 2026-12-01: P1 merged `p3/final` (v1 on real detector boxes, final RQ1/RQ4 table `results/final/`, LVIS review evidence) into `main`. Added the RQ2 variants on branch `p1/rq2-variants` (user decision, so the team does not wait on P4): `perturb/training.py` now builds `real` / `matched` / `mixed` from P2's `RealFailurePrompts` (matched on the mined object IDs, clean GT box for every pool object), plus `scripts/p1_make_rq2_samples.py`, `scripts/p1_run_rq2.py`, `configs/paths/greatlakes_personal.yaml` (new runs go to a personal `runs_root` because the class scratch fileset is full) and `docs/rq2_runs.md`. 187 CPU tests pass (3 Windows-only failures as before); the GPU path was run on 2026-12-02 (next entry). P4 owns `perturb/training.py`: please review the PR.
- 2026-12-01: P2 production complete for COCO preparation and real-failure handoff: full train 577,832 objects; val 28,391; detector export 13,230 detections / 7,984 queries. Mining job 67031260 scored all 16,693 P4-pool objects and saved 4,869 failures (1,164 small / 2,198 medium / 1,507 large); verification job 67032404 passed all artifact, mask-IoU, prompt-hook and leakage checks. Handoff: `$PC_ROOT/runs/p2_real_dino_0/`; small receipts and shared summaries: `results/p2_real_dino_0/`. Of the failures, 3,878 occur in the original synthetic sample selection and 991 do not; matched variants must use the actual mined IDs/counts. These P2 runs used 0.981389 allocated GPU-hours. Passwordless SSH works. LVIS category-policy agreement remains pending; current handoff: `docs/p2_completion.md` (PR #11).
- 2026-11-30: **Final RQ1/RQ4 table and poster figures (P3)**: `results/final/headline.{md,csv}` and `results/final/figures/` (`gain_vs_harm.png`, `transfer.png`, `v1_by_size.png`), built by `scripts/make_final_results.py` from the committed `harm_by_start*` tables of `rq0_v1_{fb,nofb}_1` (GT / Grounding DINO / SAM 3 text boxes) and `p5v1_eval_0{,_nofb}` (perturbed boxes). CPU only; rerun it if any of those tables change. Every poster number on correction should come from `headline.csv`.
- 2026-11-30: **Corrector v1 on real detector boxes, `rq0_v1_fb_1` / `rq0_v1_nofb_1` (P3)** (jobs 67029547 / 67029548, commit c81e3fd, 16-18 min each on an A40; P5's v1 checkpoint `p5v1_train_0` epoch 25 with `p5v1_calib_0` thresholds, run through `run_rq0` so step 0 matches `demo_rq0_1` object for object; 1 step for every method; tables and figures in `results/rq0_v1_{fb,nofb}_1/`). **v1's perturbed-box gain does not transfer to real detector boxes.** Mean IoU gain on failing masks (< 0.75) with logit feedback: Grounding DINO (428) +0.010, SAM 3 text (654) +0.006, GT box (614) +0.017; best rule `b3_unc_click` +0.006 / +0.004 / +0.010; one ideal click +0.089 / +0.079 / +0.086 (P5's perturbed boxes: v1 +0.090). v1 clicks on only 26% / 19% / 49% of failing masks and harms 1.2% / 0.8% / 2.6% of good ones (rules 3-22%), so it narrowly passes the proposed go/no-go on every source, but recovers only about 8-20% of one ideal click. Without logit feedback v1 gains nothing on any source (-0.005 / -0.002 / -0.001); v0 gains +0.010 / +0.007 / +0.022 but harms 16-19% of good masks. As on clean boxes, the gain is in large objects (with feedback: Grounding DINO large +0.048, SAM 3 text large +0.041; medium and small <= 0). **The per-object results (`results.parquet`, about 1.4 MB each) are in git under `results/rq0_v1_{fb,nofb}_1/`, not in `$PC_ROOT/runs`**: the first attempt (jobs 67027574/5) failed on save because the class scratch fileset is at its file limit (1,048,576 files, shared by every team in the course; ours use about 170k), so the runs were written to shdivya's home and committed from there.
- 2026-11-30: **P3 re-ran P5's v1 evals through the shared eval code** (`eval/aggregate.py`, new `harm_by_start*` tables: before/after IoU, gain, harm, improved and `acted` share, split by start IoU < / >= 0.75, size and perturbation; tables and figures in `results/p5v1_eval_0{,_nofb}/shared_eval/`). It reproduces P5's table exactly (clean GT box, failing masks: v1 +0.0169; harm on good masks 2.84%). **Without logit feedback (`p5v1_eval_0_nofb`, the like-for-like comparison with the rules) v1 gains nothing on clean GT-box failures (-0.0002 vs best rule `b3_unc_click` +0.0088), so its clean-box gain comes from feeding the logits back**; on perturbed boxes it still gains +0.080 (best rule `b2_multimask` +0.040, harm on good masks 2.9%). v1's gain on failing masks is concentrated in large objects (clean GT with feedback: large +0.085, medium +0.008, small -0.004; ideal click +0.169 / +0.089 / +0.047). `p5v1_eval_0_nofb` ran from uncommitted code (`+dirty`). Step-0 masks are not bit-identical across runs: P5's eval sends clean and perturbed boxes to SAM 3 in one batch, RQ0 only clean boxes, and 179 of 2,937 GT-box objects get a different SAM 3 output (median IoU change 0.0001, mean IoU identical at 0.817), which is why P5 counts 611 failures vs 614 in RQ0. Compare methods within one run, not across runs.
- 2026-11-30: P2 added the complete 1,203-category semantic proposal (242 overlapping / 961 unseen candidates; all unreviewed pending P3/P5 agreement), 50 versioned semantic overrides, LVIS local image resolution, training-only preparation and real-failure mining using existing P3/P4 functions. After user login, shared access and canonical P4 input/leakage checks passed; the Great Lakes CPU suite passed 181 tests (6 skipped). Full COCO val preparation completed (28,391 retained objects), as did a 20-image GPU smoke run (32 mined failures). Full-train preparation is being retried after a tiny-box filter-order fix (182 local tests pass), and full-pool export/mining is scheduled. Actual v1 training samples cover all 80 COCO classes. Small audit manifests are in `data/`; current job/artifact status and remaining category agreement: `docs/p2_completion.md`. No production LVIS labels or final RQ3 results are claimed.
- 2026-11-26: **P5 corrector v1, `p5v1_{train,calib,eval}_0`** (job 66870895, commit 7fbf4ae, 52 min on an A40; branch `p5/corrector-v1`, `docs/p5_corrector_v1.md`, tables and figures in `results/p5v1_*`). v1 = v0's error-map U-Net + a quality head (predicted IoU of the current mask) that gates the click; trained on P4's `p4_samples_synth_0`; previous logits fed back. Quality head on held-out training images: MAE 0.085, Pearson 0.88, failure AUROC 0.94. Thresholds chosen on held-out *training* images (3,885 samples) by measuring each click's SAM 3 gain under a 5% harm limit: error 0.7, click if predicted IoU < 0.67. Eval on the 2,937 demo val objects (clean GT box + 2 P4-perturbed boxes each), every method from the same step-0 mask, one step, ideal clicks with feedback. **Clean GT box:** failing masks (611) +0.017 (v0 +0.020, best rule `b3_unc_click` +0.009, ideal +0.086); harm on good masks 2.8% (v0 16.2%, rules 12.6-23.4%); clicks on 13% of objects; net ΔIoU over all objects ~0. **Perturbed box:** failing (3,822) +0.090 (best rule `b2_multimask` +0.040, v0 +0.009, ideal +0.162); harm on good 4.5% (v0 48.6%). Proposed go/no-go passes on both sources, but the clean-box gain is small (v1 clicks on 49% of clean-box failures and harms 20% of them) and the perturbed eval boxes come from the training distribution: transfer to real detector boxes (RQ2) is untested. No-feedback eval `p5v1_eval_0_nofb` running (job 66871934). Step-0 failing count 611 vs 614 in RQ0 (same mean IoU 0.817); likely SAM 3 batch-composition noise.
- 2026-11-19: P1 merged `p3/eval` (baselines vs ideal clicks) and `p2/lvis-data-preparation` into `main` (clean merges, also with each other; only this file overlapped). Full suite on the merged result, run on Windows with CPU torch: 150 passed, 6 skipped, 2 failed (`tests/p2/test_splits_prepare.py::test_rooted_paths` and `::test_new_files_get_normal_permissions`, POSIX path/mode assertions; expected to pass on Linux, **not yet run on GreatLakes**). Plan for the last stretch (start Nov 21, freeze Dec 5): `docs/next_steps.md`. Correction to the RQ0 reading below: "missed detections dominate" holds for Grounding DINO (65.4% detected); for SAM 3 text (88.7% detected) most failures are bad masks on detected objects.
- 2026-11-16: P2 added CPU-only COCO/LVIS preparation (`data/lvis.py`, `data/prepare_rq3.py`, `scripts/prepare_p2_rq3.py`), preserving shared ObjectRecord/split formats. Excludes all LVIS-val images before optional COCO train subsampling, reuses COCO filtering/geometry for LVIS, and requires explicit reviewed novelty decisions. No final category map or production artifacts are claimed. Local metadata sanity check: 79 exact synset candidates among 1,203 LVIS categories; unmatched subclasses need semantic review with P3/P5. Real training-failure mining still needs matched-prompt provenance from P3; validation failures must not become training data. Commands and handoffs: `docs/p2_rq3.md`.
- 2026-10-25: P2 week 1 implementation prepared on `p2/week1-data-detectors`: COCO records, fixed demo split, leakage-safe split helper, Grounding DINO adapter and detection export. Official val annotations locally produced 500 images / 2,937 retained objects; CPU checks pass. GPU inference, LLMDet compatibility and full LVIS mapping remain unverified. O10 implementation proposals and reproducible commands: `docs/p2_week1.md`. Merged with the P1 scaffold on main (2026-10-25); `ObjectRecord` now has a single definition in `types.py`.
- 2026-10-25: P5 corrector v0 on `p5/corrector-skeleton` (`corrector/`, `scripts/p5_*.py`, `docs/p5_corrector_v0.md`): error-map U-Net trained on SAM 3's own errors from clean GT boxes (3,000 leakage-safe COCO train images), evaluated as corrector vs no correction on the demo val objects. **Uses no stand-ins** for other roles' code. Perturbed prompts, baselines (P4) and ideal clicks (P3) get added by importing the owners' code once it exists. **Full run done** (job 64771883, commit 0105625, 25 min on an A40, runs `demo_p5_{samples,train,eval}_0`): error-map AUROC 0.99 (FP and FN), click hit rate 0.49. On the 2,937 demo val objects, one click at threshold 0.5: mean IoU 0.817 -> 0.820; on the 614 objects starting below 0.75, 0.606 -> 0.627 and 18.2% cross 0.75; but it clicks on 100% of objects and harms 16.1% of the 2,323 objects starting at or above 0.75 (mean -0.002 there). Raising the click threshold does not create abstention (`demo_p5_eval_0_t07`/`_t08`: still 99.9% clicked; at 0.7 all +0.0045, failures +0.024, harm on good masks 14.9%), so v1 needs a learned click/abstain decision (e.g. predicted IoU gain). Then P4 baselines in the same eval.
- 2026-10-23: Timeline cut from 10 to 6 weeks, ~2 coding days/week; scope reduced to RQ0–RQ4 (stretch list in section 3).
- 2026-10-23: Singularity container instead of a shared conda env; built locally (WSL2) if rootless build on GreatLakes isn't available.
- 2026-10-25: SAM 3 smoke test passed on an A40. (Correction, see the RQ0 ceiling entry below: the 0.91-0.94 seen on three large smoke-test objects was optimistic; over all 2,937 demo objects a clean GT box gives mean IoU 0.817.) Ideal clicks are not always monotone: on a truncated person box IoU went 0.144 -> 0.705 -> 0.407 -> 0.865, so the oracle simulator should report the best-so-far and harm rate matters. `Sam3Segmenter` implemented (`segmenters/sam3.py`).
- 2026-10-25: **Provisional ceiling measurement (GT box -> SAM 3, 2,937 objects in 487 COCO val images).** A one-off run by P1 with a throwaway runner; that RQ0 tooling (matching, ideal clicks, result tables, figures) is P3's area, so it was removed from `main` (it remains in git history, commits 61c3f0a, 88ea758, 2419b49). Mean IoU 0.817; 3.7% of objects below IoU 0.5, 20.9% below 0.75, 70.1% below 0.9, so 0.9 is not a usable failure bar on COCO polygon GT (use 0.5 and 0.75). Small objects fail most (36.9% below 0.75 vs 17.6% medium, 13.3% large). SAM 3's predicted IoU averages 0.904 vs a real 0.817. Ideal clicks added to the GT box: mean IoU 0.817 -> 0.855 after 5 clicks; on the 614 objects below 0.75 it goes 0.606 -> 0.707. The detector-based sources were not run. Treat these numbers as provisional until P3's pipeline reproduces them. **Superseded by the `demo_rq0_1` entry below** (step-0 numbers reproduced exactly; the click numbers changed).
- 2026-10-25: SAM 3's small-hole filling cannot run on GreatLakes (its Triton helper needs `Python.h`, absent from the system Python); it failed silently on every call, so no result so far includes it. `Sam3Segmenter` now disables it explicitly (`fill_small_holes=False`). Keep it off everywhere so all methods are compared on identical masks.
- 2026-10-25: GreatLakes cannot build containers (`singularity build --fakeroot`: "no valid mapping entry found"). Decision: use ONE shared Python 3.12 venv at `$PC_ROOT/venv` built by `slurm/setup_env.sbatch` from `pyproject.toml` plus pinned torch/SAM versions (`docs/environment.md`). The container recipe stays in the repo, unused; a GitHub Actions image build is a possible later option.
- 2026-10-23: Shared data lives on `/scratch` in a group-writable directory.
- 2026-10-23: Roles are self-selected via the claim board in section 5 (now claimed; see the board). Srikrishnan is doing the initial GreatLakes/container setup and repo scaffold for the whole team.
- 2026-10-23: Shared formats written up in `docs/interfaces.md` (draft v0.1, from `CV_Project_Revised_Plan.pdf`). Open issues O1–O13 there need team decisions; the revised plan's 10-week schedule is ignored in favour of section 6 here.
- 2026-10-25: P4 (Aman) on branch `p4`: box perturbations (shift/scale/truncate, `perturb/box.py`), `describe()` (`perturb/severity.py`; O3 decided, O4 accepted, `docs/interfaces.md` v0.3), rule baselines b1/b2/b3 (`baselines/rules.py`), sensitivity sweep + baselines-vs-oracle runner (`perturb/sweep.py`, `scripts/run_sensitivity.py`) and figures. CPU tests on the dummy pass; **not yet run on SAM 3**. Commands and baseline assumptions: `docs/p4_week1.md`.
- 2026-10-25: **Sensitivity sweep `demo_sens_1` (job 64788454, run by P1 with P4's code).** The GT box perturbed by shift / scale / truncate, 200 COCO val images, 1,390 objects, 25,020 prompts, 299 s on an A40 (about 110 s of one-time warm-up, then 0.9 s per image; the whole 487-image set takes about 10 minutes, so the earlier 85-minute estimate was wrong). Mean IoU: clean box 0.813 (22.7% below 0.75 on this subset); box shifted by 10% of its size 0.770 (29.5% below 0.75), by 20% 0.627 (56.1%), by 30% 0.416 (83.7%); box shrunk by 20% 0.681 (53.2%) but enlarged by 25% 0.753 (32.9%); 20% cut off one side 0.661 (60.9%). At the same box overlap, truncation hurts more than shifting (box IoU 0.8-0.9: 0.711 vs 0.795): what matters is whether the box cuts off part of the object. Figures in `$RUNS_ROOT/demo_sens_1/figures/`. Baselines vs ideal clicks not run. Note: `segmenters/base.py` now imports torch only for type checking, so plot and summary scripts no longer load PyTorch.
- 2026-10-25: P3 (Divya) decided O11/O12 and fixed the `iou`/`boundary_iou`/`match` contracts (`docs/interfaces.md` v0.2). `eval/metrics.py` and `eval/methods.py` added with CPU tests. O1 settled; O4 waits on P4.
- 2026-10-25: P3 added `match()`, the ideal-click simulator (RITM rule, previous logits fed back) and the RQ0 runner (`eval/rq0.py`, `scripts/run_rq0.py`). `ResultRow` gained optional `n_points`, `detected`, `det_score`, `pred_iou`; rows are unique per (obj_id, prompt_origin, pert_type, pert_level, method, step).
- 2026-10-25: **RQ0 demo run `demo_rq0_1` (P3)** (job 64784067, commit e2d1e73, 46 min on an A40, 2,937 objects in 487 COCO val images; tables and figures in `results/demo_rq0_1/`, index `results/runs_index.csv`). GT box -> SAM 3 reproduces P1's provisional run exactly per object (IoU and predicted IoU): mean 0.817, 3.7% below 0.5, 20.9% below 0.75, small objects worst (36.9% below 0.75). Real prompts (missed objects count as IoU 0): Grounding DINO boxes (thr 0.35) detect 65.4%, mean IoU 0.529, 49.1% below 0.75; SAM 3 text boxes / masks (thr 0.5) detect 88.7% / 88.8%, mean 0.711 / 0.714, 33.5% / 32.9% below 0.75. Once detected, masks are nearly as good as from the GT box (0.801-0.809 vs 0.817), so **for Grounding DINO missed detections dominate end-to-end failure** (for SAM 3 text, which detects 88.7%, bad masks on detected objects dominate), above all for small objects (Grounding DINO finds 42.9%). SAM 3 overestimates its IoU by 0.09-0.12 on every source. Ideal clicks (RITM rule, previous logits fed back), best so far after 5 clicks: GT box 0.817 -> 0.884 (P1's version gave 0.855); on the 614 GT-box failures (< 0.75) 0.606 -> 0.785, but 70.5% never reach 0.85 and 88.1% never reach 0.90 within 5 clicks (NoC@85 = 5.0 there, a lower bound). Clicks lower the final IoU for 1.7-2.6% of objects. The detection thresholds are not yet agreed (see the open questions).
- 2026-10-26: **Baselines vs ideal clicks, `demo_rq0_baselines_1` (P3)** (job 64792485, commit 99a719b, 60 min on an A40, same 2,937 objects and step-0 masks as `demo_rq0_1`; tables and figures in `results/demo_rq0_baselines_1/`). Every method starts from the same box mask, gets 5 steps, and does not feed the previous logits back (P4's rules never do, so the oracle here does not either). **No rule baseline improves failing masks**: on the 614 GT-box failures (< 0.75), raw IoU after 5 steps is 0.605 uncertainty click (peak 0.619 at step 2), 0.603 multimask, 0.580 box refit, 0.561 random click, vs 0.606 at the start; ideal clicks reach 0.669 after 1 and 0.708 after 5. Same picture for Grounding DINO and SAM 3 text boxes. Over all objects the rules lower the final IoU for many masks (harm rate: random 44-49%, uncertainty click 35-37%, multimask 14-20%, box refit 4-19%; ideal clicks 7-9%). Feeding the previous logits back matters for ideal clicks: on GT-box failures, best-so-far after 5 clicks is 0.740 without vs 0.785 with (`demo_rq0_1`). Like-for-like with corrector v0 (which also does not feed logits back): one ideal click 0.669 vs v0's 0.627 from 0.606, so v0 recovers about a third of the first click's gain.
- 2026-11-21: **P4 synthetic training samples for corrector v1, `p4_samples_synth_0`** (job 66550980, commit a65264c, 16 min on an A40; branch `p4`, PR to `main` pending P5's review of the small `corrector/samples.py` hook). Same 3,000 leakage-safe COCO train images and sample format as `demo_p5_samples_0` (2,988 have objects after filtering), at most 8 objects per image: each object gives its clean GT box plus 2 random shift / scale / truncate boxes (`perturb/training.py`), so 13,005 objects x 3 = **39,015 samples** (2.1 GB on disk, about 5 GB in memory). The crop window and box channel follow the *prompt* box, not the GT box. `meta.jsonl` records `prompt_id`, the perturbation (`pert_type`, `pert_level`, `pert_dir`, `clipped`) and its `describe()` severity. 20-image check (`p4_samples_synth_test`, job 66544901): mean mask IoU clean 0.818 (RQ0: 0.817), scale 0.582, truncate 0.623, shift 0.402. `real` / `mixed` / `matched` variants wait for P2's mined failures.

## 13. Keeping this file current

- Anyone who learns something that other people (or their agents) need — an API quirk, a path, a changed decision, a finished milestone — adds a line to section 12 (or edits the relevant section) in a small PR. Bump the "Last updated" date.
- Keep it short and factual. Long explanations go in `docs/`, linked from here.
- Role owners keep their own row and section up to date.
