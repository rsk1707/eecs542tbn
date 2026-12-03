"""Training-data variants for the corrector (`RunConfig.train_data`). Owner: P4.

The corrector's samples (P5's `corrector/samples.py`) are frozen-segmenter states for one prompt each. This
module decides *which prompts* an object contributes, so P5's generator stays variant-agnostic:

  synthetic  the clean GT box (optional) plus `n_perturbed` random shift / scale / truncate boxes from
             `sample_perturbation` (levels drawn from TRAIN_RANGES; one random type per box)
  real       the clean GT box, plus for every object P2 mined as a real failure (`real.failures`) the detector box
             that failed, replayed exactly (P2's `RealFailurePrompts`)
  matched    the same objects as `real`, but with `n_perturbed` synthetic boxes instead of the real one
  mixed      real + matched: both the real box and the synthetic boxes of every mined object

`real`, `matched` and `mixed` share the clean-box samples of all objects and differ only in the extra prompts of
the mined objects, so the comparison isolates where the wrong boxes come from (RQ2). The clean boxes matter: they
are the good masks the corrector must learn to leave alone (RQ4). The object pool is the caller's records
(use `max_objects_per_image=None` to keep every mined failure).

Prompts are drawn from `object_rng(seed, obj_id, "train")`, so an object's prompts do not depend on which
other objects or images were processed. Every sample's metadata records the perturbation and its severity
via `describe()`, the same function the sweep and RQ2 use.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from promptcorrect.perturb.box import TYPES, object_rng, perturbation_fields, sample_perturbation
from promptcorrect.perturb.severity import describe, severity_columns
from promptcorrect.types import ObjectRecord, Prompt

TRAIN_DATA = ("synthetic", "real", "mixed", "matched")

# prompt_fn(record, all records of its image) -> prompts for that object
PromptFn = Callable[[ObjectRecord, list[ObjectRecord]], list[Prompt]]


def synthetic_prompts(rec: ObjectRecord, seed: int = 0, n_perturbed: int = 1, include_clean: bool = True,
                      types: tuple[str, ...] = TYPES, ranges: dict | None = None) -> list[Prompt]:
    """The clean GT box (if `include_clean`) followed by `n_perturbed` random perturbations of it."""
    hw = tuple(rec.gt_mask["size"])
    rng = object_rng(seed, rec.obj_id, "train")
    prompts = [Prompt(box=[float(v) for v in rec.gt_box], origin="gt")] if include_clean else []
    prompts += [sample_perturbation(rec.gt_box, hw, rng, types, ranges) for _ in range(n_perturbed)]
    return prompts


def make_prompt_fn(train_data: str = "synthetic", real=None, **kwargs) -> PromptFn:
    """Prompt generator for one `train_data` variant. kwargs go to `synthetic_prompts`.

    `real` is P2's `RealFailurePrompts` (or anything with a `.failures` dict keyed by obj_id that is callable
    like a prompt_fn); required for real / matched / mixed. `n_perturbed` defaults to 1, the count of `real`.
    """
    if train_data not in TRAIN_DATA:
        raise ValueError(f"unknown train_data {train_data!r}; expected one of {TRAIN_DATA}")
    if train_data == "synthetic":
        return lambda rec, objs: synthetic_prompts(rec, **kwargs)
    if real is None:
        raise ValueError(f"train_data={train_data!r} needs real=RealFailurePrompts(...) (P2's mined failures)")
    include_clean = kwargs.pop("include_clean", True)

    def prompt_fn(rec: ObjectRecord, objs: list[ObjectRecord]) -> list[Prompt]:
        prompts = [Prompt(box=[float(v) for v in rec.gt_box], origin="gt")] if include_clean else []
        if rec.obj_id in real.failures:
            if train_data in ("real", "mixed"):
                prompts += real(rec, objs)
            if train_data in ("matched", "mixed"):
                prompts += synthetic_prompts(rec, include_clean=False, **kwargs)
        return prompts

    return prompt_fn


def sample_meta(prompt: Prompt, rec: ObjectRecord, neighbors: list[ObjectRecord],
                mask_cache: dict[str, np.ndarray] | None = None) -> dict:
    """Per-sample metadata: the perturbation (pert_type, pert_level, pert_dir, clipped) and its severity
    (box_iou_in, coverage, contamination, delta_*), JSON-safe (NaN only for point-only prompts)."""
    return {**perturbation_fields(prompt),
            **severity_columns(describe(prompt, rec, neighbors, mask_cache=mask_cache))}


class SeverityMeta:
    """`extra_meta` for P5's `generate_samples`: `sample_meta` with a GT-mask cache that is emptied whenever
    the image changes, so memory stays at one image's masks."""

    def __init__(self):
        self._image_id, self._cache = None, {}

    def __call__(self, prompt: Prompt, rec: ObjectRecord, neighbors: list[ObjectRecord]) -> dict:
        if rec.image_id != self._image_id:
            self._image_id, self._cache = rec.image_id, {}
        return sample_meta(prompt, rec, neighbors, self._cache)


class VariantMeta(SeverityMeta):
    """`extra_meta` for the real / matched / mixed variants: severity from `describe()` for clean and synthetic
    prompts, P2's stored mining provenance for real ones. Every row gets the same perturbation columns plus
    `prompt_source` (gt / synthetic / real)."""

    def __init__(self, real):
        super().__init__()
        self.real = real

    def __call__(self, prompt: Prompt, rec: ObjectRecord, neighbors: list[ObjectRecord]) -> dict:
        if prompt.origin in ("gt", "perturbed"):
            return {**super().__call__(prompt, rec, neighbors),
                    "prompt_source": "gt" if prompt.origin == "gt" else "synthetic"}
        return {**perturbation_fields(prompt), **self.real.extra_meta(prompt, rec, neighbors), "prompt_source": "real"}
