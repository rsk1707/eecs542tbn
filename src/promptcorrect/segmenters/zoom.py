"""ZoomSegmenter: re-prompt a frozen segmenter on a zoomed-in crop around the prompt box. Owner: P1.

Poster follow-up 2. SAM 3 sees the whole image at a fixed input size, so a small object gets few pixels. This wrapper
crops a square window around the prompt, encodes the crop (SAM 3's own `set_image_array`), runs the decoder in the
crop frame and pastes the result back, so everything outside the wrapper still works in original-image coordinates.
It adds no new model and no new interface: it is a `Segmenter` built on another `Segmenter`.

Contract differences from the plain segmenter (read before using it in an eval):

* `SegOutput.mask_logits` of a **zoomed** prompt is the logits at the *original image size* [H, W] (pasted into a
  canvas of -32 outside the window), not 288 x 288. `to_full_res` passes (H, W) tensors through, and every caller
  treats `mask_logits` as opaque and feeds it back as `Prompt.mask_logits`, which the wrapper maps back into
  whichever window the next prompt uses. A prompt that is **not** zoomed returns the inner segmenter's native
  low-res logits unchanged, so those results are bit-identical to the plain segmenter.
* The window depends on the prompt box (and on clicks that fall outside it), so the mask frame changes with the box.
* Window = square of side max(longest box side x (1 + 2 context), min_side), centred on the box, shifted to stay inside
  the image. If the side is larger than min(H, W) / min_zoom the prompt is not zoomed (the crop would barely
  magnify). Points outside the window grow it to cover box and points; if that is too large, no zoom.
* Cost: one extra encoder pass per distinct window (about 0.1 s on an A40; last `cache_size` windows are kept), so the
  box-then-click sequence of one object encodes once as long as the clicks fall inside the window.
* Text detection and prompts without a box use the full image (plain behaviour).

The inner segmenter must offer `load_image(image_id)`, `set_image_array(img)`, `get_state()`, `set_state(state)`,
`predict`, `detect_text`, `to_full_res` (`Sam3Segmenter` does). `Sam3Segmenter.get_state/set_state` keep an encoded
image around without re-encoding.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from promptcorrect.segmenters.base import Segmenter
from promptcorrect.types import Prompt, SegOutput, TextDetection

NEG = -32.0  # SAM's clamp for "certainly background"; fills the canvas outside the window

Window = tuple[int, int, int]  # (x0, y0, side) in original-image pixels


class ZoomSegmenter(Segmenter):
    backend = "zoom"

    def __init__(self, inner, context: float = 0.5, min_side: int = 128, min_zoom: float = 1.25,
                 cache_size: int = 3, low_res: int = 288):
        self.inner = inner
        self.context, self.min_side, self.min_zoom = context, min_side, min_zoom
        self.cache_size, self.low_res = cache_size, low_res
        self._img: Image.Image | None = None
        self._hw = (0, 0)
        self._full = None                       # encoded full image (lazy)
        self._crops: OrderedDict[Window, object] = OrderedDict()
        self.n_encodes = 0
        self.n_zoomed = 0
        self.n_plain = 0
        self.last_window: Window | None = None

    # -- image ---------------------------------------------------------------------------------
    def set_image(self, image_id: int) -> None:
        self.set_image_array(self.inner.load_image(image_id))

    def set_image_array(self, image: Image.Image | np.ndarray) -> None:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        self._img = image.convert("RGB")
        self._hw = (self._img.height, self._img.width)
        self._full, self._crops = None, OrderedDict()
        self.last_window = None

    def _require_image(self) -> Image.Image:
        if self._img is None:
            raise RuntimeError("call set_image() / set_image_array() first")
        return self._img

    def _use(self, win: Window | None) -> None:
        """Make the inner segmenter's current image the full image (None) or the crop `win`, encoding if needed."""
        img = self._require_image()
        if win is None:
            if self._full is None:
                self.inner.set_image_array(img)
                self._full = self.inner.get_state()
                self.n_encodes += 1
            self.inner.set_state(self._full)
            return
        if win in self._crops:
            self._crops.move_to_end(win)
        else:
            x0, y0, s = win
            self.inner.set_image_array(img.crop((x0, y0, x0 + s, y0 + s)))
            self._crops[win] = self.inner.get_state()
            self.n_encodes += 1
            while len(self._crops) > self.cache_size:
                self._crops.popitem(last=False)
        self.inner.set_state(self._crops[win])

    # -- window --------------------------------------------------------------------------------
    def _fit(self, x0: float, y0: float, x1: float, y1: float) -> Window | None:
        H, W = self._hw
        side = max(max(x1 - x0, y1 - y0) * (1 + 2 * self.context), self.min_side)
        s = int(math.ceil(side))
        if s * self.min_zoom > min(H, W):
            return None
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        return (int(np.clip(round(cx - s / 2), 0, W - s)), int(np.clip(round(cy - s / 2), 0, H - s)), s)

    def window_for(self, p: Prompt) -> Window | None:
        """The crop used for this prompt, or None for the full image."""
        if p.box is None:
            return None
        H, W = self._hw
        bx0, by0, bx1, by1 = (float(np.clip(p.box[0], 0, W)), float(np.clip(p.box[1], 0, H)),
                              float(np.clip(p.box[2], 0, W)), float(np.clip(p.box[3], 0, H)))
        win = self._fit(bx0, by0, bx1, by1)
        if win is None or not p.points:
            return win
        x0, y0, s = win
        if all(x0 <= x < x0 + s and y0 <= y < y0 + s for x, y, _ in p.points):
            return win
        xs = [bx0, bx1, *[float(np.clip(x, 0, W)) for x, _, _ in p.points]]
        ys = [by0, by1, *[float(np.clip(y, 0, H)) for _, y, _ in p.points]]
        return self._fit(min(xs), min(ys), max(xs), max(ys))

    # -- frames --------------------------------------------------------------------------------
    def _paste(self, low: torch.Tensor, win: Window) -> torch.Tensor:
        """Crop-frame logits -> logits [H, W] with -32 outside the window (inner must be on `win`)."""
        x0, y0, s = win
        H, W = self._hw
        canvas = torch.full((H, W), NEG, dtype=torch.float32)
        canvas[y0:y0 + s, x0:x0 + s] = self.inner.to_full_res(low).detach().float().cpu()
        return canvas

    def _to_low(self, logits: torch.Tensor | None, win: Window | None) -> torch.Tensor | None:
        """Previous logits (any frame we hand out) -> the inner segmenter's low-res mask input for window `win`."""
        if logits is None:
            return None
        H, W = self._hw
        if tuple(logits.shape) == (self.low_res, self.low_res):
            return logits
        if tuple(logits.shape) != (H, W):
            raise ValueError(f"mask_logits must be {self.low_res}x{self.low_res} or {H}x{W}, got {tuple(logits.shape)}")
        x = logits.detach().float()
        if win is not None:
            x0, y0, s = win
            x = x[y0:y0 + s, x0:x0 + s]
        x = F.interpolate(x[None, None], size=(self.low_res, self.low_res), mode="bilinear", align_corners=False)[0, 0]
        return x.clamp(NEG, -NEG)

    # -- interface -----------------------------------------------------------------------------
    def predict(self, prompts: list[Prompt], multimask: bool = False) -> list[SegOutput]:
        self._require_image()
        wins = [self.window_for(p) for p in prompts]
        outs: list[SegOutput | None] = [None] * len(prompts)

        plain = [i for i, w in enumerate(wins) if w is None]
        if plain:  # one batched call: the inner segmenter batches box-only prompts
            self._use(None)
            ps = [replace(prompts[i], mask_logits=self._to_low(prompts[i].mask_logits, None)) for i in plain]
            for i, o in zip(plain, self.inner.predict(ps, multimask)):
                outs[i] = o
            self.n_plain += len(plain)

        for i, (p, win) in enumerate(zip(prompts, wins)):
            if win is None:
                continue
            x0, y0, s = win
            self._use(win)
            box = None
            if p.box is not None:
                box = [float(np.clip(p.box[0] - x0, 0, s)), float(np.clip(p.box[1] - y0, 0, s)),
                       float(np.clip(p.box[2] - x0, 0, s)), float(np.clip(p.box[3] - y0, 0, s))]
            q = replace(p, box=box, points=[(x - x0, y - y0, l) for x, y, l in p.points],
                        mask_logits=self._to_low(p.mask_logits, win))
            o = self.inner.predict([q], multimask)[0]
            full = SegOutput(mask_logits=self._paste(o.mask_logits, win), iou_score=o.iou_score,
                             presence_score=o.presence_score)
            if o.alt_logits is not None:
                full.alt_logits = torch.stack([self._paste(a, win) for a in o.alt_logits])
                full.alt_ious = o.alt_ious
            outs[i] = full
            self.last_window = win
            self.n_zoomed += 1
        return outs  # type: ignore[return-value]

    def to_full_res(self, logits: torch.Tensor) -> torch.Tensor:
        if tuple(logits.shape) == self._hw:
            return logits
        self._use(None)  # a native low-res tensor comes from an unzoomed prompt
        return self.inner.to_full_res(logits)

    def detect_text(self, phrase: str, *args, **kwargs) -> list[TextDetection]:
        self._use(None)
        return self.inner.detect_text(phrase, *args, **kwargs)


def build_sam3_backend(backend: str, image_dirs, **zoom_kwargs):
    """`sam3` -> plain `Sam3Segmenter`; `zoom` -> the same model wrapped in `ZoomSegmenter` (default zoom settings
    of `scripts/p1_run_zoom.py`). Used by the sample / calibration / evaluation scripts' `--backend` flag."""
    if backend not in ("sam3", "zoom"):
        raise ValueError(f"backend must be 'sam3' or 'zoom', got {backend!r}")
    from promptcorrect.segmenters.sam3 import Sam3Segmenter

    inner = Sam3Segmenter(image_dirs=list(image_dirs), track_presence=False)
    return inner if backend == "sam3" else ZoomSegmenter(inner, **zoom_kwargs)
