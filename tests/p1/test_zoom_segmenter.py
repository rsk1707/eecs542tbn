"""ZoomSegmenter (CPU): window geometry, coordinate and logit mapping, caching, fallback to the full image."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from promptcorrect.segmenters.zoom import NEG, ZoomSegmenter
from promptcorrect.types import Prompt, SegOutput

H, W, LOW = 300, 400, 288
OBJ = (200, 100, 230, 130)  # bright 30 x 30 square in an otherwise dark image


def _image() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[OBJ[1]:OBJ[3], OBJ[0]:OBJ[2]] = 255
    return img


class FakeInner:
    """Stands in for Sam3Segmenter: segments 'bright pixels inside the box' of whatever image it holds, 288 x 288 low-res."""

    def __init__(self):
        self.img = None
        self.calls: list[Prompt] = []
        self.n_set_image = 0

    def load_image(self, image_id):
        return Image.fromarray(_image())

    def set_image_array(self, image):
        self.img = np.asarray(image)
        self.n_set_image += 1

    def get_state(self):
        return self.img

    def set_state(self, state):
        self.img = state

    def predict(self, prompts, multimask=False):
        outs = []
        for p in prompts:
            self.calls.append(p)
            h, w = self.img.shape[:2]
            m = np.zeros((h, w), bool)
            x0, y0, x1, y1 = [int(round(v)) for v in p.box]
            m[y0:y1, x0:x1] = self.img[y0:y1, x0:x1, 0] > 127
            low = F.interpolate(torch.from_numpy(m.astype(np.float32) * 20 - 10)[None, None], size=(LOW, LOW),
                                mode="bilinear", align_corners=False)[0, 0]
            out = SegOutput(mask_logits=low, iou_score=0.9)
            if multimask:
                out.alt_logits, out.alt_ious = torch.stack([low, low - 1, low + 1]), torch.tensor([0.9, 0.8, 0.7])
            outs.append(out)
        return outs

    def to_full_res(self, logits):
        h, w = self.img.shape[:2]
        if tuple(logits.shape) == (h, w):
            return logits
        return F.interpolate(logits[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]

    def detect_text(self, phrase, *a, **k):
        return []


def _zoom(**kw):
    z = ZoomSegmenter(FakeInner(), **{"min_side": 64, **kw})
    z.set_image(1)
    return z


def _iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def test_zoomed_prompt_maps_box_and_returns_full_resolution_logits():
    z = _zoom()
    box = [190.0, 90.0, 240.0, 140.0]
    out = z.predict([Prompt(box=box)])[0]
    x0, y0, s = z.last_window
    assert s == 100 and (x0, y0) == (165, 65)  # side = 50 * (1 + 2 * 0.5), centred on (215, 115)
    sent = z.inner.calls[0]
    assert sent.box == [box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0]
    assert z.inner.img.shape[:2] == (s, s)  # the inner segmenter encoded the crop
    assert tuple(out.mask_logits.shape) == (H, W) and tuple(z.to_full_res(out.mask_logits).shape) == (H, W)
    mask = out.mask_logits.numpy() > 0
    gt = np.zeros((H, W), bool)
    gt[OBJ[1]:OBJ[3], OBJ[0]:OBJ[2]] = True
    assert _iou(mask, gt) > 0.9
    outside = np.ones((H, W), bool)
    outside[y0:y0 + s, x0:x0 + s] = False
    assert (out.mask_logits.numpy()[outside] == NEG).all()


def test_points_are_shifted_and_previous_logits_are_mapped_into_the_new_frame():
    z = _zoom()
    box = [190.0, 90.0, 240.0, 140.0]
    first = z.predict([Prompt(box=box)])[0]
    x0, y0, _ = z.last_window
    second = z.predict([Prompt(box=box, points=[(210.0, 110.0, 1)], mask_logits=first.mask_logits)])[0]
    sent = z.inner.calls[1]
    assert sent.points == [(210.0 - x0, 110.0 - y0, 1)]
    assert tuple(sent.mask_logits.shape) == (LOW, LOW)
    c = LOW * (215 - x0) // 100  # the object centre in the 288 x 288 mask input
    assert sent.mask_logits[c, c] > 0 and sent.mask_logits[0, 0] < 0
    assert z.n_encodes == 1 and z.inner.n_set_image == 1  # same window: encoded once, then cached
    assert tuple(second.mask_logits.shape) == (H, W)


def test_point_outside_the_window_grows_it_or_falls_back_to_the_full_image():
    z = _zoom()
    box = [190.0, 90.0, 240.0, 140.0]
    near = z.window_for(Prompt(box=box, points=[(275.0, 170.0, 1)]))  # outside the 100-px window
    assert near is not None and near[2] > 100 and 275 < near[0] + near[2] and 170 < near[1] + near[2]
    assert z.window_for(Prompt(box=box, points=[(10.0, 10.0, 1)])) is None  # needs most of the image: no zoom


def test_unzoomed_prompts_return_the_inner_output_unchanged():
    z = _zoom()
    big = [20.0, 20.0, 380.0, 280.0]
    out = z.predict([Prompt(box=big)])[0]
    assert z.window_for(Prompt(box=big)) is None and tuple(out.mask_logits.shape) == (LOW, LOW)
    assert z.inner.calls[0].box == big and z.n_plain == 1 and z.n_zoomed == 0
    assert tuple(z.to_full_res(out.mask_logits).shape) == (H, W)
    assert z.window_for(Prompt(points=[(5.0, 5.0, 1)])) is None  # no box: plain
    # full-resolution logits handed back to an unzoomed prompt become a 288 x 288 mask input
    zout = z.predict([Prompt(box=[190.0, 90.0, 240.0, 140.0])])[0]
    z.predict([Prompt(box=big, mask_logits=zout.mask_logits)])
    assert tuple(z.inner.calls[-1].mask_logits.shape) == (LOW, LOW)


def test_window_stays_inside_the_image_and_respects_min_side():
    z = _zoom(min_side=128)
    x0, y0, s = z.window_for(Prompt(box=[0.0, 0.0, 10.0, 10.0]))
    assert (x0, y0) == (0, 0) and s == 128  # 10 px box -> min_side
    x0, y0, s = z.window_for(Prompt(box=[395.0, 295.0, 400.0, 300.0]))
    assert x0 + s == W and y0 + s == H
    x0, y0, s = z.window_for(Prompt(box=[-30.0, -20.0, 60.0, 40.0]))  # perturbed box may leave the image
    assert x0 >= 0 and y0 >= 0


def test_multimask_outputs_are_pasted_too_and_cache_is_bounded():
    z = _zoom(cache_size=2)
    o = z.predict([Prompt(box=[190.0, 90.0, 240.0, 140.0])], multimask=True)[0]
    assert tuple(o.alt_logits.shape) == (3, H, W) and o.alt_ious.shape == (3,)
    for dx in (0, 60, 120):
        z.predict([Prompt(box=[10.0 + dx, 10.0, 60.0 + dx, 60.0])])
    assert len(z._crops) == 2 and z.n_encodes == 4


def test_a_new_image_resets_the_cache():
    z = _zoom()
    z.predict([Prompt(box=[190.0, 90.0, 240.0, 140.0])])
    z.set_image(2)
    assert not z._crops and z._full is None
    with pytest.raises(ValueError):
        z.predict([Prompt(box=[190.0, 90.0, 240.0, 140.0], mask_logits=torch.zeros(10, 10))])


def test_ideal_click_simulator_runs_through_the_wrapper_with_logit_feedback():
    from promptcorrect.eval.oracle_clicks import run_oracle

    z = _zoom()
    gt = np.zeros((H, W), bool)
    gt[OBJ[1]:OBJ[3] + 6, OBJ[0]:OBJ[2] + 6] = True  # slightly larger than what the fake segments, so clicks are proposed
    tr = run_oracle(z, Prompt(box=[190.0, 90.0, 240.0, 140.0]), gt, max_clicks=2, use_prev_mask=True)
    assert len(tr.ious) == 3 and all(0 <= v <= 1 for v in tr.ious)
    assert z.n_encodes == 1  # box, click 1 and click 2 all fit the same window
    assert all(tuple(c.mask_logits.shape) == (LOW, LOW) for c in z.inner.calls[1:])


def test_build_backend_rejects_unknown_name():
    from promptcorrect.segmenters.zoom import build_sam3_backend

    with pytest.raises(ValueError):
        build_sam3_backend("sam21", [])
