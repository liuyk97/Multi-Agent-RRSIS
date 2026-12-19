"""Region association, selective reinspection and reconstruction with SAM 3."""

import cv2
import numpy as np

from .prompts import category, prompts


def _clustered(areas, centers):
    """At least two neighbors among regions with eight or more pixels."""
    packed = np.zeros(len(areas), bool)
    ids = np.flatnonzero(areas >= 8)
    radii = np.sqrt(areas[ids].astype(float))
    xy = centers[ids]
    for start in range(0, len(ids), 256):
        batch = slice(start, start + 256)
        delta = xy[batch, None] - xy[None]
        dist2 = np.einsum("ijk,ijk->ij", delta, delta)
        near = dist2 < (radii[batch, None] + radii[None]) ** 2
        packed[ids[batch]] = near.sum(axis=1) >= 3  # Includes the region itself.
    return packed


def _traffic(visual, driving, cue, areas, centers):
    road, lot = cue("road"), cue("parking lot")
    street, spaces = cue("street"), cue("parking spaces")
    d1, d2 = road - lot, street - spaces
    if driving:
        initial = visual & ((d1 + d2) / 2 > 0.5)
        if not initial.any():
            return visual
        conflict = (d1 > 0.5) != (d2 > 0.5)
        check = initial & conflict & (np.maximum(lot, spaces) > 0.5)
        if not check.any():
            return initial
        revised = initial & (~check | (cue("road markings", 12) > 0.5))
        return revised if revised.any() else initial

    # For parked vehicles, skip prompts whose answers cannot affect exclusion.
    packed = _clustered(areas, centers)

    def exclude(markings, driveway):
        contrast = (road + street + markings - lot - spaces - driveway) / 3
        return contrast - 0.25 * packed > 0.75

    possible = visual & ((d1 > 0.5) | (d2 > 0.5)) & exclude(1.0, 0.0)
    if possible.any():
        lines = cue("road markings", 12)
        if (possible & exclude(lines, 0.0)).any():
            kept = visual & ~(possible & exclude(lines, cue("driveway")))
            if kept.any():
                return kept
    return visual


def segment_foreground(text, masks, context):
    """Match (semantic, strong union, loose union) masks in prompt order."""
    label = category(text)
    surface = label in ("road", "impervious surface", "sidewalk", "bikeway")
    semantic, strong, loose = zip(*masks.values())
    s = np.add.reduce(semantic, dtype=np.uint8)
    h = np.add.reduce(strong, dtype=np.uint8)
    votes, k = s + h, len(masks)
    if surface:
        base = semantic[0] | strong[0]
        if label in ("road", "impervious surface"):
            base |= loose[0] & (loose[1] | loose[2])
    else:
        base = semantic[0] & (votes > k)
        if not base.any():
            base = semantic[0]
    extra = (votes >= k + 2) & (s >= 2) & (h >= 2)
    n, regions, stats, centers = cv2.connectedComponentsWithStats(
        (base | extra).astype(np.uint8), connectivity=8
    )
    areas = stats[1:, cv2.CC_STAT_AREA]
    pixels = np.flatnonzero(regions)
    ids = regions.ravel()[pixels]

    def cover(mask):
        counts = np.bincount(ids, weights=mask.ravel()[pixels], minlength=n)
        return counts[1:] / areas

    def cue(name, radius=6):
        diameter = 2 * radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        return cover(cv2.dilate(context(name).astype(np.uint8), kernel))

    sem = np.array([cover(m) for m in semantic])
    inst = np.array([cover(m) for m in strong])
    support = (sem + inst).mean(axis=0) / 2
    agree = ((sem >= 0.5) & (inst >= 0.5)).sum(axis=0) >= 2
    visual = (cover(base) > 0) | agree | (support >= 0.8)
    expr = list(masks).index(text)
    driving = "driving" in text or text.endswith(" on the road")
    if driving or "in the parking" in text:
        visual &= (sem[expr] >= 0.25) | (support >= 0.8)
        if not visual.any():
            visual[:] = True
        if visual.any():
            visual = _traffic(visual, driving, cue, areas, centers[1:])
    else:
        if not surface:
            consistent = visual & ((support >= 0.6) | (sem[expr] >= 0.5))
            if consistent.any():
                visual = consistent
        landmarks = (
            ("along the road", "road"),
            ("with a parking", "parking lot"),
            ("along with tree", "trees"),
            ("surrounded by building", "building"),
        )
        disputed = (sem[expr] >= 0.5) != (inst[expr] >= 0.5)
        check = visual & disputed & (support < 0.8)
        for phrase, name in landmarks:
            if phrase in text and check.any():
                kept = visual & (~check | (cue(name, 12) > 0))
                if kept.any():
                    visual = kept
                break

    # OpenCV reserves component zero for the background.
    return np.flatnonzero(visual).tolist(), np.r_[False, visual][regions]


def predict_foreground(net, image, text):
    """Encode the image once. Decode context only for disputed regions."""
    import torch

    def resize(logits):
        values = torch.nn.functional.interpolate(
            logits[None].float(), (480, 480), mode="bilinear", align_corners=False
        )
        return (values[0] > 0).cpu().numpy()

    def decode(name):
        tokens = net.p(text=name, return_tensors="pt").to("cuda")
        result = net.m(
            vision_embeds=features,
            input_ids=tokens.input_ids,
            attention_mask=tokens.get("attention_mask"),
        )
        sem = getattr(result, "semantic_seg", None)
        if sem is None:
            sem = result.semantic_segmentation
        cache[name] = resize(sem.reshape(-1, *sem.shape[-2:]))[0]
        return result

    def target(name):
        result = decode(name)
        scores = result.pred_logits[0].float().sigmoid().reshape(-1)
        scores, indices = scores.topk(min(100, scores.numel()))
        # Only scores >= 0.12 can contribute to either union.
        values = np.asarray(scores.tolist())
        count = int((values >= 0.12).sum())
        if not count:
            empty = np.zeros_like(cache[name])
            return cache[name], empty, empty
        masks = resize(result.pred_masks[0, indices[:count]])
        threshold = max(0.12, 0.42 * values[0])
        strong = int((values >= threshold).sum())
        return cache[name], masks[:strong].any(axis=0), masks.any(axis=0)

    def context(name):
        if name not in cache:
            decode(name)
        return cache[name]

    cache = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        features = net.encode(image)
        masks = {name: target(name) for name in prompts(text)}
        return segment_foreground(text, masks, context)
