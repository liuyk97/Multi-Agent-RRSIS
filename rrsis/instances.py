"""Instance association, selective reinspection and box-prompt mask fusion."""

import re

import cv2
import numpy as np
from PIL import ImageColor

from .grouping import choose_group
from .language import direction as _direction

TAU = 5.0
COLORS = [
    "red",
    "orange",
    "yellow",
    "green",
    "cyan",
    "blue",
    "purple",
    "black",
    "white",
    "gray",
    "brown",
]
ENCLOSED = {
    "ground track field",
    "baseball field",
    "tennis court",
    "soccer ball field",
    "stadium",
    "basketball court",
    "roundabout",
    "swimming pool",
    "storage tank",
}


def _split_category(text, key, *, last=False):
    matches = list(re.finditer(r"(?<!\w)" + re.escape(key) + r"(?!\w)", text))
    if not matches:
        return None
    match = matches[-1 if last else 0]
    return text[: match.start()], text[match.end() :]


def _parse(scene):
    text = re.sub(r"\b(?:centre|center)\b", "middle", scene["expr"].lower().replace("-", " "))
    keys = scene["keys"]
    ref = _split_category(text, keys[1], last=True) if len(keys) > 1 else None
    prefix = text.split(",")[0]
    anchor = (
        len(keys) > 1
        and scene["refs"]
        and ref is not None
        and not re.search(
            r"\b(among|image|picture|frame|visible|photo|corner|other|all|group|row|cluster)\b",
            ref[0],
        )
        and not ("," in text and _direction(prefix).any())
    )
    if not anchor and (_direction(prefix).any() or re.search(r"\bmiddle\b", prefix)):
        text = prefix
    return text, bool(anchor)


def _center(boxes):
    return (boxes[:, :2] + boxes[:, 2:]) / 2


def _location(text, boxes):
    """Directional projection, regional proximity and axis-aligned proximity."""
    offset = _center(boxes) - 0.5
    d = _direction(text)
    if not d.any():
        score = (
            -np.linalg.norm(offset, axis=1)
            if re.search(r"\bmiddle\b", text)
            else np.zeros(len(boxes))
        )
        return np.stack([score] * 3)
    projection = offset @ d / np.linalg.norm(d)
    delta = offset - d / 3
    region = -np.linalg.norm(delta, axis=1)
    axis = -np.linalg.norm(delta * abs(d), axis=1)
    if re.search(r"\b(?:middle|corner)\b", text):
        axis = region
    if re.search(
        r"\b(?:most|extreme|farthest|furthest|far (?:left|right)|(?:left|right|top|bottom|upper|lower|north(?:ern)?|south(?:ern)?|east(?:ern)?|west(?:ern)?)most)\b",
        text,
    ):
        region = projection
    return np.stack([projection, region, axis])


def _support(boxes, views):
    """One support value per observation and detection, all in the original image frame."""

    def features(b):
        area = (b[:, 2:] - b[:, :2]).prod(axis=1)
        return np.column_stack((_center(b), np.sqrt(np.maximum(area, 0))))

    delta = features(boxes) - features(views)[:, None]
    return -np.log1p(np.linalg.norm(delta, axis=-1))


def _relations(boxes, refs, ref_logp, before, after, same, landmark):
    """Marginalize over all landmarks for each reading of the spatial relation."""
    delta = _center(boxes)[:, None] - _center(refs)
    distance = np.linalg.norm(delta, axis=-1)
    d = _direction(before)
    if d.any():
        projection = delta @ (d / np.linalg.norm(d))
        cosine = np.divide(projection, distance, out=np.zeros_like(distance), where=distance > 0)
        terms = np.stack([cosine, cosine - distance, projection + cosine])
    else:
        terms = np.stack([-distance] * 3)
    if same:
        match = (boxes[:, None] == refs).all(axis=-1)
        terms = np.where(match & ~match.all(axis=0), terms.min(axis=1, keepdims=True) - 1, terms)

    def aggregate(scores):
        return np.logaddexp.reduce(scores[:, None, :] + TAU * terms, axis=-1).mean(axis=0)

    base = ref_logp + TAU * _location(after, refs)
    fixed = aggregate(base)
    if landmark is None:
        return fixed, fixed, 0.0
    observed = aggregate(base + TAU * _support(refs, landmark).mean(axis=0))
    separation = -TAU / 3 * _support(boxes, landmark).mean(axis=0) if same else 0.0
    return fixed, observed, separation


def _color(head, items, image):
    names = [name for name in COLORS if re.search(r"\b" + name + r"\b", head)]
    scores = np.zeros(len(items))
    if names:
        prototypes = np.array([ImageColor.getrgb(name) for name in names]) / 255.0
        rgb = np.asarray(image) / 255.0
        for i, item in enumerate(items):
            x, y, u, v = item["box"]
            pixels = rgb[int(y) : int(np.ceil(v)), int(x) : int(np.ceil(u))].reshape(-1, 3)
            scores[i] = (
                -np.linalg.norm(pixels[:, None] - prototypes, axis=-1).mean() / np.sqrt(3)
                if len(pixels)
                else -1
            )
    return scores


def _size_sign(head):
    larger = bool(re.search(r"\b(big|bigger|biggest|large|larger|largest|huge)\b", head))
    smaller = bool(re.search(r"\b(tiny|small|smaller|smallest)\b", head))
    return int(larger) - int(smaller)


def select(scene, image, locate, variant="full"):
    """Select detections. locate(text, views) returns two aligned unit xyxy boxes or None."""
    if variant not in ("full", "initial", "fixed", "dual", "exhaustive"):
        raise ValueError(f"Unknown instance variant {variant!r}")
    text, anchor = _parse(scene)
    raw, keys, items = scene["original"], scene["keys"], scene["items"]
    scale = np.tile(scene["size"], 2)
    boxes = np.array([item["box"] for item in items]) / scale
    confidence = np.asarray([item["s"] for item in items], dtype=float)
    logp = np.log(np.maximum(confidence, np.finfo(float).tiny))
    alt = np.array([item.get("query", 0) != 0 for item in items])
    prior = logp + alt * np.log(max(1 - confidence[~alt].max(), np.finfo(float).tiny))

    # Keep the landmark observations fixed throughout the target comparisons.
    target = None if variant == "fixed" else locate(raw, "OH")
    if variant == "initial":
        scores = prior.copy() if anchor else prior + TAU * _location(text, boxes).mean(axis=0)
        if target is not None:
            scores += TAU / 3 * _support(boxes, target).mean(axis=0)
        return choose_group(raw, keys[0], int(scores.argmax()), boxes, confidence, scores)
    landmark = None
    refs = None
    if anchor:
        before, after = _split_category(text, keys[1], last=True)
        if variant != "fixed":
            landmark = locate("the " + keys[1] + after, "OH")
        refs = np.array([item["box"] for item in scene["refs"]]) / scale
        ref_logp = np.log(np.maximum([item["s"] for item in scene["refs"]], np.finfo(float).tiny))
        fixed, observed, separation = _relations(
            boxes, refs, ref_logp, before, after, keys[0] == keys[1], landmark
        )
    else:
        fixed = observed = TAU * _location(text, boxes).mean(axis=0)
        separation = 0.0

    full = scene["expr"].lower().replace("-", " ")
    head = (_split_category(full, keys[0]) or (full, ""))[0]
    appearance = _color(head, items, image)
    sign = _size_sign((_split_category(text, keys[0]) or (text, ""))[0])
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    delta = area[:, None] - area
    # A size modifier outside the leading location clause contributes the
    # detection-weighted area rank, but does not trigger another observation.
    outside = _size_sign(head) - sign
    if outside:
        appearance += outside * (np.sign(delta) @ (confidence / confidence.sum()))
    position = _direction(text).any() or bool(re.search(r"\bmiddle\b", text))
    eligible = landmark is not None if anchor else (position or sign != 0)
    if (
        not anchor
        and position
        and not re.search(r"\b(larger|smaller|bigger|largest|smallest|biggest)\b", text)
    ):
        sign = 0
    comparison = sign * delta / np.maximum(area[:, None] + area, np.finfo(float).eps)

    def rank(spatial, support):
        weights = logp + support
        weights = np.exp(weights - weights.max())
        score = prior + spatial + support + appearance + comparison @ (weights / weights.sum())
        return score

    scores = rank(fixed, 0.0)
    if target is not None:
        views = _support(boxes, target)
        dual = rank(observed, TAU / 3 * views.mean(axis=0) + separation)
        if eligible and variant in ("full", "exhaustive"):
            leaders = {
                scores.argmax(),
                dual.argmax(),
                *(rank(observed, TAU / 3 * v + separation).argmax() for v in views),
            }
            if variant == "exhaustive" or len(leaders) > 1:
                extra = locate(raw, "VR")
                if extra is not None:
                    views = np.vstack((views, _support(boxes, extra)))
                    dual = rank(observed, TAU / 3 * views.max(axis=0) + separation)
        scores = dual
    return choose_group(raw, keys[0], int(scores.argmax()), boxes, confidence, scores, refs=refs)


def instances(scene, image, locate, variant="full"):
    """Fuse original, contracted and expanded masks for each selected instance."""
    ids = select(scene, image, locate, variant)
    result = np.zeros((image.height, image.width), np.uint8)
    for index in ids:
        mask = scene["banks"][index].sum(axis=0) >= 2
        if scene["keys"][0] in ENCLOSED:
            padded = np.ascontiguousarray(np.pad(mask.astype(np.uint8), 1))
            cv2.floodFill(padded, None, (0, 0), 2)
            mask = padded[1:-1, 1:-1] != 2
        result |= mask
    radius = max(0, round(min(image.size) / 480 - 1))
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return ids, cv2.dilate(result, cross, iterations=radius) > 0
