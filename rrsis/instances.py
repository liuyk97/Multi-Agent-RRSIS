"""Instance association, selective reinspection and box-prompt mask fusion."""

import re

import cv2
import numpy as np
from PIL import ImageColor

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


def _direction(text):
    horizontal = int("right" in text) - int("left" in text)
    down = any(w in text for w in ("lower", "bottom", "below"))
    up = any(w in text for w in ("top", "upper", "above"))
    return np.array([horizontal, int(down) - int(up)], float)


def _parse(scene):
    text = (
        scene["expr"]
        .lower()
        .replace("-", " ")
        .replace("centre", "middle")
        .replace("center", "middle")
    )
    keys = scene["keys"]
    prefix = text.split(",")[0]
    anchor = (
        len(keys) > 1
        and scene["refs"]
        and keys[1] in text
        and not re.search(
            r"\b(among|image|picture|frame|visible|photo|corner|other|all|group|row|cluster)\b",
            text.rsplit(keys[1], 1)[0],
        )
        and not ("," in text and _direction(prefix).any())
    )
    if not anchor and (_direction(prefix).any() or "middle" in prefix):
        text = prefix
    return text, bool(anchor)


def _center(boxes):
    return (boxes[:, :2] + boxes[:, 2:]) / 2


def _location(text, boxes):
    """Directional projection, regional proximity and axis-aligned proximity."""
    offset = _center(boxes) - 0.5
    d = _direction(text)
    if not d.any():
        score = -np.linalg.norm(offset, axis=1) if "middle" in text else np.zeros(len(boxes))
        return np.stack([score] * 3)
    projection = offset @ d / np.linalg.norm(d)
    delta = offset - d / 3
    region = -np.linalg.norm(delta, axis=1)
    axis = -np.linalg.norm(delta * abs(d), axis=1)
    if "middle" in text or "corner" in text:
        axis = region
    if re.search(r"most|extreme|farthest|furthest|far (left|right)", text):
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


def _group(text):
    text = text.strip().lower()
    singular = re.search(
        r"^(the |an? |this |one |which )|\b(left|right|bottom|top|upper|lower|middle|center|"
        r"closest|located|positioned|single|most|corner|image|photo|picture|nearest|largest|smallest)\b",
        text,
    )
    plural = re.match(r"(all|both|several|many|two|three)\b", text)
    surface = re.match(
        r"((?:un)?paved road|road|impervious surface|bikeway|sidewalk|low vegetation|tree)\b",
        text,
    )
    return not surface and (not singular or bool(plural))


def select(scene, image, locate):
    """Select detections. locate(text, views) returns two aligned unit xyxy boxes or None."""
    text, anchor = _parse(scene)
    raw, keys, items = scene["original"], scene["keys"], scene["items"]
    scale = np.tile(scene["size"], 2)
    boxes = np.array([item["box"] for item in items]) / scale
    confidence = np.asarray([item["s"] for item in items], dtype=float)
    logp = np.log(np.maximum(confidence, np.finfo(float).tiny))
    alt = np.array([item.get("query", 0) != 0 for item in items])
    prior = logp + alt * np.log(max(1 - confidence[~alt].max(), np.finfo(float).tiny))

    # Keep the landmark observations fixed throughout the target comparisons.
    target = locate(raw, "OH")
    landmark = None
    if anchor:
        before, after = text.rsplit(keys[1], 1)
        landmark = locate("the " + keys[1] + after, "OH")
        refs = np.array([item["box"] for item in scene["refs"]]) / scale
        ref_logp = np.log(np.maximum([item["s"] for item in scene["refs"]], np.finfo(float).tiny))
        fixed, observed, separation = _relations(
            boxes, refs, ref_logp, before, after, keys[0] == keys[1], landmark
        )
    else:
        fixed = observed = TAU * _location(text, boxes).mean(axis=0)
        separation = 0.0

    head = scene["expr"].lower().replace("-", " ").split(keys[0])[0]
    appearance = _color(head, items, image)
    sign = _size_sign(text.split(keys[0])[0])
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    delta = area[:, None] - area
    # A size modifier outside the leading location clause contributes the
    # detection-weighted area rank, but does not trigger another observation.
    outside = _size_sign(head) - sign
    if outside:
        appearance += outside * (np.sign(delta) @ (confidence / confidence.sum()))
    position = _direction(text).any() or "middle" in text
    eligible = landmark is not None if anchor else (position or sign != 0)
    if (
        not anchor
        and position
        and not re.search(r"\b(larger|smaller|bigger|largest|smallest|biggest)\b", text)
    ):
        sign = 0
    comparison = sign * delta / np.maximum(area[:, None] + area, np.finfo(float).eps)

    def leader(spatial, support):
        weights = logp + support
        weights = np.exp(weights - weights.max())
        score = prior + spatial + support + appearance + comparison @ (weights / weights.sum())
        return int(score.argmax())

    best = leader(fixed, 0.0)
    if target is not None:
        views = _support(boxes, target)
        dual = leader(observed, TAU / 3 * views.mean(axis=0) + separation)
        if eligible:
            leaders = {
                best,
                dual,
                *(leader(observed, TAU / 3 * v + separation) for v in views),
            }
            if len(leaders) > 1:
                extra = locate(raw, "VR")
                if extra is not None:
                    views = np.vstack((views, _support(boxes, extra)))
                    dual = leader(observed, TAU / 3 * views.max(axis=0) + separation)
        best = dual

    ids = [best]
    if _group(raw):
        threshold = max(0.25, 0.55 * (confidence[best] + 1e-6))
        ids.extend(i for i, p in enumerate(confidence) if i != best and p + 1e-6 >= threshold)
    return tuple(ids)


def instances(scene, image, locate):
    """Fuse original, contracted and expanded masks for each selected instance."""
    ids = select(scene, image, locate)
    result = np.zeros((image.height, image.width), np.uint8)
    for index in ids:
        mask = scene["banks"][index].sum(axis=0) >= 2
        if scene["keys"][0] in ENCLOSED:
            padded = np.pad(mask.astype(np.uint8), 1)
            cv2.floodFill(padded, None, (0, 0), 2)
            mask = padded[1:-1, 1:-1] != 2
        result |= mask
    radius = max(0, round(min(image.size) / 480 - 1))
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return ids, cv2.dilate(result, cross, iterations=radius) > 0
