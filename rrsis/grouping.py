"""Determine target cardinality and extend an instance selection."""

import re

import numpy as np

from .language import canonicalize, direction
from .prompts import ALIASES, RIS_EXTRA, RRS_CATEGORIES, category_pattern, dedup

_NAMES = set(RRS_CATEGORIES) | set(RIS_EXTRA) | set(ALIASES) | set(ALIASES.values())
_NOUN = category_pattern(_NAMES)
_NUMBERS = {
    "single": 1,
    "one": 1,
    "both": 2,
    "pair": 2,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}
_COUNT = re.compile(r"\b(" + "|".join(_NUMBERS) + r"|[1-9]\d*)\b")
_SELECTOR = re.compile(
    r"\b(?:either|first|second|third|last|larger|smaller|bigger|closer|farther|"
    r"largest|smallest|biggest|closest|nearest|farthest|furthest|[a-z]+most) (?:of|among)\b"
)
_RELATIVE = re.compile(r"\b(?:of(?! (?:the )?(?:image|frame|picture|photo)\b)|above|below|than)\b")


def _target(raw, key):
    """Read only the target noun phrase, preserving inflections lost at detection."""
    text = canonicalize(raw).lower().replace("-", " ")
    noun = _NOUN if key in _NAMES else category_pattern(_NAMES | {key})
    start = 0
    for match in noun.finditer(text):
        if ALIASES.get(match[1], match[1]) == key:
            break
        start = match.end()
    else:
        return 1, ("", "")

    if match[0] == match[1] and match[1] != "aircraft":
        return 1, ("", "")
    prefix = text[start : match.start()].rsplit(",", 1)[-1]
    tail = text[match.end() :]
    count = _COUNT.search(prefix)
    # In "the larger of the two ships", two describes the comparison set.
    selector = _SELECTOR.search(prefix)
    if selector and (not count or selector.start() < count.start()):
        return 1, ("", "")
    if count:
        word = count[0]
        limit = int(word) if word.isdigit() else _NUMBERS[word]
    elif (
        match[1] == "aircraft"
        and not re.search(r"\b(all|several|many|some|group)\b", prefix)
        and not re.match(r"\s+(?:are|were|have)\b", tail)
    ):
        return 1, ("", "")
    else:
        limit = None

    # A ship left of a harbor can be anywhere in the image. Keep this
    # relation separate from an absolute restriction on the image half.
    if landmark := noun.search(tail):
        tail = re.split(
            r",|\b(?:near|beside|adjacent|next|among|between|by|with|behind|inside)\b",
            tail[: landmark.start()],
            maxsplit=1,
        )[0]
    if _RELATIVE.search(tail):
        return limit, (prefix, tail)
    return limit, (prefix + " " + tail, "")


def group_intent(raw, key):
    """Return 1 for a single or unknown target, the requested count, or None for open plurals."""
    return _target(raw, key)[0]


def choose_group(raw, key, best, boxes, confidence, scores, refs=None):
    """Rank distinct candidates compatible with the requested group location."""
    limit, location = _target(raw, key)
    if limit == 1:
        return (best,)
    absolute, relative = map(direction, location)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    valid = ((centers - 0.5) * absolute >= 0).all(axis=1)
    if relative.any() and refs is not None and len(refs):
        # Keep all viable reference hypotheses, including off-center landmarks.
        delta = centers[:, None] - (refs[:, :2] + refs[:, 2:]) / 2
        valid &= ((delta * relative)[:, :, relative != 0] > 0).all(axis=2).any(axis=1)
    if not valid.any():
        return (best,)
    if not valid[best]:
        best = int(np.where(valid, scores, -np.inf).argmax())
    threshold = max(0.25, 0.55 * (confidence[best] + 1e-6))
    selected = [best]
    kept = [{"box": boxes[best]}]
    for index in np.argsort(-np.asarray(scores), kind="stable"):
        if index == best or confidence[index] + 1e-6 < threshold:
            continue
        if not valid[index]:
            continue
        candidate = {"box": boxes[index]}
        if dedup(kept, candidate):
            kept.append(candidate)
            selected.append(int(index))
            if len(selected) == limit:
                break
    return tuple(selected)
