"""Spatial expressions shared by candidate scoring and reflected VLM queries."""

import re

import numpy as np

# A fronted place phrase may introduce the referent after the landmark. Require
# a clause boundary so ordinary noun phrases such as "the ship near ..." stay put.
_FRONTED = re.compile(
    r"^\s*(?:(?:just|directly|immediately|right)\s+)?(?:"
    r"near|beside|alongside|behind|between|among|under|underneath|beneath|above|below|atop|"
    r"adjacent to|next to|close to|in front of|across from|opposite|by|inside|outside|"
    r"in|at|on|(?:to (?:the )?)?(?:upper |lower |top |bottom )?(?:left|right)(?: side)? of|"
    r"(?:to (?:the )?)?(?:north|south|east|west|(?:north|south)[ -]?(?:east|west)) of"
    r")\s+",
    re.IGNORECASE,
)
_VERB = (
    r"(?:there['’]s|(?:there\s+)?(?:is|are|lies?|stands?|sits?|rests?))\s+"
    r"(?:(?:located|situated|positioned|parked|docked)\s+)?"
)
_BOUNDARY = re.compile(rf"\s*,\s*(?:{_VERB})?|(?<!\bthat)(?<!\bwhich)\s+{_VERB}", re.IGNORECASE)


def canonicalize(text, categories=None):
    """Move a fronted landmark behind its subject, retaining plural forms.

    The optional category pattern limits reordering to recognized landmarks
    and puts them before incidental class mentions in the subject's modifiers.
    """
    start = _FRONTED.match(text)
    if not start:
        return text
    # "Near the pier is a ship" and "Near the pier, [there is] a ship".
    boundary = _BOUNDARY.search(text, start.end())
    if not boundary:
        return text
    place = text[: boundary.start()].strip()
    subject = text[boundary.end() :].strip()
    if not subject or _FRONTED.match(subject):
        return text
    if categories is not None:
        head = categories.search(subject.replace("-", " "))
        if not head or not categories.search(place.replace("-", " ")):
            return text
        end = head.end()
    else:
        end = len(subject.rstrip(".!?"))
    return f"{subject[:end]} {place[0].lower() + place[1:]}{subject[end:]}"


_WORDS = re.compile(r"\b[a-z]+\b", re.IGNORECASE)
_MOTION = ("", "ward", "wards")
_COMPASS = _MOTION + ("ern", "ernmost", "most", "erly")
_HORIZONTAL = {}
_VERTICAL = {}


def _pair(axis, negative, positive, suffixes=("",)):
    """Register the signed component and reflected spelling together."""
    for suffix in suffixes:
        a, b = negative + suffix, positive + suffix
        axis[a], axis[b] = (-1, b), (1, a)


_pair(_HORIZONTAL, "left", "right", _MOTION + ("most", "hand", "side"))
_pair(_VERTICAL, "up", "down", _MOTION)
_pair(_VERTICAL, "above", "below")
_pair(_VERTICAL, "highest", "lowest")
_pair(_VERTICAL, "top", "bottom", ("", "most", "left", "right"))
_pair(_VERTICAL, "upper", "lower", ("", "most", "left", "right"))
_VERTICAL["higher"] = (-1, "lower")
for _prefix in ("top", "bottom", "upper", "lower", "middle"):
    _pair(_HORIZONTAL, _prefix + "left", _prefix + "right")
for _prefix in ("", "north", "south"):
    _pair(_HORIZONTAL, _prefix + "west", _prefix + "east", _COMPASS)
for _suffix in ("", "east", "west"):
    _pair(_VERTICAL, "north" + _suffix, "south" + _suffix, _COMPASS)
for _prefix in ("n", "s"):
    _pair(_HORIZONTAL, _prefix + "w", _prefix + "e")
for _suffix in ("w", "e"):
    _pair(_VERTICAL, "n" + _suffix, "s" + _suffix)


def _spatial(match):
    """Suppress nonspatial uses before either projection or reflection."""
    word = match[0].lower()
    if word not in _HORIZONTAL and word not in _VERTICAL:
        return False
    before = match.string[: match.start()].lower()
    after = match.string[match.end() :].lower()
    if word == "right" and re.match(
        r"\s+(above|below|near|next|beside|under|underneath|behind|between|across|in front)\b",
        after,
    ):
        # "right above" means directly above, but "on the right above ..."
        # describes a right-hand object that is also above a landmark.
        return bool(
            re.search(
                r"\b(the|upper|lower|top|bottom|middle|center|centre|far|extreme|to)[ -]+$",
                before,
            )
        )
    if word in ("higher", "lower", "highest", "lowest"):
        return not re.match(
            r"\s+(contrast|brightness|intensity|resolution|density|quality|elevation)\b", after
        )
    if word == "top" and re.search(
        r"\b(bright|white|red|blue|green|dark|black|gray|grey|flat|round|shiny)\s+$", before
    ):
        return not re.match(r"\s*(?:$|[.,;]|\b(?:is|has|that|which|and|with|on|in)\b)", after)
    return not (
        word == "up"
        and re.search(r"\b(lined|lining|built|set|made|close|pick|parked)[ -]+$", before)
    )


def direction(text):
    """Return image-frame (x, y). Repeated cues vote once per polarity."""
    words = {m[0].lower() for m in _WORDS.finditer(text) if _spatial(m)}
    return np.array(
        [sum({axis[w][0] for w in words if w in axis}) for axis in (_HORIZONTAL, _VERTICAL)],
        dtype=float,
    )


def reflect(text, view):
    """Reflect only spatial words, leaving the original query untouched."""
    if view not in ("O", "H", "V", "R"):
        raise ValueError(f"Unknown view {view!r}")
    if view == "O":
        return text

    def rewrite(match):
        if not _spatial(match):
            return match[0]
        out = match[0].lower()
        if view in ("H", "R") and out in _HORIZONTAL:
            out = _HORIZONTAL[out][1]
        if view in ("V", "R") and out in _VERTICAL:
            if out == "lower" and re.match(r"\s+(than|down)\b", text[match.end() :], re.IGNORECASE):
                out = "higher"
            else:
                out = _VERTICAL[out][1]
        return match[0] if out == match[0].lower() else out

    return _WORDS.sub(rewrite, text)
