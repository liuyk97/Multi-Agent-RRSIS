"""Detection vocabulary, dense target prompts and view-aligned visual grounding."""

import re

import numpy as np
from PIL import Image

from .language import canonicalize
from .language import reflect as query

RRS_CATEGORIES = (
    "windmill",
    "ground track field",
    "baseball field",
    "golf field",
    "expressway toll station",
    "expressway service area",
    "overpass",
    "train station",
    "bridge",
    "airport",
    "airplane",
    "harbor",
    "chimney",
    "storage tank",
    "ship",
    "vehicle",
    "stadium",
    "tennis court",
    "basketball court",
    "dam",
)
RIS_EXTRA = (
    "roundabout",
    "swimming pool",
    "helicopter",
    "soccer ball field",
    "container crane",
    "basketball hoop",
    "football field",
    "airport runway",
    "solar panel",
    "water tower",
)
ALIASES = {
    "plane": "airplane",
    "aircraft": "airplane",
    "aeroplane": "airplane",
    "wind turbine": "windmill",
    "baseball diamond": "baseball field",
    "tank": "storage tank",
    "running track": "ground track field",
    "track field": "ground track field",
    "ground track": "ground track field",
    "athletic track": "ground track field",
    "soccer field": "soccer ball field",
    "soccer pitch": "soccer ball field",
    "vessel": "ship",
    "boat": "ship",
    "harbour": "harbor",
    "car": "vehicle",
    "truck": "vehicle",
    "train platform": "train station",
    "traffic circle": "roundabout",
    "pool": "swimming pool",
    "golf course": "golf field",
    "dam structure": "dam",
    "toll station": "expressway toll station",
    "toll plaza": "expressway toll station",
    "service area": "expressway service area",
    "railway station": "train station",
    "basketball field": "basketball court",
    "tennis field": "tennis court",
    "overpass bridge": "overpass",
    "runway": "airport runway",
    "port": "harbor",
    "parking lot": "parking area",
}


def category_pattern(names):
    """Match the longest supported category, with an optional plural ending."""
    terms = sorted(names, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")(?:s|es)?\b", re.IGNORECASE)


RRS_NAMES = {name: name for name in RRS_CATEGORIES}
RRS_NAMES.update({alias: name for alias, name in ALIASES.items() if name in RRS_CATEGORIES})
RRS_PATTERN = category_pattern(RRS_NAMES)


def _categories(expr, names, pattern):
    text = canonicalize(expr, pattern).lower().replace("-", " ")
    text = pattern.sub(lambda m: names[m[1].lower()], text)
    return text, [m[1] for m in pattern.finditer(text)]


def normalize_rrs(text):
    """Return subject-first text and ordered singular RRSIS-D classes."""
    normalized, keys = _categories(text, RRS_NAMES, RRS_PATTERN)
    if not keys:
        raise ValueError(
            "Include a supported RRSIS-D category in the expression, e.g. 'ship' or 'vehicle'."
        )
    return normalized, keys


def parse(text):
    return normalize_rrs(text)[1]


def ris_vocabulary(base):
    """Preserve detector class order while normalizing aliases in the text."""
    vocab = list(base) + list(RIS_EXTRA)
    names = {**{s: s for s in vocab}, **ALIASES}
    return list(dict.fromkeys(vocab + list(ALIASES.values()))), names, category_pattern(names)


def normalize(expr, names, pat):
    text, keys = _categories(expr, names, pat)
    keys = keys[:2]
    if not keys:
        head = re.split(
            r"\b(?:in|is|on|at|located|near|with|which|that|positioned|situated|can|by|of|from|to)\b",
            text,
        )[0].strip(" .,")
        keys = [re.sub(r"^(?:a|an|the) ", "", head).strip() or text.strip()]
    return text, keys


def category(expr):
    return (
        re.split(r" (?:driving|in the|on the|surrounded|with a|along)", expr)[0].replace(
            "vehicl ", "vehicle "
        )
        if expr != "vehicl"
        else "vehicle"
    )


def prompts(expr):
    lab = category(expr)
    names = {
        "vehicle": ["vehicle", "cars", "vehicles"],
        "light-duty vehicle": ["car", "passenger car", "vehicles"],
        "heavy-duty vehicle": ["truck", "large vehicle", "bus"],
        "long truck": ["semi truck", "tractor trailer", "long truck"],
        "van": ["van", "white van", "minivan"],
        "truck": ["truck", "cargo truck", "trucks"],
        "bus": ["bus", "buses", "large vehicle"],
        "trailer": ["trailer", "truck trailer", "semi trailer"],
        "car": ["car", "cars", "passenger car"],
        "paved road": ["road", "asphalt road", "street"],
        "unpaved road": ["dirt road", "unpaved road", "dirt path"],
        "road": ["road", "street", "road surface"],
        "road marking": ["road markings", "lane markings", "painted road lines"],
        "sidewalk": ["sidewalk", "footpath", "pedestrian path"],
        "bikeway": ["bike lane", "bicycle path", "cycleway"],
        "building": ["building", "rooftop", "buildings"],
        "low vegetation": ["grass", "lawn", "low vegetation"],
        "impervious surface": ["pavement", "paved surfaces", "asphalt"],
        "tree": ["tree", "trees", "tree canopy"],
    }
    return list(dict.fromkeys(names.get(lab, [lab]) + [expr]))


def queries(text, key):
    """Use all applicable detector terms in order, including vehicle size."""
    terms = [key]
    if key == "vehicle":
        size = re.search(r"\b(small|large) vehicle\b", text.lower())
        if size:
            terms.append(size[0])
    synonym = {
        "airplane": "plane",
        "baseball field": "baseball diamond",
        "ship": "boat",
        "harbor": "harbour",
        "vehicle": "car",
        "windmill": "wind turbine",
        "ground track field": "running track",
        "bridge": "overpass",
        "stadium": "sports stadium",
        "overpass": "highway interchange",
        "swimming pool": "pool",
        "storage tank": "oil tank",
        "dam": "water dam",
        "airport": "airfield",
        "golf field": "golf course",
        "roundabout": "traffic circle",
    }.get(key)
    if synonym:
        terms.append(synonym)
    return terms


def dedup(items, candidate):
    """Keep a supplementary detection if all pairwise IoUs are at most 0.82."""
    box = np.asarray(candidate["box"])
    area = np.prod(box[2:] - box[:2])
    for item in items:
        other = np.asarray(item["box"])
        lo = np.maximum(box[:2], other[:2])
        hi = np.minimum(box[2:], other[2:])
        intersection = np.maximum(0, hi - lo).prod()
        union = area + np.prod(other[2:] - other[:2]) - intersection
        if intersection > 0.82 * union:
            return False
    return True


def question(text):
    text = text.strip().rstrip(".")
    return (
        f"Please provide the bounding box coordinate of the region this sentence describes: {text}."
        " Use normalized coordinates from 0 to 1000."
    )


def _aligned_box(reply, view):
    coords = re.search(r"([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)", reply)
    if not coords:
        return None
    left, top, right, bottom = map(int, coords.groups())
    if not (0 <= left < right <= 1000 and 0 <= top < bottom <= 1000):
        return None
    if view in ("H", "R"):
        left, right = 1000 - right, 1000 - left
    if view in ("V", "R"):
        top, bottom = 1000 - bottom, 1000 - top
    return [left, top, right, bottom]


def locate(model, image, text, views="OH"):
    """Return boxes on the original unit square, or None for an incomplete pair."""
    expressions = [query(text, view) for view in views]
    resized = image.resize((448, 448), Image.Resampling.BICUBIC)
    images = []
    for view in views:
        patch = resized
        if view in ("V", "R"):
            patch = patch.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if view in ("H", "R"):
            patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        images.append(patch)
    replies = model.generate(images, expressions)
    boxes = [_aligned_box(reply, v) for reply, v in zip(replies, views, strict=True)]
    return None if None in boxes else np.asarray(boxes) / 1000.0
