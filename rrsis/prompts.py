"""Category names, referring expressions and spatial checks."""

import re
import numpy as np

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
    "chimneys": "chimney",
    "port": "harbor",
    "parking lot": "parking area",
}

RRS_PATTERN = re.compile(r"\b(" + "|".join(RRS_CATEGORIES) + r")\b")


def parse(text):
    keys = RRS_PATTERN.findall(text.lower())
    if not keys:
        raise ValueError(
            "Include a supported RRSIS-D category in the expression, e.g. 'ship' or 'vehicle'."
        )
    return keys


def ris_vocabulary(base):
    """Preserve detector class order while normalizing aliases in the text."""
    vocab = list(base) + list(RIS_EXTRA)
    names = {**{s: s for s in vocab}, **ALIASES}
    pattern = re.compile(
        r"\b(" + "|".join(map(re.escape, sorted(names, key=len, reverse=True))) + r")(?:s|es)?\b",
        re.I,
    )
    return list(dict.fromkeys(vocab + list(ALIASES.values()))), names, pattern


def normalize(expr, names, pat):
    text = pat.sub(lambda m: names[m[1].lower()], expr.lower().replace("-", " "))
    keys = [m[1] for m in pat.finditer(text)][:2]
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
    q = names.get(lab, [lab])
    aux = []
    if "parking" in expr:
        aux = ["parking lot", "parked cars"]
    if "road" in expr and lab not in ["road", "paved road", "unpaved road", "road marking"]:
        aux = ["road", "street"]
    if "along with tree" in expr:
        aux = ["trees"]
    return list(dict.fromkeys(q + [expr] + aux))


def queries(text, key):
    opts = [key]
    if key == "vehicle" and re.search(r"\b(small|large) vehicle\b", text):
        opts.append(re.search(r"\b(small|large) vehicle\b", text)[0])
    alt = {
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
    if alt:
        opts.append(alt)
    return list(dict.fromkeys(opts))


def dedup(items, x):
    b = np.array(x["box"])
    for a in items:
        c = np.array(a["box"])
        inter = np.maximum(0, np.minimum(b[2:], c[2:]) - np.maximum(b[:2], c[:2])).prod()
        if inter > 0.82 * (np.prod(b[2:] - b[:2]) + np.prod(c[2:] - c[:2]) - inter):
            return False
    return True


def slot(question, choices, rule):
    assert rule in choices and "off" in choices and 2 <= len(choices) <= 5
    return dict(q=question, choices=choices, rule=rule)


def box(z):
    text = z["original"]
    t = text.lower().replace("-", " ")
    target = z["keys"][0]

    def words(s):
        return re.search(r"\b(?:" + s + r")\b", t)

    s = {}
    axes = []
    for d, pattern in [
        ("left", "left|western"),
        ("right", "right|eastern"),
        ("top", "top|upper|northern"),
        ("bottom", "bottom|lower|southern"),
    ]:
        if words("(?:" + pattern + ")(?:most)?"):
            axes.append(d)
    cut = words(
        "crop(?:ped)?|cut off|partially|partial|partly|truncated|clipped|extends beyond|only part|incomplete"
    )
    term = words(
        "edge|border|boundary|corner|extreme|most|leftmost|rightmost|topmost|bottommost|furthest|farthest"
    )
    if cut or (axes and term):
        rule = (
            "cut"
            if cut
            else "off"
            if words("corner of (?:a |the )?(?:road|street|building|parking|field)")
            else "band"
        )
        s["frame"] = slot(
            "Does the text require checking where the target silhouette reaches the image border?",
            dict(
                cut="yes, the object is cut off by the picture frame",
                band="yes, the object itself is at a specified image edge or corner",
                off="no, just a general position or a different object",
            ),
            rule,
        )
    return dict(t=text, target=target, slots=s, axes=axes)
