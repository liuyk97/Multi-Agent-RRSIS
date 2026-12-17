"""Instance selection by spatial review and reconstruction across box prompts."""

import re

import cv2
import numpy as np
from pycocotools import mask as mu


def loc(text):
    return np.array(
        [
            int("right" in text) - int("left" in text),
            int(any(w in text for w in ["lower", "bottom", "below"]))
            - int(any(w in text for w in ["top", "upper", "above"])),
        ],
        float,
    )


def spatial(boxes, txt, mode, zsize):
    x = boxes[:, :2] + boxes[:, 2:]
    xy = x / (2 * np.array(zsize))
    a = loc(txt)
    if not a.any():
        return -np.linalg.norm(xy - 0.5, axis=1) if "middle" in txt else np.zeros(len(boxes))
    if mode == 0:
        return (xy - 0.5) @ a / np.sqrt(abs(a).sum())
    if mode == 1:
        return -np.linalg.norm(xy - (0.5 + 0.37 * a), axis=1)
    return -np.linalg.norm((xy - (0.5 + 0.32 * a)) * abs(a), axis=1)


def rank(z, mode=0, w=1.5, ref=None):
    zsize = z.get("size", (800, 800))
    rows = z["items"]
    b = np.array([a["box"] for a in rows])
    p = np.array([a["s"] for a in rows])
    text = z["expr"].lower()
    keys = z["keys"]
    r = z["refs"]
    if len(keys) < 2 or not r:
        return np.log(p + 1e-6) + w * spatial(b, text, mode, zsize), -1
    pre, post = text.rsplit(keys[1], 1)
    rb = np.array([a["box"] for a in r])
    rp = np.array([a["s"] for a in r])
    rs = np.log(rp + 1e-6) + w * spatial(rb, post, mode, zsize)
    j = int(np.argmax(rs)) if ref is None else ref

    def center(b):
        return (b[..., :2] + b[..., 2:]) / (2 * np.array(zsize))

    diff = center(b) - center(rb[j])
    dist = np.linalg.norm(diff, axis=1)
    a = loc(pre)
    unit = a / max(1, np.linalg.norm(a))
    cosine = diff @ unit / (dist + 0.0001)
    if a.any():
        rel = [
            cosine,
            cosine - dist * 0.65,
            np.min((diff * np.sign(a))[:, a != 0], axis=1) * 2 + 0.5 * cosine,
        ][mode]
    else:
        area = np.prod(b[:, 2:] - b[:, :2], 1)
        ratio = np.log((area + 1) / ((rb[j, 2] - rb[j, 0]) * (rb[j, 3] - rb[j, 1]) + 1))
        rel = (
            -abs(ratio - (-1 if "smaller" in pre else 1 if "bigger" in pre else 0)) * 0.4
            if "size" in pre or "than" in pre
            else -dist
        )
    if keys[0] == keys[1]:
        rel[dist < 0.01] -= 10
    return np.log(p + 1e-6) + w * rel, j


def soft(x):
    p = np.exp(x - x.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def features(z):
    banks = z["banks"]
    sizes = []
    stab = []
    qual = []
    for b in banks:
        m = [x["m"] for x in b]
        sizes.append(np.prod(mu.toBbox(m)[:, 2:], 1) / np.prod(z["size"]))
        stab.append(mu.iou(m, m, [0] * 3)[np.triu_indices(3, 1)].mean())
        qual.append(np.mean([x["quality"] for x in b]))
    return np.array(sizes), np.array(stab), np.array(qual)


def scale(z, f, bids):
    sizes, stab, qual = f
    lo, mid, hi = np.quantile(sizes, [0.15, 0.5, 0.85], axis=1)
    t = z["expr"].lower()
    head = t.split(z["keys"][0])[0]
    pen = np.zeros(len(mid))
    # Noun compounds describe a subtype. Explicit comparisons use within-image ranks.
    relative = re.search(r"\b(largest|smallest|biggest|larger|smaller|bigger)\b", t.split(",")[0])
    if relative:
        wins = (lo[:, None] > hi[None, :]).mean(1) - (hi[:, None] < lo[None, :]).mean(1)
        pen = (-1 if "small" in relative[0] else 1) * wins
    elif not re.search(r"\b(small|large) vehicle\b", t):
        for word, lower, h in [
            ("tiny", 0, 0.01),
            ("small", 0.01, 0.05),
            ("large", 0.05, 0.25),
            ("huge", 0.25, 1),
        ]:
            if word not in head:
                continue
            gap = np.maximum(
                0,
                np.maximum(np.log((lower + 1e-4) / (hi + 1e-4)), np.log((lo + 1e-4) / (h + 1e-4))),
            )
            pen = -np.minimum(1.5, gap)
            if len(t.split()) > 9:
                pen *= 0.25
    weight = 1 + 0.35 * np.tanh((bids[:, 6] - bids[:, :3].mean(1)) / 2)
    return weight[:, None] * pen + 0.22 * stab + 0.18 * qual


def vote(x):
    idx = x.argmax(1)
    n = np.bincount(idx, minlength=x.shape[1])
    return int(
        n.argmax()
        if n.max() >= 2
        else np.argsort(np.argsort(-x, axis=1, kind="stable"), axis=1, kind="stable")
        .sum(0)
        .argmin()
    )


def mandate(text, bids, counts):
    t = text.strip().lower()
    definite = bool(
        re.search(
            r"^(the |an? |this |one |which )|\b(left|right|bottom|top|upper|lower|middle|center|closest|located|positioned|single|most|corner|image|photo|picture|nearest|largest|smallest)\b",
            t,
        )
    )
    plural = bool(re.search(r"^(all|both|several|many|two|three)\b", t))
    surface = bool(
        re.match(
            r"^(?:(?:un)?paved road|road|impervious surface|bikeway|sidewalk|low vegetation|tree)\b",
            t,
        )
    )
    prior = (
        [1.65, 0, 0]
        if definite and not plural
        else ([-0.25, 0, 0.7] if surface else [-0.1, 0.65, 0])
    )
    c = np.clip(np.array(counts) - 1, 0, 3) / 3
    offer = (
        prior
        + np.tanh(np.array(bids)[:, :3] / 1.8)
        + np.stack([-0.34 * c, 0.42 * c, 0.12 * c], axis=1)
    )
    return vote(offer), offer.argmax(1).tolist()


def facts(z):
    t = z["expr"].lower().replace("-", " ").replace("centre", "middle").replace("center", "middle")
    refs = z["refs"]
    keys = z["keys"]
    prefix = t.split(",")[0]
    anchor = bool(
        len(keys) > 1
        and refs
        and keys[1] in t
        and not re.search(
            r"\b(among|image|picture|frame|visible|photo|corner|other|all|group|row|cluster)\b",
            t.rsplit(keys[1], 1)[0],
        )
        and not ("," in t and loc(prefix).any())
    )
    if not anchor and (loc(prefix).any() or "middle" in prefix):
        t = prefix
    xy = np.asarray([x["box"] for x in z["items"]])
    xy = (xy[:, :2] + xy[:, 2:]) / (2 * np.array(z["size"]))
    conf = np.log(np.array([a["s"] for a in z["items"]]) + 1e-6)
    return t, anchor, xy, conf


def plan(z, ids, neutral=False):
    p = np.asarray(z["plan"])[list(ids)]
    b = np.asarray(z["bids"])[list(ids)]
    if neutral:
        p *= 0
        b *= 0
    return p, b


def evidence(z, f):
    sizes, stab, qual = f
    lo, mid, hi = np.quantile(sizes, [0.15, 0.5, 0.85], axis=1)
    t = z["expr"].lower().split(z["keys"][0])[0]
    penalty = np.zeros(len(stab))
    for word, lower, h in [
        ("tiny", 0, 0.01),
        ("small", 0.01, 0.05),
        ("large", 0.05, 0.25),
        ("huge", 0.25, 1),
    ]:
        if word not in t:
            continue
        old = sizes.mean(1) + 1e-4
        err = np.minimum(1.5, np.abs(np.log(old / np.clip(old, lower, h))))
        gap = np.maximum(
            0, np.maximum(np.log((lower + 1e-4) / (hi + 1e-4)), np.log((lo + 1e-4) / (h + 1e-4)))
        )
        penalty = -0.5 * err - 0.5 * np.minimum(1.5, gap)
    return penalty + 0.35 * stab + 0.25 * qual


def rich(z):
    t = z["expr"].lower()
    return bool(
        re.search(
            r"\b(center|centre|corner|among|largest|smallest|biggest|larger|smaller|bigger|frame|image|picture|most|leftmost|rightmost|topmost|bottommost)\b|,",
            t,
        )
        or len(t.split()) >= 16
    )


def group(z):
    t = z["expr"].lower()
    # Long descriptive clauses and comparisons require absolute layout before scale.
    return rich(z) or bool(
        re.search(
            r"\b(situated|located|positioned|appears|featuring|rightmost|leftmost|visible|distinctive|unique|among|far|row|stands|found|near|small vehicle|large vehicle)\b",
            t,
        )
    )


def classify(z):
    x = z["expr"].lower()
    head = x.split(z["keys"][0])[0]
    if re.search(r"\b(small|large) vehicle\b", x):
        return "vehicle_type"
    if re.search(r"\b(tiny|small|large|huge)\b", head):
        return "absolute"
    if re.search(r"\b(largest|biggest|smallest|larger|bigger|smaller)\b", x):
        return "relative"
    return "no_size"


def colors(z, img):
    # Color must modify the target, never a following landmark.
    head = z["expr"].lower().split(z["keys"][0])[0]
    palette = {
        "red": 0,
        "orange": 15,
        "yellow": 30,
        "green": 60,
        "cyan": 90,
        "blue": 115,
        "purple": 145,
        "black": -1,
        "white": -2,
        "gray": -3,
    }
    cues = [v for k, v in palette.items() if re.search(r"\b" + k + r"\b", head)]
    if not cues:
        return np.zeros(len(z["items"]))
    im = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2HSV)
    out = []
    for bank in z["banks"]:
        core = sum(mu.decode(a["m"]) for a in bank) >= 2
        h, s, v = im[core].astype(float).T
        if not len(h):
            out.append(0)
            continue
        scores = []
        for k in cues:
            if k >= 0:
                fit = (
                    np.exp(-0.5 * (np.minimum(abs(h - k), 180 - abs(h - k)) / 11) ** 2)
                    * np.clip(s / 90, 0, 1)
                    * np.clip(v / 70, 0, 1)
                )
            elif k == -1:
                fit = np.clip((100 - v) / 70, 0, 1)
            elif k == -2:
                fit = np.clip((v - 140) / 80, 0, 1) * np.clip(1 - s / 100, 0, 1)
            else:
                fit = (
                    np.clip(1 - s / 80, 0, 1)
                    * np.clip((v - 25) / 50, 0, 1)
                    * np.clip((245 - v) / 50, 0, 1)
                )
            scores.append(np.mean(fit))
        out.append(np.mean(scores))
    return np.asarray(out)


def compare(z, f, b, color):
    # No direction, anchor or absolute coordinates enter the attribute branch.
    terms = np.zeros((len(b), len(z["items"])))
    if classify(z) in ("absolute", "relative"):
        if group(z):
            terms = scale(z, f, b) * (0.25 if len(z["expr"].split()) >= 10 else 0.65)
        else:
            terms[:] = evidence(z, f)
    return terms + 1.25 * (color - color.max())


def physical(z):
    # Use all three prompt perturbations. Compare an object's visible footprint
    # only with other credible objects of the same class in this image.
    areas = np.array([mu.area([r["m"] for r in row]) for row in z["banks"]], float)
    area = np.median(areas, 1)
    conf = np.array([x["s"] for x in z["items"]])
    valid = (conf >= 0.35 * conf.max()) & (area > 1) & (np.arange(len(conf)) < z["count"])
    if valid.sum() < 2:
        return np.zeros(len(conf))
    lo = np.quantile(areas, 0.25, axis=1)
    hi = np.quantile(areas, 0.75, axis=1)
    bigger = (lo[:, None] > 1.5 * hi[valid]).mean(1)
    smaller = (hi[:, None] * 1.5 < lo[valid]).mean(1)
    return bigger - smaller


def objectviews(z, b, f, col):
    # Each member assesses the same object across three perturbations.
    v = compare(z, f, b, col)
    typ = classify(z)
    if typ == "vehicle_type":
        text = z["expr"].lower()
        key = re.search(r"\b(small|large) vehicle\b", text)[1]
        q = physical(z) * (1 if key == "large" else -1)
        v = v + q[None, :] * (0.8 + 0.2 * np.tanh((b[:, 6] - b[:, :3].mean(1)) / 2))[:, None]
    return v


def holes(m):
    a = np.ascontiguousarray(np.pad(m.astype("uint8"), 1))
    cv2.floodFill(a, None, (0, 0), 2)
    return a[1:-1, 1:-1] != 2


def adjust(z, m, mode):
    if mode == "none":
        return m
    if mode == "fixed":
        return cv2.dilate(m.astype("uint8"), cv2.getStructuringElement(2, (3, 3))) > 0
    if mode == "region":
        # Targets denoting complete grounds include the area inside a closed rim.
        if z["keys"][0] in (
            "ground track field",
            "baseball field",
            "tennis court",
            "soccer ball field",
            "stadium",
            "basketball court",
            "roundabout",
            "swimming pool",
            "storage tank",
        ):
            return holes(m)
        return m
    raise ValueError(mode)


def band_measure(z, sides, cut):
    def measure(m):
        yy, xx = np.nonzero(mu.decode(m))
        if not len(xx):
            return 0.0
        w, h = z["size"]
        dist = {
            "left": xx / w,
            "right": (w - 1 - xx) / w,
            "top": yy / h,
            "bottom": (h - 1 - yy) / h,
        }
        ds = [dist[k] for k in sides] if sides else list(dist.values())
        if cut:
            return max(min(1, np.sum(d < 0.005) / max(2, np.sqrt(len(d)) * 0.18)) for d in ds)
        return (
            np.mean(
                [0.6 * (d < 0.04).mean() + 0.4 * np.exp(-np.quantile(d, 0.05) / 0.06) for d in ds]
            )
            if sides
            else 0.0
        )

    return np.median([[measure(b["m"]) for b in row] for row in z["banks"]], 1)


def cues(z, sides, opinions):
    n = len(z["items"])
    values = dict(off=np.zeros(n))
    for word in set(opinions) - {"off"}:
        vals = band_measure(z, sides, word == "cut")
        values[word] = vals - vals.max() if np.ptp(vals) >= 0.1 else np.zeros(n)
    return np.array([values[a] for a in opinions])


def hypothesis(z, t, anchor, direction, xy, p, b, readings, frame, control):
    """Agent output for A. No visual prediction or index is discarded."""
    congruent = p[:, :3].argmax(1) == b[:, 3:6].argmax(1)
    if anchor or len(z["keys"]) != 1:
        congruent[:] = False
    strength = float(congruent.mean())
    accept = bool(np.all(p[:, 3:6].argmax(1) == b[:, [9, 8, 7]].argmax(1)))
    border = np.zeros_like(xy[:, 0])[None, :].repeat(3, 0)
    if frame is not None:
        border = cues(z, frame["axes"], frame["active"])
    location = np.zeros_like(border)
    ordered = bool(
        re.search(
            r"\b(most|leftmost|rightmost|topmost|bottommost|extreme|furthest|farthest|corner|boundary|frame|edge|border)\b",
            z["original"].lower(),
        )
    )
    if not anchor and not ordered and (direction.any() or "middle" in t):
        boxes = np.array([mu.toBbox([a[h]["m"] for a in z["banks"]]) for h in range(3)])
        pts = np.median((boxes[:, :, :2] + boxes[:, :, 2:] / 2) / z["size"], 0)
        valid = (boxes[:, :, 2:] > 0).all(2).sum(0) >= 2
        pts[~valid] = xy[~valid]
        dist = np.abs(pts - 0.5 - direction / 3)
        zone = -np.linalg.norm(dist, axis=1)
        line = -np.linalg.norm(dist * abs(direction), axis=1)
        extreme = (pts - 0.5) @ direction / max(1, np.linalg.norm(direction))
        modes = np.stack([extreme, zone, line]) if direction.any() else np.stack([zone] * 3)
        choice = np.where(congruent, readings, 1) if not control else np.ones(3, int)
        chosen = modes[choice]
        location = np.clip(4 * (chosen - chosen.max(1, keepdims=True)), -1, 0)
    return 0.60 * border + 0.35 * location, strength, accept


def council(z, im, *, agents=True, frame=None, control=False):
    """Prepare shared evidence and return a decision function for the given image.

    A bank holds the original, contracted and expanded mask for one detection.
    The three agents nominate independently before review scores every detection.
    """
    if agents and control:
        raise ValueError("Use the deterministic control with agents=False")
    f = features(z)
    col = colors(z, im)
    if agents:
        p, b = plan(z, range(3))
    else:
        # No agent preferences enter query names, attributes or plurality.
        nq = max(x.get("query", 0) for x in z["items"]) + 1
        b = np.zeros((3, 10 + nq))
    t, anchor, xy, c = facts(z)
    direction = loc(t)
    attr = objectviews(z, b, f, col)
    conf = np.exp(c)
    q = np.array([x.get("query", 0) for x in z["items"]])
    rel = np.tanh((b[:, 10:] - b[:, 10:11]) / 1.5)
    lex = (0.45 * rel[:, q] - 0.62) * (q != 0)
    if agents:
        read = soft(p[:, :3] + 0.5 * b[:, 3:6]).argmax(1)
        views = soft(0.6 * p[:, [3, 4, 5]] + 0.7 * b[:, [9, 8, 7]]).argmax(1)
    else:
        views = np.arange(3)
    strength = 0.0
    accept = False
    if agents or control:
        if control:
            read = np.arange(3)
            p = np.zeros((3, 6))
        bonus, strength, accept = hypothesis(
            z, t, anchor, direction, xy, p, b, read, frame, control
        )
        attr = attr + bonus
    quality = np.array([[a["quality"] for a in r] for r in z["banks"]]).T
    # Spatial interpretations, landmark relations and relative order.
    unbound = dict(z, expr=t, keys=z["keys"][:1])
    place = np.array([rank(unbound, k, 4.0)[0] - c for k in range(3)])
    if "middle" in t or "corner" in t:
        place = 0.5 * place + 0.5 * place[1]
    relation = np.zeros_like(place)
    if anchor:
        relation = np.array([rank(dict(z, expr=t), k, 4.0)[0] - c for k in range(3)])
        place *= 0
    elif direction.any() and re.search(r"most|extreme|farthest|furthest|far (left|right)", t):
        delta = (xy[:, None] - xy[None, :]) * direction
        relation[:] = (
            np.clip(delta[:, :, direction != 0] / 0.22, -1, 1).mean(2) @ (conf**2) / sum(conf**2)
        )
    # Mask evidence for candidate scores is shared by both decoders.
    fit = np.zeros_like(place)
    if not anchor and (direction.any() or "middle" in t):
        for h in range(3):
            r = mu.toBbox([x[h]["m"] for x in z["banks"]])
            pos = np.where(
                (r[:, 2:] > 0).all(1)[:, None], (r[:, :2] + r[:, 2:] / 2) / z["size"], xy
            )
            dist = abs(pos - 0.5 - direction / 3)
            if direction.any() and "middle" not in t and "corner" not in t:
                dist *= abs(direction)
            fit[h] = -1.5 * np.linalg.norm(np.maximum(0, dist - 1 / 6), axis=1)
            if direction.any():
                span = (r[:, None, 2:] + r[None, :, 2:]) / (2 * np.array(z["size"]))
                delta = (pos[:, None] - pos[None, :]) * direction
                order = np.clip(delta / np.maximum(0.03, span), -1, 1)[:, :, direction != 0].mean(2)
                fit[h] += 0.15 * (order @ (conf**2) / sum(conf**2))
    cache = {}

    def edge(m, r):
        return cv2.dilate(m.astype("uint8"), cv2.getStructuringElement(2, (3, 3)), iterations=r) > 0

    def scores(r, h, peers):
        s = np.tile(c, (len(r), 1))
        s += place[r] + (lex.mean(0) if peers else lex)
        s += relation[r] + (attr.mean(0) if peers else attr)
        s += fit[h] + 0.5 * quality[h] + 0.35 * f[1]
        return s

    if agents:
        track = scores(read, views, False)
        nominees = track.argmax(1).tolist()
        initial = (track - track.max(1, keepdims=True)).mean(0)
    else:
        nominees = []
        initial = None

    def step(*, review=True, reconstruct=True, trace=None):
        if trace is not None:
            trace.update(
                nominees=nominees,
                active=review,
                reliability=strength,
                box_supported=accept,
                views=views.tolist(),
            )
            if agents:
                trace.update(initial=initial.tolist(), readings=read.tolist())
        if review:
            fixed = np.arange(3)
            check = scores(fixed, fixed, True)
            cost = check - check.max(1, keepdims=True)
            # Eq. (8), with the first-round term omitted only in the A-off control.
            result = (
                (0.25 * strength * initial if agents else 0.0)
                + np.median(cost, 0)
                + 0.5 * np.clip(cost, -2, 0).mean(0)
            )
            if trace is not None:
                trace.update(cost=(-result).tolist())
            j = int(result.argmax())
        elif agents:
            j = int(initial.argmax())
        else:
            assert z["count"] > 0 and z["items"][0]["s"] == max(
                x["s"] for x in z["items"][: z["count"]]
            )
            j = 0
        objs = [j]
        if agents or review:
            kind = mandate(z["original"], b, [int((conf >= 0.45 * conf.max()).sum())] * 3)[0]
            if kind == 1:
                objs += [k for k, x in enumerate(conf) if k != j and x >= max(0.25, 0.55 * conf[j])]

        def mask(k):
            vv = tuple(sorted(set(views))) if reconstruct else (0,)
            if len(vv) > 1 or (reconstruct and not accept):
                vv = (0, 1, 2)
            if (k, vv) not in cache:
                m = sum(mu.decode(z["banks"][k][h]["m"]) for h in vv) > len(vv) // 2
                cache[k, vv] = adjust(z, m, "region")
            return cache[k, vv]

        m = np.logical_or.reduce([mask(k) for k in objs])
        return tuple(objs), edge(m, max(0, round(min(z["size"]) / 480 - 1)))

    return step
