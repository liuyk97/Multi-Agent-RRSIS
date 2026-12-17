"""Semantic and instance agreement, context filtering and foreground recovery."""

import cv2
import numpy as np
from pycocotools import mask as mu


from .instances import soft
from .prompts import category


def stat(m, g):
    b = int(np.sum(m & g))
    u = int(np.sum(m | g))
    return [b, u, b / max(1, u)]


def decode(r):
    return mu.decode(r).astype(bool)


def union(r, thr):
    ms = [m for m, s in zip(r["m"], r["score"]) if s >= thr]
    return decode(mu.merge(ms)) if ms else np.zeros((480, 480), bool)


def support(cc, n, m):
    return np.bincount(cc[m], minlength=len(n)) / np.maximum(1, n)


def expand(m, r=6):
    return cv2.dilate(m.astype("uint8"), cv2.getStructuringElement(2, (2 * r + 1, 2 * r + 1))) > 0


def driving(t):
    return "driving" in t or t.endswith(" on the road")


def parking(t):
    return "in the parking" in t


def linked(seed, proposal):
    # Only connected components that intersect an accepted seed can grow.
    n, cc = cv2.connectedComponents(proposal.astype("uint8"))
    keep = np.bincount(cc[seed], minlength=n) > 0
    keep[0] = False
    return seed | keep[cc]


def make_context(ctx):
    features = []
    for k in [
        "road",
        "parking lot",
        "cars driving on road",
        "parked cars",
        "moving vehicles",
        "parking spaces",
        "street",
        "driveway",
        "road markings",
    ]:
        m = ctx[k]
        if k in ("road", "street", "parking lot", "driveway", "parking spaces"):
            m = expand(m)
        if k == "road markings":
            m = expand(m, 12)
        features.append(m)
    return features


def prepare(z):
    t = z["expr"]
    names = list(z["answers"])
    n = max(3, names.index(t) + 1)
    a = list(z["answers"].values())[:n]
    sem = [decode(r["sem"]) for r in a]
    top = [decode(r["m"][0]) for r in a]
    inst = [union(r, max(0.12, 0.42 * r["score"][0])) for r in a]
    agreement = np.array([stat(s, m)[2] for s, m in zip(sem, inst)])
    quality = np.array([0.4 * r["p"] + 0.3 * r["score"][0] for r in a]) + 0.35 * agreement
    quality[0] += 0.26
    return a, sem, top, inst, quality


def social(src, ctx, d, drive):
    n, cc, stats, xy = cv2.connectedComponentsWithStats(src.astype("uint8"))
    area = stats[:, 4]
    f = np.array([support(cc, area, m) for m in ctx])
    # Distance to nearby vehicles normalized by their scale.
    dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
    diam = np.sqrt(area.astype(float))
    norm = dist / np.maximum(1, (diam[:, None] + diam[None, :]) * 0.5)
    norm[:, 0] = np.inf
    norm[area < 8, :] = np.inf
    norm[:, area < 8] = np.inf
    packed = (norm < 2).sum(1) >= 3
    x = np.tanh((d[:, 0] - d[:, 1]) / 2)
    a = soft(x[:, [0, 2, 2, 6, 8, 9]]) @ f[[0, 2, 4, 6, 7, 8]]
    b = soft(-x[:, [1, 3, 7]]) @ f[[1, 3, 5]]
    direct = f[2] - f[3]
    vote = a - b
    margin = vote - 0.25 - 0.3 * packed
    ok = (margin > 0).all(0) if drive else (direct <= 0.25) | (packed & (vote.mean(0) < 0.25))
    mask = src & ok[cc]
    return mask if mask.any() else src


def supported_seed(t, bank, j):
    a, sem, _, inst, _ = bank
    if category(t) in ("road", "impervious surface", "sidewalk", "bikeway"):
        return sem[j] | inst[j]
    # One semantic mask and one high-confidence instance union per prompt.
    keep = sem[j] & ((np.sum(sem, 0) + np.sum(inst, 0)) > len(a))
    return keep if keep.any() else sem[j]


def transfer(sem, inst, lex):
    # Each agent may challenge the primary category. The alternate must be at
    # least as consistent between SAM 3 heads as the primary prompt.
    def iou(s, t):
        return np.sum(s & t) / max(1, np.sum(s | t))

    weights = np.zeros(len(sem))
    ref = iou(sem[0], inst[0])
    for k in np.flatnonzero(lex.max(0) > 0):
        support = iou(sem[k], inst[k])
        if support >= ref:
            weights[k] = iou(sem[0], sem[k]) * support
    return weights


def dense(t, bank, b, ctx, d=None, *, agents=True):
    """Rank category prompts, then reconstruct the foreground for the winner."""
    a, sem, top, inst, quality = bank
    n = len(a)
    if agents:
        lex = np.tanh((b[:, 10 : 10 + n] - b[:, 10:11]) / 2)
        own = lex.argmax(1)
        # Preserve raw nominations. If all three conflict, A withholds the recovery preference.
        supported = len(set(own)) < 3
        votes = own if supported else np.arange(3)
        thresholds = 0.12 - 0.025 * np.tanh((b[:, 7] - b[:, 8]) / 2) if supported else [0.12] * 3
    else:
        # Fixed three category prompts, equal contextual weights, fixed threshold.
        assert n >= 3
        votes = np.arange(3)
        thresholds = [0.12] * 3
    # Once the target is known, contextual geometry is measured with the same
    # equal weights in every arm. No language-dependent second reweighting.
    if ctx is not None:
        d = np.zeros((3, 2, 10))
    surface = category(t) in ("road", "impervious surface", "sidewalk", "bikeway")
    other = (np.sum(sem, 0) >= 2) & (np.sum(inst, 0) >= 2)

    def step(*, review=True, reconstruct=True, trace=None):
        if trace is not None:
            trace.update(
                nominees=own.tolist() if agents else [],
                active=review,
                recovery=list(map(int, votes)),
            )
        if review:
            overlap = transfer(sem, inst, lex) if agents else np.zeros(n)
            review_scores = quality + 0.15 * lex.mean(0) + 0.26 * overlap if agents else quality
            j = int(np.argmax(review_scores))
            if trace is not None:
                trace.update(prior_share=overlap.tolist(), review_scores=review_scores.tolist())
        elif agents:
            pool = np.unique(own)
            j = int(pool[np.argmax(lex.mean(0)[pool])])
        else:
            j = 0
        if not reconstruct:
            return (j,), sem[j]
        seed = supported_seed(t, bank, j)
        if ctx is not None:
            seed = social(seed, ctx, d, driving(t))
        weak = [union(a[k], thr) for k, thr in zip(votes, thresholds)]
        add = union(a[j], 0.12) & (np.sum(weak, 0) > len(weak) // 2)
        if not surface:
            add &= other
        if category(t) in ("impervious surface", "road"):
            seed = seed | add
        else:
            seed = linked(seed, add)
        return (j,), seed

    return step
