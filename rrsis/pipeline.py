"""One image and one expression to a binary mask. No annotations or cached proposals."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mu
import torch

from .foreground import dense, driving, make_context, parking, prepare
from .frame import frame_choice
from .instances import council
from .models import MODELS, SEARCH, Eye, Peer, Shared, Vision, check_tokens
from .prompts import box, dedup, normalize, parse, prompts, queries, ris_vocabulary

CONTEXT = (
    "road",
    "parking lot",
    "cars driving on road",
    "parked cars",
    "moving vehicles",
    "parking spaces",
    "street",
    "driveway",
    "road markings",
)


def grid(mask):
    """Nearest-neighbor resampling to the evaluation grid."""
    return (
        np.asarray(
            Image.fromarray(mask.astype("uint8")).resize((480, 480), Image.Resampling.NEAREST)
        )
        > 0
    )


def encode_masks(logits):
    """Threshold on the evaluation grid and encode a stack of masks in COCO RLE."""
    resized = torch.nn.functional.interpolate(
        logits[None].float(), (480, 480), mode="bilinear", align_corners=False
    )[0]
    data = (resized > 0).byte().cpu().numpy().transpose(1, 2, 0)
    masks = mu.encode(np.asfortranarray(data))
    for r in masks:
        r["counts"] = r["counts"].decode()
    return masks


class Segmenter:
    """Load the frozen models once. Reuse an instance for sequential image requests."""

    @torch.inference_mode()
    def __init__(self, profile, weights, itc_root=None):
        if profile not in ("rrsisd", "risbench", "refsegrs"):
            raise ValueError("Unknown profile")
        self.profile = profile
        weights = Path(weights).expanduser().resolve()
        if not weights.is_dir():
            raise FileNotFoundError(f"Missing weights directory {weights}. See WEIGHTS.md.")
        if profile != "refsegrs" and (itc_root is None or not Path(itc_root).expanduser().is_dir()):
            raise FileNotFoundError("Specify --itc-root for instance inference. See WEIGHTS.md.")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "A CUDA GPU with BF16 support is required. For CPU tests see README.md."
            )
        cv2.setNumThreads(1)
        self.agents = [Peer(name, weights) for name in MODELS]
        for agent in self.agents:
            check_tokens(agent)
        if profile == "refsegrs":
            self.net = Vision(weights)
        else:
            self.retrievers = [Peer(name, weights) for name in SEARCH[:2]] + [self.agents[2]]
            self.det = Shared(weights, Path(itc_root).expanduser())
            self.eye = Eye(weights)
            self.vocab = self.det.names.copy()
            if profile == "risbench":
                self.vocab, self.names, self.pattern = ris_vocabulary(self.vocab)

    @torch.inference_mode()
    def predict(self, image: Image.Image, expression: str):
        """Return a 480 x 480 Boolean array and the zero-based selected candidate indices."""
        if not expression.strip():
            raise ValueError("The expression must contain text")
        image = image.convert("RGB")
        if self.profile == "refsegrs":
            indices, mask = self._foreground(image, expression)
        else:
            indices, mask = self._instances(image, expression)
        return grid(mask), [int(j) for j in indices]

    def _instances(self, image, raw):
        if self.profile == "rrsisd":
            text, keys = raw, parse(raw)
        else:
            text, keys = normalize(raw, self.names, self.pattern)
        q = queries(text.lower(), keys[0])
        search = [agent.bid(raw, q) for agent in self.retrievers]
        self.det.names = list(dict.fromkeys(self.vocab + keys))
        detections = self.det.detect(image, keys)
        items = [a for j, a in enumerate(detections[keys[0]]) if j < 3 or a["s"] > 0.04][:16]
        if not items:
            return (), np.zeros((image.height, image.width), dtype=bool)
        count = len(items)
        ask = {0}
        for row in search:
            ask.update(np.argsort(-np.asarray(row[10:]), kind="stable")[:2].tolist())
        if len(ask) > 1:
            alternatives = [q[j] for j in sorted(ask) if j > 0]
            self.det.names = list(
                dict.fromkeys([x for x in self.det.names if x != keys[0]] + alternatives)
            )
            more = self.det.detect(image, alternatives)
            for j in sorted(ask - {0}):
                for x in more[q[j]][:5]:
                    if x["s"] > 0.03 and dedup(items, x):
                        items.append(dict(x, query=j))
        z = dict(
            expr=text,
            original=raw,
            size=image.size,
            keys=keys,
            q=q,
            items=items,
            refs=detections[keys[1]] if len(keys) > 1 else [],
            count=count,
            banks=self.eye.propose(image, items),
        )
        z["bids"] = [a.bid(raw, q) for a in self.agents[:2]] + [search[-1]]
        z["plan"] = [a.propose(z) for a in self.agents]
        info = box(z)
        frame = None
        if "frame" in info["slots"]:
            frame = dict(axes=info["axes"], active=[frame_choice(a, info) for a in self.agents])
        return council(z, image, frame=frame)()

    def _decode(self, features, prompt):
        inputs = self.net.p(text=prompt, return_tensors="pt").to("cuda")
        result = self.net.m(
            vision_embeds=features,
            input_ids=inputs.input_ids,
            attention_mask=inputs.get("attention_mask"),
        )
        sem = getattr(result, "semantic_seg", None)
        if sem is None:
            sem = getattr(result, "semantic_segmentation", None)
        if sem is None:
            raise RuntimeError(
                "SAM 3 did not return semantic masks. Check the Transformers version."
            )
        return result, encode_masks(sem.reshape(-1, *sem.shape[-2:]))[0]

    def _foreground(self, image, text):
        q = prompts(text)
        answers = {}
        ctx = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = self.net.encode(image)
            for prompt in q:
                result, semantic = self._decode(features, prompt)
                score = result.pred_logits[0].float().sigmoid()
                vals, ix = score.topk(min(100, score.numel()))
                use = (vals > 0.025) | (torch.arange(len(vals), device="cuda") < 3)
                answers[prompt] = dict(
                    p=float(result.presence_logits.sigmoid().item()),
                    score=vals[use].tolist(),
                    m=encode_masks(result.pred_masks[0, ix[use]]),
                    sem=semantic,
                )
            if parking(text) or driving(text):
                ctx = {}
                for name in CONTEXT:
                    sem = (
                        answers[name]["sem"] if name in answers else self._decode(features, name)[1]
                    )
                    ctx[name] = mu.decode(sem) > 0
                ctx = make_context(ctx)
        bank = prepare(dict(expr=text, answers=answers))
        bids = np.array([a.bid(text, q) for a in self.agents])
        return dense(text, bank, bids, ctx)()
