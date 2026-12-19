"""Run a frozen segmenter on one RGB image and one referring expression."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .foreground import predict_foreground
from .instances import instances
from .prompts import dedup, locate, normalize, normalize_rrs, queries, ris_vocabulary


class Segmenter:
    """Load once per profile and reuse for successive image-expression pairs."""

    def __init__(self, profile, weights="weights", itc_root="third_party/ITC-OVAD", variant="full"):
        if profile not in ("rrsisd", "risbench", "refsegrs"):
            raise ValueError(f"Unknown profile {profile!r}")
        allowed = (
            ("full",)
            if profile == "refsegrs"
            else ("full", "fixed", "initial", "dual", "exhaustive")
        )
        if variant not in allowed:
            raise ValueError(f"Unsupported variant {variant!r} for {profile}")
        self.variant = variant
        self.profile = profile
        weights = Path(weights).expanduser().resolve()
        if not weights.is_dir():
            branch = "foreground" if profile == "refsegrs" else "instances"
            raise FileNotFoundError(f"Missing {weights}. Run python -m rrsis.prepare {branch}.")

        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Inference requires a CUDA GPU with BF16 support.")
        from .models import BoxDecoder, DenseDecoder, Detector, Grounder

        cv2.setNumThreads(1)
        if profile == "refsegrs":
            self.net = DenseDecoder(weights)
        else:
            self.detector = Detector(weights, Path(itc_root).expanduser())
            self.decoder = BoxDecoder(weights)
            self.grounder = None if variant == "fixed" else Grounder(weights)
            self.vocab = self.detector.names.copy()
            if profile == "risbench":
                self.vocab, self.names, self.pattern = ris_vocabulary(self.vocab)

    def predict(self, image: Image.Image, expression: str):
        """Return a 480 × 480 Boolean mask and the selected zero-based candidate indices."""
        if not expression.strip():
            raise ValueError("The referring expression is empty.")
        image = image.convert("RGB")
        if self.profile == "refsegrs":
            indices, mask = predict_foreground(self.net, image, expression)
        else:
            indices, mask = self._instances(image, expression)
            mask = np.asarray(Image.fromarray(mask).resize((480, 480), Image.Resampling.NEAREST))
        return mask, [int(i) for i in indices]

    def _candidates(self, image, raw):
        if self.profile == "rrsisd":
            text, keys = normalize_rrs(raw)
        else:
            text, keys = normalize(raw, self.names, self.pattern)
        primary = keys[0]
        terms = queries(text.lower(), primary)
        det = self.detector
        det.names = list(dict.fromkeys(self.vocab + keys))
        detections = det.detect(image, keys)
        items = [x for j, x in enumerate(detections[primary]) if j < 3 or x["s"] > 0.04][:16]
        if not items:
            return None

        # Batch all supplementary terms in one additional detector pass.
        if len(terms) > 1:
            det.names = list(dict.fromkeys([k for k in det.names if k != primary] + terms[1:]))
            extra = det.detect(image, terms[1:])
            for index, term in enumerate(terms[1:], 1):
                for candidate in extra[term][:5]:
                    if candidate["s"] > 0.03 and dedup(items, candidate):
                        items.append(dict(candidate, query=index))

        return {
            "expr": text,
            "original": raw,
            "size": image.size,
            "keys": keys,
            "items": items,
            "refs": detections[keys[1]] if len(keys) > 1 else [],
            "banks": self.decoder.propose(image, items),
        }

    def _instances(self, image, raw):
        scene = self._candidates(image, raw)
        if scene is None:
            return (), np.zeros((image.height, image.width), dtype=bool)
        return instances(
            scene,
            image,
            lambda phrase, views: locate(self.grounder, image, phrase, views),
            self.variant,
        )
