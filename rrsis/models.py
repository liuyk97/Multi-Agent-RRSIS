"""Frozen language agents and visual backbones for single-image inference."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision as tv
from PIL import Image
from pycocotools import mask as mu
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = ("Qwen3.5-0.8B", "Llama-3.2-1B-Instruct", "gemma-3-1b-it")
# The instance branch uses two additional models for retrieval. It reuses Gemma.
SEARCH = ("Qwen2.5-0.5B-Instruct", "SmolLM2-360M-Instruct", MODELS[-1])


class Peer:
    """Score textual hypotheses by the next-token logit difference for yes and no."""

    def __init__(self, name: str, weights: Path):
        path = weights / name
        self.t = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self.t.pad_token_id is None:
            self.t.pad_token = self.t.eos_token
        self.t.padding_side = "left"
        self.m = (
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
            .eval()
            .cuda()
        )
        self.yn = [self.t.encode(x, add_special_tokens=False)[-1] for x in (" yes", " no")]
        if self.yn[0] == self.yn[1]:
            raise ValueError(f"Indistinguishable answer tokens for {name}")

    @torch.inference_mode()
    def judge(self, claims):
        tokens = self.t(claims, padding=True, return_tensors="pt").to("cuda")
        logits = self.m(**tokens, use_cache=False, logits_to_keep=1).logits
        answers = logits[:, -1, self.yn].float()
        return (answers[:, 0] - answers[:, 1]).cpu().numpy().astype(float)

    def bid(self, text, queries):
        # The downstream scores use the ten slots in this order, then one per query.
        options = (
            "one particular object",
            "all matching instances",
            "a continuous surface or connected area",
            "an extreme position",
            "a region around the stated location",
            "a horizontal or vertical strip",
            "size relative to the other objects",
            "a large uncovered area",
            "a disputed edge",
            "the area near the center",
        )
        context = f"Aerial view. Request: {text}. "
        asks = [f"{context}Does the request specify {s}? Answer yes or no:" for s in options]
        asks.extend(
            f'{context}Would searching for "{q}" locate the target? Answer yes or no:'
            for q in queries
        )
        return self.judge(asks).tolist()

    def propose(self, z):
        if len(z["keys"]) > 1:
            clauses = [
                "in the named direction from the reference",
                "near the reference in the named direction",
                "far along the named direction from the reference",
            ]
        else:
            clauses = [
                "furthest towards the described side",
                "near the center of the specified image region",
                "in the specified horizontal or vertical band",
            ]
        clauses += [
            "the most prominent instance of this category",
            "the smaller instance",
            "the larger instance",
        ]
        context = f"Aerial image. Description: {z['expr']}. Is the intended object "
        return self.judge([f"{context}{s}? Answer yes or no:" for s in clauses]).tolist()


def check_tokens(peer):
    ids = [peer.t.encode(w, add_special_tokens=False) for w in (" yes", " no")]
    if ids != [[token] for token in peer.yn]:
        raise ValueError("Each answer must be a single token including the leading space")
    probe = peer.judge(
        [
            "Aerial image. Is the target a vehicle? Answer yes or no:",
            "Aerial image. Is this the leftmost object in the row? Answer yes or no:",
        ]
    )
    if len(probe) != 2 or not np.isfinite(probe).all():
        raise RuntimeError("Language model returned invalid next-token scores")


class Shared:
    """ITC-OVAD with the complete LAE-1M state dictionary."""

    def __init__(self, weights: Path, itc_root: Path):
        root = itc_root.resolve()
        config = root / "configs/itc-ovad/eval_lae1m.yml"
        if not config.is_file():
            raise FileNotFoundError(f"Missing {config}. See WEIGHTS.md for ITC-OVAD setup.")
        for tower in ("Image", "Text"):
            path = root / f"src/nn/backbone/CLIP_encoder/Clip{tower}Backbone.py"
            if any(
                line.strip() == "self.init_parameters()" for line in path.read_text().splitlines()
            ):
                raise RuntimeError("Apply the ITC-OVAD initialization edit in WEIGHTS.md first")

        # Upstream uses absolute imports under 'src'. Scope the extra search path
        # to detector construction and avoid changing the working directory.
        sys.path.insert(0, str(root))
        try:
            from src.core import YAMLConfig

            model = YAMLConfig(str(config)).model
        finally:
            sys.path.remove(str(root))
        checkpoint = torch.load(weights / "ITC-OVAD/itc.pth", map_location="cpu", weights_only=True)
        if "model" in checkpoint:
            checkpoint = checkpoint["model"]
        elif "ema" in checkpoint:
            checkpoint = checkpoint["ema"]["module"]
        model.load_state_dict(checkpoint, strict=True)
        self.m = model.deploy().cuda().eval()
        names = root / "class_text_dict/eval_detail_v1.5/DIOR_GZSD.json"
        self.names = [row[0] for row in json.loads(names.read_text())]

    @torch.inference_mode()
    def detect(self, im, keys):
        resized = im.resize((800, 800), Image.Resampling.BILINEAR)
        tensor = tv.transforms.functional.to_tensor(resized)[None].cuda()
        out = self.m(tensor, class_text=[self.names])
        boxes = tv.ops.box_convert(out["pred_boxes"][0], "cxcywh", "xyxy").clamp(0, 1)
        boxes = boxes * torch.tensor(im.size * 2, device="cuda")
        scores = out["pred_logits"][0].sigmoid()
        result = {}
        for key in dict.fromkeys(keys):
            s = scores[:, self.names.index(key)]
            indices = tv.ops.nms(boxes, s, 0.65)[:32]
            result[key] = [
                dict(box=b, s=p)
                for b, p in zip(boxes[indices].tolist(), s[indices].tolist())
                if b[2] - b[0] > 1 and b[3] - b[1] > 1
            ]
        return result


class Eye:
    """Reuse one SAM ViT-L image embedding across the three boxes per detection."""

    def __init__(self, weights: Path):
        from transformers import SamModel, SamProcessor

        path = weights / "sam-vit-large"
        self.p = SamProcessor.from_pretrained(path, local_files_only=True)
        self.sam = SamModel.from_pretrained(path, local_files_only=True).eval().cuda()

    @torch.inference_mode()
    def propose(self, im, items):
        if not items:
            return []
        inputs = self.p(images=im, return_tensors="pt").to("cuda")
        height, width = inputs.reshaped_input_sizes[0].tolist()
        scale = torch.tensor([width / im.width, height / im.height], device="cuda")
        boxes = []
        for item in items:
            x, y, r, s = item["box"]
            for factor in (0, -0.07, 0.09):
                u, v = (r - x) * factor, (s - y) * factor
                boxes.append(
                    [max(0, x - u), max(0, y - v), min(im.width, r + u), min(im.height, s + v)]
                )
        prompts = torch.tensor([boxes], device="cuda") * scale.repeat(2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            embedding = self.sam.get_image_embeddings(inputs.pixel_values)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.sam(image_embeddings=embedding, input_boxes=prompts, multimask_output=False)
        masks = self.p.image_processor.post_process_masks(
            out.pred_masks.float(), inputs.original_sizes, inputs.reshaped_input_sizes
        )[0][:, 0]
        quality = out.iou_scores[0, :, 0].float().tolist()
        rows = []
        for mask, score in zip(masks.byte().cpu().numpy(), quality, strict=True):
            rle = mu.encode(np.asfortranarray(mask))
            rle["counts"] = rle["counts"].decode()
            rows.append(dict(m=rle, quality=score))
        if len(rows) != len(boxes):
            raise RuntimeError("Expected one mask per SAM box prompt")
        return [rows[j : j + 3] for j in range(0, len(rows), 3)]


class Vision:
    """Encode a dense scene once before decoding the SAM 3 category prompts."""

    def __init__(self, weights: Path):
        from transformers import Sam3Model, Sam3Processor

        path = weights / "sam3"
        self.p = Sam3Processor.from_pretrained(path, local_files_only=True)
        self.m = Sam3Model.from_pretrained(path, local_files_only=True).eval().cuda()

    @torch.inference_mode()
    def encode(self, im):
        pixels = self.p(images=im, return_tensors="pt").pixel_values.cuda()
        return self.m.get_vision_features(pixel_values=pixels)
