"""Frozen visual models for instance and dense segmentation."""

import json
import sys
from pathlib import Path

import torch
import torchvision as tv
from PIL import Image

from .prompts import question


class Grounder:
    """InternVL3.5-4B predicts one normalized box for each view."""

    def __init__(self, weights: Path):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        path = weights / "InternVL3_5-4B-HF"
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.net = (
            AutoModelForImageTextToText.from_pretrained(
                path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
            )
            .eval()
            .cuda()
        )

    def _prompt(self, expression):
        message = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question(expression)}],
            }
        ]
        return (
            self.processor.apply_chat_template(
                message, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            + "<box>["
        )

    @torch.inference_mode()
    def generate(self, images, expressions):
        inputs = self.processor(
            images=images,
            text=[self._prompt(t) for t in expressions],
            padding=True,
            return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        inputs = inputs.to("cuda")
        offset = inputs.input_ids.shape[-1]
        tokens = self.net.generate(**inputs, do_sample=False, max_new_tokens=21)
        return self.processor.tokenizer.batch_decode(tokens[:, offset:], skip_special_tokens=True)


class Detector:
    """ITC-OVAD with the complete LAE-1M state dictionary."""

    def __init__(self, weights: Path, itc_root: Path):
        root = itc_root.resolve()
        config = root / "configs/itc-ovad/eval_lae1m.yml"
        if not config.is_file():
            raise FileNotFoundError(f"Missing {config}. Run python -m rrsis.prepare instances.")
        for tower in ("Image", "Text"):
            path = root / f"src/nn/backbone/CLIP_encoder/Clip{tower}Backbone.py"
            if any(
                line.strip() == "self.init_parameters()" for line in path.read_text().splitlines()
            ):
                raise RuntimeError(
                    "Use the detector checkout from python -m rrsis.prepare instances"
                )

        # Upstream uses absolute imports under 'src'. Scope the extra search path
        # to detector construction and avoid changing the working directory.
        sys.path.insert(0, str(root))
        try:
            from src.core import YAMLConfig

            model = YAMLConfig(str(config)).model
        finally:
            sys.path.remove(str(root))
        checkpoint_path = weights / "ITC-OVAD/itc_ovad_lae1m.pth"
        if not checkpoint_path.exists() and (checkpoint_path.parent / "itc.pth").is_file():
            checkpoint_path = checkpoint_path.parent / "itc.pth"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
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
                {"box": b, "s": p}
                for b, p in zip(boxes[indices].tolist(), s[indices].tolist())
                if b[2] - b[0] > 1 and b[3] - b[1] > 1
            ]
        return result


class BoxDecoder:
    """Reuse one SAM ViT-L image embedding across the three boxes per detection."""

    def __init__(self, weights: Path):
        from transformers import SamModel, SamProcessor

        path = weights / "sam-vit-large"
        self.p = SamProcessor.from_pretrained(path, local_files_only=True)
        self.sam = SamModel.from_pretrained(path, local_files_only=True).eval().cuda()

    @torch.inference_mode()
    def propose(self, im, items):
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
            out = self.sam(image_embeddings=embedding, input_boxes=prompts, multimask_output=False)
        masks = self.p.image_processor.post_process_masks(
            out.pred_masks.float(), inputs.original_sizes, inputs.reshaped_input_sizes
        )[0][:, 0]
        if len(masks) != len(boxes):
            raise RuntimeError("Expected one mask per SAM box prompt")
        return masks.bool().cpu().numpy().reshape(len(items), 3, im.height, im.width)


class DenseDecoder:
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
