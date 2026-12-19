"""Single-image prediction CLI."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Segment the objects described by an English expression.",
        epilog="Prepare weights with python -m rrsis.prepare instances (rrsisd, risbench) "
        "or python -m rrsis.prepare foreground (refsegrs).",
    )
    parser.add_argument(
        "--profile",
        choices=("rrsisd", "risbench", "refsegrs"),
        required=True,
        help="Use the matching vocabulary and visual backbone.",
    )
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--itc-root", type=Path, default=Path("third_party/ITC-OVAD"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New binary PNG, 480 x 480, foreground 255."
    )
    a = parser.parse_args()
    if not a.image.is_file():
        parser.error(f"Image not found: {a.image}")
    if not a.text.strip():
        parser.error("--text cannot be blank")
    if a.output.suffix.lower() != ".png" or a.output.exists():
        parser.error("--output must be a new .png file")
    from PIL import Image

    from .pipeline import Segmenter

    try:
        with Image.open(a.image) as source:
            image = source.convert("RGB")
        model = Segmenter(a.profile, a.weights, a.itc_root)
        mask, selected = model.predict(image, a.text)
        a.output.parent.mkdir(exist_ok=True, parents=True)
        with a.output.open("xb") as dst:
            Image.fromarray(mask.astype("uint8") * 255).save(dst, format="PNG")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    print(
        json.dumps(
            {"output": str(a.output), "selected": selected, "foreground_pixels": int(mask.sum())}
        )
    )


if __name__ == "__main__":
    main()
