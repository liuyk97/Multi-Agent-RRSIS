"""Download only the frozen models required by one inference branch."""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

ITC_REV = "a9cf52850fead3447c6a9c8ae1c00634a088e4cf"


def prepare_detector(root):
    if root.exists():
        if not (root / "configs/itc-ovad/eval_lae1m.yml").is_file():
            raise FileExistsError(f"Refusing to modify {root}")
        return
    root.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        source = Path(temp) / "ITC-OVAD"
        subprocess.run(
            ["git", "clone", "--no-checkout", "https://github.com/GT-Wei/ITC-OVAD.git", source],
            check=True,
        )
        subprocess.run(["git", "-C", source, "checkout", "--detach", ITC_REV], check=True)
        # Both CLIP towers come from the complete LAE-1M checkpoint.
        for tower in ("Image", "Text"):
            f = source / f"src/nn/backbone/CLIP_encoder/Clip{tower}Backbone.py"
            code = f.read_text().replace("import clip\n", "")
            code, count = re.subn(r"(?m)^([ \t]*)self\.init_parameters\(\)$", r"\1pass", code)
            if count != 1:
                raise RuntimeError(f"Unexpected initialization in {f.name}")
            f.write_text(code)
        source.rename(root)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For gated weights, request access from the model provider and run hf auth login.",
    )
    parser.add_argument("branch", choices=["instances", "foreground"])
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--itc-root", type=Path, default=Path("third_party/ITC-OVAD"))
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    def model(repo, revision=None):
        snapshot_download(
            repo,
            revision=revision,
            local_dir=args.weights / repo.split("/")[-1],
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "LICENSE*"],
        )

    if args.branch == "foreground":
        model("facebook/sam3")
    else:
        prepare_detector(args.itc_root)
        hf_hub_download(
            "Guoting/ITC-OVAD",
            "itc_ovad_lae1m.pth",
            revision="68c6c977ab01be6f8c8fcb478e5ca409263adc48",
            local_dir=args.weights / "ITC-OVAD",
        )
        model("facebook/sam-vit-large")
        model("OpenGVLab/InternVL3_5-4B-HF", "6bd4487402110ef9889ba50eb7aefeb302526fed")


if __name__ == "__main__":
    main()
