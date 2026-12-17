# Multi-Agent Nomination and Candidate Review for Training-Free Referring Remote Sensing Image Segmentation

Predict a binary mask from a remote sensing image and an English referring expression.

## Setup

Use Python 3.12 on Linux with a BF16-capable NVIDIA GPU. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m rrsis --help
```

Follow [Model setup](WEIGHTS.md) to download the shared language models and the visual models for your profile. Use `--weights PATH` and `--itc-root PATH` to override the default paths.

| Profile | Visual models | Input |
| --- | --- | --- |
| `rrsisd` | ITC-OVAD and SAM ViT-L | Include a recognized class name. |
| `risbench` | ITC-OVAD and SAM ViT-L | Use a supported class name or alias. |
| `refsegrs` | SAM 3 | Use lowercase category phrases. |

Each profile uses benchmark-specific vocabulary and rules. See [prompts.py](rrsis/prompts.py) for supported terms.

## Inference

Replace the image paths with your own and choose a new PNG path for each output.

```bash
python -m rrsis --profile rrsisd --image images/harbor.jpg \
    --text "the ship on the top" --output outputs/ship.png

python -m rrsis --profile risbench --image images/traffic.png \
    --text "the vehicle at the bottom edge" --output outputs/vehicle.png

python -m rrsis --profile refsegrs --image images/road.tif \
    --text "light-duty vehicle driving on the road" --output outputs/cars.png
```

The 480 × 480 output mask uses 255 for foreground and 0 for background. The last line on stdout is JSON with the output path, selected indices and foreground pixel count.

## CPU tests

To run the tests without weights or a GPU, install only the following dependencies in a clean Python 3.12 environment.

```bash
python -m pip install numpy==2.2.6 Pillow==12.2.0 opencv-python-headless==5.1.0.95 pycocotools==2.0.11
python -m unittest discover -s tests -v
```
