# Multi-Agent Reasoning for Training-Free Referring Remote Sensing Image Segmentation

Given an overhead image and an English expression, this package predicts a binary foreground mask. Three frozen language agents nominate targets independently. The review step scores every candidate, including candidates no agent nominated. Reconstruction then combines masks across prompts.

| Profile | Example expression | Visual models | Selection |
| --- | --- | --- | --- |
| `rrsisd` | the ship on the top | ITC-OVAD and SAM ViT-L | Compare detections under distinct spatial rules. |
| `risbench` | the vehicle at the bottom edge | ITC-OVAD and SAM ViT-L | Normalize category aliases before scoring instances. |
| `refsegrs` | light-duty vehicle driving on the road | SAM 3 | Check agreement between semantic and instance masks, then apply spatial constraints and recover foreground. |

This repository contains inference and small regression tests. You supply the image and the model files. Prediction runs locally without training data, ground-truth masks, precomputed detections or external model services.

## Try the decision rules on a CPU

Run all commands from the repository root. The tests use synthetic masks and fixed scores. They exercise the same spatial review and foreground reconstruction functions used in inference. They require no downloads beyond the four Python packages below.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 Pillow==12.2.0 opencv-python-headless==5.1.0.95 pycocotools==2.0.11
python -m unittest discover -s tests -v
```

## Segment an image

Use a Linux environment with Python 3.12 and a CUDA GPU that supports BF16. We tested one NVIDIA GeForce RTX 3090 (24 GB) per process. Use the same virtual environment as above, or create and activate a new one.

```bash
python -m pip install -r requirements.txt
python -m rrsis --help
```

Follow [Model setup](WEIGHTS.md) for the chosen profile. Download the shared language agents first. The dense profile requires only SAM 3 in addition to the agents. The instance profiles also require two retrieval models, SAM ViT-L and a separate ITC-OVAD checkout and checkpoint. Some model providers require access approval.

Replace the sample image paths below with your own. On a shared system, expose only your allocated GPU to the process.

```bash
python -m rrsis --profile rrsisd --image images/harbor.jpg \
    --text "the ship on the top" --output outputs/ship.png

python -m rrsis --profile risbench --image images/traffic.png \
    --text "the vehicle at the bottom edge" --output outputs/vehicle.png

python -m rrsis --profile refsegrs --image images/road.tif \
    --text "light-duty vehicle driving on the road" --output outputs/cars.png
```

The default model directory is `weights/`. Use `--weights PATH` and `--itc-root PATH` to use existing files elsewhere. The output must be a new PNG file. The mask uses the paper's **480 × 480** evaluation grid, with 255 for foreground and 0 for background. The final line of standard output is JSON with the file path, zero-based selected indices and foreground pixel count. An index identifies a detection for the instance profiles or a category prompt for the dense profile.

## Reuse loaded models

```python
from PIL import Image
from rrsis.pipeline import Segmenter

model = Segmenter("refsegrs", weights="weights")
with Image.open("images/road.tif") as image:
    mask, selected = model.predict(image, "light-duty vehicle driving on the road")
print(mask.shape, mask.dtype, selected)
```

Call `predict` sequentially for additional expressions. For the instance profiles, supply `itc_root="third_party/ITC-OVAD"` when constructing the model.

## Scope and limitations

- Choose a profile explicitly. The vocabulary and spatial rules reflect each benchmark. Use the category names and phrasing in [prompts.py](rrsis/prompts.py). The RRSIS-D profile requires a recognized class name. RefSegRS expects lowercase category phrases.
- All model weights stay frozen. Test-set feedback from the three benchmarks informed the inference rules during development. Evaluation on independent data remains necessary.
- Several objects can satisfy the same spatial relation. Review may select the wrong instance, and recovery may extend a road mask onto nearby pavement.
- The repository omits benchmark images, trained weights, experiment logs and evaluation caches. The upstream projects distribute the required models and detector code separately. Their respective terms apply.

## Implementation

| File | Role |
| --- | --- |
| [pipeline.py](rrsis/pipeline.py) | Image-to-mask inference for all three profiles |
| [models.py](rrsis/models.py) | Text scores, shared detection and mask decoding |
| [prompts.py](rrsis/prompts.py) and [frame.py](rrsis/frame.py) | Category normalization and calibrated border checks |
| [instances.py](rrsis/instances.py) | Instance ranking, candidate review and box-prompt fusion |
| [foreground.py](rrsis/foreground.py) | Dense prompt selection, filtering and recovery |
