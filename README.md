# Candidate Association and Selective Reinspection for Training-Free Referring Remote Sensing Image Segmentation

Predict a binary mask for an English expression in an aerial or satellite image. Use the dataset profile that matches the annotation protocol.

| Profile | Task | Frozen models |
| --- | --- | --- |
| `rrsisd` | Instance selection on RRSIS-D | ITC-OVAD, SAM ViT-L, InternVL3.5-4B |
| `risbench` | Instance selection on RISBench | ITC-OVAD, SAM ViT-L, InternVL3.5-4B |
| `refsegrs` | Region selection on RefSegRS | SAM 3 |

## Setup

Run the commands from the repository root on Linux x86-64 with Python 3.12, Git and one visible BF16-capable CUDA GPU. The reference environment uses PyTorch 2.6.0 with CUDA 12.4. Install the packages in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m rrsis --help
python -m rrsis.evaluate --help
```

Read [Model setup](WEIGHTS.md) for access requirements, revisions and checksums. Prepare only the branches you need.

```bash
python -m rrsis.prepare instances
python -m rrsis.prepare foreground
```

## Predict one mask

Replace the image paths with your own and choose a new PNG path for each output.

```bash
python -m rrsis --profile rrsisd --image images/harbor.jpg \
    --text "the ship on the left" --output outputs/ship.png
python -m rrsis --profile risbench --image images/traffic.png \
    --text "the vehicle near the bridge" --output outputs/vehicle.png
python -m rrsis --profile refsegrs --image images/road.tif \
    --text "light-duty vehicle driving on the road" --output outputs/cars.png
```

The output is a 480 × 480 PNG with foreground 255 and background 0. The last line of standard output reports the selected zero-based indices and foreground pixel count. For repeated inference, initialize `rrsis.pipeline.Segmenter(profile)` once and call `mask, indices = model.predict(pil_image, expression)` for each pair.

### How instance expressions are interpreted

- Geometry and reflected queries use the same [spatial vocabulary](rrsis/language.py). Compass directions assume north at the top of the image and east at the right. There is no georeferencing step. The parser recognizes compound directions, leaves words such as *bright* and *rooftop* intact and reads *located right above* as directly above.
- Common fronted location phrases are reordered for detection and geometry. For *Near the harbor is a ship*, the ship supplies the candidate class and the harbor supplies the reference class. The visual grounder still receives the original target sentence in the original view.
- [Group selection](rrsis/grouping.py) reads number cues from the target noun phrase. It ranks distinct boxes by the fused score and applies spatial constraints. Extra boxes must pass the detector confidence threshold and overlap checks. Explicit counts cap the output. Fewer objects may be returned if the detector misses a target. If every box violates a directional constraint, the highest-ranked box is retained as a fallback.

These rules cover a fixed English vocabulary and common sentence patterns. Ambiguous descriptions, nested clauses and unsupported category names can still produce incorrect roles or counts.

## Prepare benchmark data

Obtain images, labels and split lists from the dataset providers under their terms. Keep the extracted directory structure. The following paths are relative to each `--data` root. For RefSegRS, point to the directory that contains the phrase list, even when the archive nests it inside another directory.

| Dataset | Required files | Test expressions |
| --- | --- | ---: |
| [RRSIS-D](https://github.com/Lsan2401/RMSIN) | `rrsisd/refs(unc).p`, `rrsisd/instances.json`, `images/rrsisd/JPEGImages/*.jpg` | 3,481 |
| [RISBench](https://github.com/HIT-SIRS/CroBIM) | `phrases_test.jsonl` and its relative image and mask paths, usually `img_rgb/` and `mask/` | 16,159 |
| [RefSegRS](https://github.com/zhu-xlab/rrsis) | `output_phrase_test.txt`, `images/<id>.tif`, `masks/<id>.tif` | 1,817 |

[Data loading](rrsis/datasets.py) preserves split order and repeated images. RRSIS-D uses the first raw sentence of each matching reference and joins its annotation by ID. Use the original trusted reference file. For multiple RLE components, a pixel must belong to exactly one component. RISBench uses `image`, `mask` and `phrase` on each JSON line. RefSegRS uses the first field of each line as the image and mask stem and the rest as the phrase.

## Evaluate the test sets

Use a new directory for each run. The evaluator loads the models once and processes one image and expression at a time. The default split is `test`. An incomplete official test list raises an error. Use `--split val` or `--split train` for the corresponding release files. For a short installation check, add `--limit 3` and choose a separate output directory. The limit is recorded in the summary.

```bash
python -m rrsis.evaluate --profile rrsisd --data data/RRSIS-D \
    --output outputs/rrsisd-full --save-masks
python -m rrsis.evaluate --profile risbench --data data/RISBench \
    --output outputs/risbench-full
python -m rrsis.evaluate --profile refsegrs --data data/RefSegRS \
    --output outputs/refsegrs-full
```

- `run.json` records the settings and a signature of the code, ordered records and file metadata.
- `scores.jsonl` records one result per expression, with pixel counts, IoU, boundary scores, selected indices and hashes for matching images and labels. Per-expression scores are fractions.
- `summary.json` reports percentages for the whole run. A failed example stops evaluation and the completed records remain on disk.
- `--save-masks` writes `masks/000001.png`, `masks/000002.png` and so on in one-based expression order.

After an interruption, repeat the same accuracy command with `--resume`. Keep the inputs, software, model files, paths and options unchanged. A completed run can be summarized again this way without loading a model. Use one writer per output directory.

### Selection ablations and paired differences

| `--variant` | Instance policy |
| --- | --- |
| `full` | Use additional views when eligible rankings disagree. |
| `fixed` | Use detector, geometry and appearance scores with the visual grounder disabled. |
| `initial` | Combine the detector and position priors with two target observations. |
| `dual` | Apply the full ranking to the initial views, including available landmark observations. Stop before reinspection. |
| `exhaustive` | Collect additional views for every eligible expression. |

These options share the same mask reconstruction. RefSegRS supports `full`. The command below compares each instance control to the completed full run. Repeat with `--profile risbench`, `--data data/RISBench` and the matching output names for the second dataset.

```bash
for variant in fixed initial dual exhaustive
do
    python -m rrsis.evaluate --profile rrsisd --data data/RRSIS-D \
        --variant "$variant" --output "outputs/rrsisd-$variant" \
        --compare outputs/rrsisd-full
done
```

`--compare` reports current minus reference mIoU in percentage points. The evaluator checks expression IDs, text, images, evaluation masks and ordering before calculating the paired difference. The 95% percentile interval uses 10,000 bootstrap draws with seed 20261219. Each draw resamples whole groups of identical RGB images with replacement, keeping the expressions within each group together and weighting each expression equally.

### Compare against the original parser

The original [inference release](https://github.com/liuyk97/Multi-Agent-RRSIS/tree/bbd08f4122b9e50a277bf22d72e5036f78ab71c7) predates the language corrections. To measure the change with one evaluation protocol, export that version to a separate directory and copy only the two evaluation modules into it. This example requires the earlier Git commit in the local history and uses the default model paths. Run both commands in the same environment. The first command uses the original model code with its default policy.

```bash
root="$PWD"
baseline="$(mktemp -d)"
git archive bbd08f4122b9e50a277bf22d72e5036f78ab71c7 rrsis | tar -x -C "$baseline"
cp rrsis/datasets.py rrsis/evaluate.py "$baseline/rrsis/"
(
    cd "$baseline" || exit 1
    python -m rrsis.evaluate --profile risbench --data "$root/data/RISBench" \
        --weights "$root/weights" --itc-root "$root/third_party/ITC-OVAD" \
        --output "$root/outputs/risbench-original"
)
python -m rrsis.evaluate --profile risbench --data data/RISBench \
    --output outputs/risbench-repaired --compare outputs/risbench-original
```

Use the same split, weight files and device for both versions. Compare masks by expression ID. If the parser changes the target category, the two candidate lists can differ even when the selected numerical index is identical.

### Timing

```bash
python -m rrsis.evaluate --profile risbench --data data/RISBench \
    --variant full --timing --output outputs/risbench-time-full
```

Run each policy separately on the same GPU. Python's random sampler draws 210 records without replacement from the ordered split with seed 20261216. Ten pairs warm up the models. The next 200 measure elapsed time from reading the image through receiving the mask, with CUDA synchronization before and after each pair. Model loading and scoring are outside the timed interval. The run writes sampled IDs, per-pair latency and peak PyTorch allocation to `timing.json`. The summary reports mean, median and 95th percentile latency in milliseconds and peak allocated bytes.

### Offline evaluation and custom data

Score saved binary PNGs without a GPU. Keep exactly the same input order, split and limit as the prediction run.

```bash
python -m rrsis.evaluate --profile rrsisd --data data/RRSIS-D \
    --predictions outputs/rrsisd-full/masks --output outputs/rrsisd-rescored
```

For custom data, replace `--data PATH` with `--manifest data/custom.jsonl`. Each line gives an image, phrase and binary reference mask. Paths are relative to the JSONL file. The optional `id` must be unique. The profile still determines the inference pipeline. The summary labels these runs `custom`.

```json
{"id":"scene1-ship","image":"images/scene1.jpg","phrase":"the ship on the left","mask":"masks/ship.png"}
```

### Metrics

The evaluator uses a 480 × 480 grid. Binary masks are resized with nearest-neighbor interpolation. For multichannel label and prediction files, positive values in the first channel indicate foreground. SAM 3 logits are interpolated bilinearly and thresholded at zero in the inference pipeline.

- **mIoU** averages per-expression IoU. Empty unions contribute zero. **oIoU** divides total intersection by total union.
- **Pr@0.5** through **Pr@0.9** count expressions whose IoU reaches the specified threshold, including equality.
- **B-IoU** compares the 14-pixel inner boundary bands. **BF1@2** and **BF1@6** match one-pixel inner contours within Euclidean tolerances of two and six pixels. Both boundary metrics assign zero if either mask is empty.

The evaluator scores predictions from the current checkout. Record the commit and model revisions with each result. Changes to the parser, weights or inference batching can affect the selected candidates. The commands cover the method and the listed controls. Published baselines and separate third-party systems require their own implementations.

## CPU tests

The tests use synthetic examples and run without models, benchmark files or a GPU. In a separate Python 3.12 environment, the following dependencies also support offline scoring.

```bash
python -m pip install numpy==2.2.6 Pillow==12.2.0 opencv-python-headless==5.1.0.95 pycocotools==2.0.11
python -m unittest discover -s tests -v
```
