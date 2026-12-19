"""Read expression-level examples from the three benchmark releases."""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

TEST_COUNTS = {"rrsisd": 3481, "risbench": 16159, "refsegrs": 1817}
GRID = (480, 480)


@dataclass(frozen=True)
class Example:
    key: str
    image: Path
    expression: str
    target: Path | dict | list


class _References(pickle.Unpickler):
    """The reference list contains plain Python data. Disallow pickled globals."""

    def find_class(self, module, name):
        raise ValueError(f"Unsupported object in references: {module}.{name}")


def _rrsisd(root, split):
    annotations = root / "rrsisd"
    with (annotations / "refs(unc).p").open("rb") as file:
        refs = _References(file).load()
    data = json.loads((annotations / "instances.json").read_text(encoding="utf-8"))
    anns = {a["id"]: a for a in data["annotations"]}
    if len(anns) != len(data["annotations"]):
        raise ValueError("Duplicate RRSIS-D annotation ID")
    for ref in refs:
        if ref["split"] != split:
            continue
        ann = anns[ref["ann_id"]]
        if ref["image_id"] != ann["image_id"]:
            raise ValueError(f"Image mismatch for reference {ref['ref_id']}")
        yield Example(
            str(ref["ref_id"]),
            root / "images" / "rrsisd" / "JPEGImages" / ref["file_name"],
            ref["sentences"][0]["raw"].strip(),
            ann["segmentation"],
        )


def _refsegrs(root, split):
    with (root / f"output_phrase_{split}.txt").open(encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                key, text = line.strip().split(maxsplit=1)
                yield Example(
                    key, root / "images" / f"{key}.tif", text, root / "masks" / f"{key}.tif"
                )


def _jsonl(path, *, custom):
    with path.open(encoding="utf-8-sig") as file:
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            # Official RISBench order defines expression IDs. Images can repeat.
            key = row.get("id", line_no) if custom else line_no
            yield Example(
                str(key),
                path.parent / row["image"],
                row["phrase"].strip(),
                path.parent / row["mask"],
            )


def examples(profile, root, split="test", *, manifest=None, limit=None):
    if manifest is not None:
        rows = list(_jsonl(manifest, custom=True))
    elif profile == "rrsisd":
        rows = list(_rrsisd(root, split))
    elif profile == "refsegrs":
        rows = list(_refsegrs(root, split))
    elif profile == "risbench":
        rows = list(_jsonl(root / f"phrases_{split}.jsonl", custom=False))
    else:
        raise ValueError(f"Unknown profile {profile!r}")
    if limit is not None:
        rows = rows[:limit]
    elif manifest is None and split == "test" and len(rows) != TEST_COUNTS[profile]:
        raise ValueError(
            f"Expected {TEST_COUNTS[profile]} {profile} test records, found {len(rows)}"
        )
    if not rows or any(not r.key or not r.expression for r in rows):
        raise ValueError("Expected at least one record and nonempty IDs and expressions")
    if len({r.key for r in rows}) != len(rows):
        raise ValueError("The split contains duplicate expression IDs")
    return rows


def binary_mask(source):
    """Map ground truth or a saved binary prediction to the common evaluation grid."""
    if isinstance(source, Path):
        with Image.open(source) as image:
            pixels = np.asarray(image)
        if pixels.ndim == 3:
            pixels = pixels[..., 0]
    else:
        from pycocotools import mask as coco

        # Each annotation stores one RLE or a list of component RLEs.
        pixels = coco.decode(source)
        if pixels.ndim == 3:
            pixels = pixels.sum(axis=2) == 1
    image = Image.fromarray((pixels > 0).astype(np.uint8))
    return np.asarray(image.resize(GRID, Image.Resampling.NEAREST)) > 0
