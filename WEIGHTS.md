# Model setup

The preparation commands download the model files for one branch. Inference reads local files. Obtain any required access on the provider's model page and run `hf auth login` in your environment before downloading gated files. Keep weights, tokens and third-party checkouts outside version control.

## Instance segmentation

Use this branch for RRSIS-D and RISBench. Execute from the repository root after [installing the dependencies](README.md#setup).

```bash
python -m rrsis.prepare instances
```

| Component | Source and revision | Local location |
| --- | --- | --- |
| Detector code | [ITC-OVAD](https://github.com/GT-Wei/ITC-OVAD/tree/a9cf52850fead3447c6a9c8ae1c00634a088e4cf), `a9cf52850fead3447c6a9c8ae1c00634a088e4cf` | `third_party/ITC-OVAD/` |
| LAE-1M checkpoint | [Guoting/ITC-OVAD](https://huggingface.co/Guoting/ITC-OVAD/tree/68c6c977ab01be6f8c8fcb478e5ca409263adc48), `68c6c977ab01be6f8c8fcb478e5ca409263adc48` | `weights/ITC-OVAD/itc_ovad_lae1m.pth` |
| Box-prompt segmentation | [SAM ViT-L](https://huggingface.co/facebook/sam-vit-large) | `weights/sam-vit-large/` |
| Visual grounding | [InternVL3.5-4B](https://huggingface.co/OpenGVLab/InternVL3_5-4B-HF/tree/6bd4487402110ef9889ba50eb7aefeb302526fed), `6bd4487402110ef9889ba50eb7aefeb302526fed` | `weights/InternVL3_5-4B-HF/` |

[Preparation](rrsis/prepare.py) creates a dedicated detector checkout. The complete LAE-1M checkpoint includes both CLIP towers. In the new checkout the preparation step skips their separate initialization, and the [model loader](rrsis/models.py) requires a strict state dictionary match. If a detector directory already exists, use a new `--itc-root` to prepare a fresh checkout. The `fixed` variant skips loading InternVL.

## Dense foreground segmentation

RefSegRS uses [SAM 3](https://huggingface.co/facebook/sam3). After obtaining access, download it to `weights/sam3/`.

```bash
python -m rrsis.prepare foreground
```

## Local paths and verification

Pass the same `--weights PATH` to preparation, prediction and evaluation when using a different model directory. For instance segmentation, also pass `--itc-root PATH` consistently if you change the detector location. Retain processors, tokenizer files, configurations and chat templates with their weights.

The preparation script pins the detector and InternVL revisions listed above. It downloads SAM ViT-L and SAM 3 from their default upstream revisions. The following SHA-256 digests identify the reference checkpoint files used in the experiments. Check the files required by your branch and record the upstream revisions if you use different snapshots.

```text
8f86c9f38bf9aa8b09d0cf87900194b02ba1e9f1854f471c433a7c374cb64c59  weights/ITC-OVAD/itc_ovad_lae1m.pth
a57e1b13cd1545938dfcbc9fb26df7f60de6650237a9383382a874a623564b81  weights/sam-vit-large/model.safetensors
6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a  weights/sam3/model.safetensors
```

For example, verify the instance checkpoints from the repository root with the following command.

```bash
sha256sum weights/ITC-OVAD/itc_ovad_lae1m.pth weights/sam-vit-large/model.safetensors
```
