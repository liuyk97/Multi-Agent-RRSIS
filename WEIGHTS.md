# Model setup

Inference reads local files. Obtain the checkpoints under their respective terms and keep them outside Git. The commands below use the Hugging Face CLI from the inference environment. Run them from the project root. If a model is gated, request access on its model page and authenticate using `hf auth login` before downloading it.

| Inference path | Shared language agents | Additional retrieval models | Visual models |
| --- | --- | --- | --- |
| RefSegRS | Qwen3.5, Llama 3.2, Gemma 3 | None | SAM 3 |
| RRSIS-D and RISBench | Qwen3.5, Llama 3.2, Gemma 3 | Qwen2.5 and SmolLM2 | ITC-OVAD and SAM ViT-L |

The instance path reuses Gemma for retrieval. The three agents score text only. Keep the tokenizer, chat template, processor and configuration files with their corresponding weights.

## Shared agents

Use [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B), [Llama 3.2](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) and [Gemma 3](https://huggingface.co/google/gemma-3-1b-it) for either path.

```bash
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 \
    --local-dir weights/Qwen3.5-0.8B
hf download meta-llama/Llama-3.2-1B-Instruct --revision 9213176726f574b556790deb65791e0c5aa438b6 \
    --local-dir weights/Llama-3.2-1B-Instruct --exclude 'original/*'
hf download google/gemma-3-1b-it --local-dir weights/gemma-3-1b-it \
    --include '*.json' --include '*.safetensors' --include '*.txt' --include '*.model' --include '*.jinja' --include 'LICENSE*'
```

## RefSegRS

Add [SAM 3](https://huggingface.co/facebook/sam3). For RefSegRS alone, model setup ends here.

```bash
hf download facebook/sam3 --local-dir weights/sam3 \
    --include '*.json' --include '*.safetensors' --include '*.txt' --include '*.model' --include 'LICENSE*'
```

## RRSIS-D and RISBench

Add [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct), [SAM ViT-L](https://huggingface.co/facebook/sam-vit-large) and the [ITC-OVAD LAE-1M checkpoint](https://huggingface.co/Guoting/ITC-OVAD/tree/68c6c977ab01be6f8c8fcb478e5ca409263adc48). The final command gives the detector its expected local filename.

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir weights/Qwen2.5-0.5B-Instruct
hf download HuggingFaceTB/SmolLM2-360M-Instruct --local-dir weights/SmolLM2-360M-Instruct \
    --include '*.json' --include '*.safetensors' --include '*.txt' --include '*.model' --include '*.jinja' --include 'LICENSE*'
hf download facebook/sam-vit-large --local-dir weights/sam-vit-large \
    --include '*.json' --include '*.safetensors' --include 'LICENSE*'
hf download Guoting/ITC-OVAD itc_ovad_lae1m.pth \
    --revision 68c6c977ab01be6f8c8fcb478e5ca409263adc48 --local-dir weights/ITC-OVAD
ln -s itc_ovad_lae1m.pth weights/ITC-OVAD/itc.pth
```

### Detector code

Use a dedicated checkout of [ITC-OVAD](https://github.com/GT-Wei/ITC-OVAD) at the tested revision. The released checkpoint contains both CLIP towers. The following one-time edit skips their separate initialization, which would otherwise request additional pretrained weights. The adapter requires a strict match between the full checkpoint and all model parameters. Only the two files in the new detector checkout are changed.

```bash
git clone https://github.com/GT-Wei/ITC-OVAD.git third_party/ITC-OVAD
git -C third_party/ITC-OVAD checkout --detach a9cf52850fead3447c6a9c8ae1c00634a088e4cf
python - <<'PY'
from pathlib import Path
import re

root = Path("third_party/ITC-OVAD/src/nn/backbone/CLIP_encoder")
for tower in ("Image", "Text"):
    path = root / f"Clip{tower}Backbone.py"
    source = path.read_text().replace("import clip\n", "")
    source, n = re.subn(r"(?m)^([ \t]*)self\.init_parameters\(\)$",
                        r"\1pass # loaded from full checkpoint", source)
    if n != 1:
        raise RuntimeError(f"Check the revision or an earlier edit in {path}")
    path.write_text(source)
PY
```

## Reference checksums

These SHA-256 values identify the weight files used in the experiments. Some upstream repositories can change over time. Compare only the files needed for the chosen path. From the `weights` directory, run `sha256sum` on a file and compare its first field with the entry below.

```text
04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696  Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors
1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f  Llama-3.2-1B-Instruct/model.safetensors
3d4ef8d71c14db7e448a09ebe891cfb6bf32c57a9b44499ae0d1c098e48516b6  gemma-3-1b-it/model.safetensors
6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a  sam3/model.safetensors
fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  Qwen2.5-0.5B-Instruct/model.safetensors
e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e  SmolLM2-360M-Instruct/model.safetensors
a57e1b13cd1545938dfcbc9fb26df7f60de6650237a9383382a874a623564b81  sam-vit-large/model.safetensors
8f86c9f38bf9aa8b09d0cf87900194b02ba1e9f1854f471c433a7c374cb64c59  ITC-OVAD/itc.pth
```
