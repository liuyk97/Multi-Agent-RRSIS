"""Calibrated border checks with cyclic permutations of the answer order."""

import numpy as np
import torch


def frame_choice(model, info):
    tok = model.t
    letters = "ABC"
    ids = [tok.encode(x, add_special_tokens=False) for x in letters]
    assert all(len(x) == 1 for x in ids)
    idx = [x[0] for x in ids]
    slot = info["slots"]["frame"]
    assert list(slot["choices"]) == ["cut", "band", "off"]
    questions = []

    def prompts(t, cat, slot):
        choices = list(slot["choices"].values())
        for off in range(3):
            q = (
                f'Satellite image request: "{t}"\nTarget category: {cat}. Select only a check supported by the description. '
                + slot["q"]
                + "\n"
            )
            q += (
                "\n".join(letters[j] + ". " + choices[(j + off) % 3] for j in range(3))
                + "\nReply with just the letter."
            )
            q = tok.apply_chat_template(
                [dict(role="user", content=q)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
                date_string="15 Dec 2026",
            )
            questions.append(q)

    prompts(info["t"], info["target"], slot)
    prompts("[unspecified]", "[unspecified]", slot)
    head = model.m.get_output_embeddings()
    capture = []

    def grab(m, args):
        val = torch.nn.functional.linear(
            args[0][:, -1].float(),
            m.weight[idx].float(),
            None if m.bias is None else m.bias[idx].float(),
        )
        capture.append(val.cpu().numpy().astype(float))

    hook = head.register_forward_pre_hook(grab)
    try:
        inp = tok(questions, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        assert inp.attention_mask[:, -1].all()
        model.m(**inp, use_cache=False, logits_to_keep=1)
    finally:
        hook.remove()
    assert len(capture) == 1
    logits = capture.pop()
    a, b = [np.stack([np.roll(logits[k + off], off) for off in range(3)]) for k in (0, 3)]
    margin = (a - b).mean(0)
    return (
        ["cut", "band", "off"][margin.argmax()]
        if np.sort(margin)[-1] - np.sort(margin)[-2] >= 0.25
        else "off"
    )
