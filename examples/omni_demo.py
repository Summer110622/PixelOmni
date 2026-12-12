"""Reproducible, small CPU test of modality conditioning. No downloads or external data."""
import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

from pixel_omni import OmniPixelConfig, OmniProcessor, PixelForOmni2Text


def cases(seed, test=False):
    """16 balanced conditions per group. Within a group only one cue changes per bit."""
    rng = np.random.default_rng(seed)
    number = rng.integers(50) + (50 if test else 0)
    for letter in "AZ":
        yield "text", [{"text": f"{letter}{number:02}"}], letter
    colors = []
    for c in (0, 2):
        rgb = rng.integers(0, 45, size=(16, 16, 3), dtype=np.uint8)
        rgb[:, :, c] = rng.integers(164, 256, size=(16, 16), dtype=np.uint8)
        colors.append({"image": rgb})
    phase, amplitude = rng.uniform(0, 2*np.pi), rng.uniform(.4, .95)
    signals = []
    t = np.arange(384) / 16000
    for frequency in (500, 2000):
        wave = amplitude * np.sin(2 * np.pi * frequency * t + phase)
        signals.append({"audio": (wave, 16000)})
    # The frames have identical content across the two labels. Order carries the answer.
    dark, light = (rng.integers(lo, hi, size=(16, 16, 3), dtype=np.uint8)
                   for lo, hi in ((0, 70), (185, 256)))
    clips = [{"video": [light, dark]}, {"video": [dark, light]}]
    for name, parts, labels in (("image", colors, "赤青"), ("audio", signals, "低高"),
                                ("video", clips, "暗明")):
        for part, answer in zip(parts, labels):
            yield name, [part], answer
    for i, j, k in product(range(2), repeat=3):
        parts = [{"text": "全部"}, colors[i], signals[j], clips[k]]
        yield "mixed", parts, "赤青"[i] + "低高"[j] + "暗明"[k]


def make_batch(process, rows):
    return process([r[1] for r in rows], [r[2] for r in rows])


@torch.no_grad()
def evaluate(model, process, seed, groups=16):
    model.eval()
    device = next(model.parameters()).device
    counts = {}
    examples = []
    loss_sum = size = 0
    for i in range(groups):
        rows = list(cases(seed + 10000 + i, test=True))
        batch = {k: v.to(device) for k, v in make_batch(process, rows).items()}
        out = model(**batch)
        n = (batch.pop("labels") != -100).sum().item()
        loss_sum += n * out.loss.item()
        size += n
        predictions = model.generate_text(**batch, max_new_bytes=13)
        for (kind, _, target), answer in zip(rows, predictions):
            count = counts.setdefault(kind, [0, 0])
            count[0] += int(answer == target)
            count[1] += 1
            if i == 0:
                examples.append(dict(kind=kind, target=target, generated=answer))
    return {"mean_nll_including_eos": loss_sum / size, "correct_total": counts, "examples": examples}


def run(output, steps=400, seed=42, device="cpu"):
    if not 0 < steps <= 10000:
        raise ValueError("Use 1..10000 steps to keep the validation seeds separate")
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = torch.device(device)
    cfg = OmniPixelConfig(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                          num_hidden_layers=1, num_encoder_layers=2, max_source_patches=128,
                          max_position_embeddings=32, image_size=16, patch_size=8, max_frames=2)
    model = PixelForOmni2Text(cfg).to(device)
    process = OmniProcessor(cfg)
    report = dict(seed=seed, steps=steps, device=str(device), torch=str(torch.__version__),
                  parameters=sum(p.numel() for p in model.parameters()),
                  before=evaluate(model, process, seed))
    print(f"{report['parameters']:,} parameters | {device}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0001)
    # Balance all eight combinations. The test seeds are never used for updates.
    model.train()
    start = time.perf_counter()
    for step in range(steps):
        rows = list(cases(seed + step))
        batch = {k: v.to(device) for k, v in make_batch(process, rows).items()}
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == steps:
            print(f"step {step+1:4d} | loss {loss.item():.5f}", flush=True)
    report["training_seconds"] = round(time.perf_counter() - start, 3)
    report["after"] = evaluate(model, process, seed)
    report["held_out"] = evaluate(model, process, seed + 30000, groups=32)
    model.save_pretrained(output, safe_serialization=True)
    (Path(output) / "demo.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("held out", report["held_out"]["correct_total"], flush=True)
    return model, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="omni-demo")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    run(**vars(parser.parse_args()))
