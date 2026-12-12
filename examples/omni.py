"""Train on local input/answer pairs, warm-start Pixel, or generate UTF-8 answers."""
import argparse
import json
from pathlib import Path
import random

import torch

from pixel_omni import OmniPixelConfig, OmniProcessor, PixelForCausalLM, PixelForOmni2Text


def read_rows(path):
    """Resolve media paths relative to the JSONL. Keep media out of memory until batching."""
    rows = []
    path = Path(path)
    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                parts = row["inputs"]
                if not isinstance(parts, list) or not parts or not isinstance(row["target"], str):
                    raise ValueError("Expected nonempty inputs and a string target")
                for part in parts:
                    if not isinstance(part, dict) or len(part) != 1:
                        raise ValueError("Expected one key per input part")
                    key, value = next(iter(part.items()))
                    if key not in {"text", "image", "audio", "video"} or not isinstance(value, str):
                        raise ValueError("Expected text or a local media filename")
                    if key != "text":
                        part[key] = path.parent / value
                        if not part[key].is_file():
                            raise ValueError(f"File does not exist: {part[key]}")
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path} line {line_no}: {exc}") from exc
            rows.append((parts, row["target"]))
    if not rows:
        raise ValueError(f"{path} contains no samples")
    return rows


def fit(rows, output, *, pixel=None, model=None, steps=1000, batch_size=4, lr=3e-4,
        seed=42, device="cpu", gradient_checkpointing=False):
    if min(steps, batch_size, lr) <= 0 or (model and pixel):
        raise ValueError("Use positive steps, batch size, LR and at most one checkpoint")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = torch.device(device)
    if model:
        net = PixelForOmni2Text.from_pretrained(model, local_files_only=True)
    elif pixel:
        base = PixelForCausalLM.from_pretrained(pixel, local_files_only=True)
        net = PixelForOmni2Text.from_pixel(base)
        del base
    else:
        cfg = OmniPixelConfig(hidden_size=256, num_hidden_layers=4, num_attention_heads=8,
                              intermediate_size=1024, num_encoder_layers=3,
                              max_position_embeddings=128, max_source_patches=1024)
        net = PixelForOmni2Text(cfg)
    net.to(device).train()
    if gradient_checkpointing:
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    process = OmniProcessor(net.config)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scale = cuda and dtype == torch.float16
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scale)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scale)
    for step in range(1, steps + 1):
        parts, answers = zip(*rng.choices(rows, k=batch_size))
        batch = {key: val.to(device) for key, val in process(parts, answers).items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=cuda):
            loss = net(**batch).loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=not scale)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 25 == 0 or step == steps:
            print(f"{step}/{steps}  loss {loss.item():.5f}", flush=True)
    net.save_pretrained(output, safe_serialization=True)
    return net.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("--data", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    source = train.add_mutually_exclusive_group()
    source.add_argument("--pixel", type=Path, help="Initialize the decoder from a local Pixel checkpoint")
    source.add_argument("--model", type=Path, help="Fine-tune a local Omni Pixel checkpoint")
    train.add_argument("--steps", type=int, default=1000)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--gradient-checkpointing", action="store_true")
    ask = modes.add_parser("ask")
    ask.add_argument("--model", required=True, type=Path)
    ask.add_argument("--max-new-bytes", type=int)
    ask.add_argument("--inputs", help='Ordered JSON parts, e.g. [{"text":"色は？"},{"image":"test.png"}]')
    for name in ("text", "image", "audio", "video"):
        ask.add_argument("--" + name)
    for sub in (train, ask):
        sub.add_argument("--device", choices=["cpu", "cuda"],
                         default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.mode == "train":
        options = vars(args).copy()
        options.pop("mode")
        rows = read_rows(options.pop("data"))
        fit(rows, **options)
        return
    parts = [{k: getattr(args, k)} for k in ("text", "image", "audio", "video") if getattr(args, k)]
    if args.inputs:
        if parts:
            parser.error("Choose --inputs or individual media options")
        parts = json.loads(args.inputs)
    if not parts:
        parser.error("At least one input is required")
    net = PixelForOmni2Text.from_pretrained(args.model, local_files_only=True).to(args.device)
    batch = {k: v.to(args.device) for k, v in OmniProcessor(net.config)([parts]).items()}
    print(net.generate_text(**batch, max_new_bytes=args.max_new_bytes)[0])


if __name__ == "__main__":
    main()
