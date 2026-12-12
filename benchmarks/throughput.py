"""Paired CPU throughput on identical UTF-8 source/target strings. No external downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import time

import torch
from torch import nn
from torch.nn import functional as F
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from pixel_omni import OmniProcessor, OmniPixelConfig, PixelForOmni2Text
from pixel_omni.modeling_pixel import PixelBlock
from pixel_omni.omni import SourceContext

ROOT = Path(__file__).resolve().parents[1]
BATCH, SOURCE_BYTES, TARGET_BYTES = 4, 1536, 96


def corpus_pairs(text):
    """Take consecutive, disjoint spans. Never cut a UTF-8 code point."""
    remaining = text.encode()
    def take(n):
        nonlocal remaining
        if len(remaining) < n:
            raise ValueError("Need at least 6528 UTF-8 bytes of corpus text")
        result = remaining[:n].decode("utf-8", errors="ignore")
        remaining = remaining[len(result.encode()):]
        return result
    rows = [(take(SOURCE_BYTES), take(TARGET_BYTES)) for _ in range(BATCH)]
    return tuple(map(list, zip(*rows)))


def bilingual():
    # Synthetic prose tests multibyte boundaries. Numbers, routes and times are fictional.
    return "".join(
        f"記録{i:03d}。駅の北口を出て{100+i*7}メートル歩くと、川沿いの遊歩道に着きます。"
        f"今日は午前{7+i%4}時に集合し、橋を渡って図書館まで歩きました。"
        f"雨が降り始めたので、{i%9+2}人が屋根のあるベンチで地図を確認しました。\n"
        f"Walk {i:03d}. The group left the station, followed the river and stopped at the library. "
        f"We counted {i%6+2} bicycles under the bridge. The last bus leaves at {16+i%5}:30.\n"
        for i in range(24)
    )


def fit_bpe(corpora):
    # Give BPE access to the timed inputs for in-domain merges. This is a speed test only.
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    files = sorted((ROOT / "pixel_omni").glob("*.py"))
    texts = [f.read_text(encoding="utf-8") for f in files] + list(corpora)
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=2048, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return tokenizer


class BPESeq2Seq(nn.Module):
    """Same SDPA blocks, widths, context fusion and depths. Input/output table is tied."""
    def __init__(self, config, vocab):
        super().__init__()
        h = config.hidden_size
        self.eos, self.bos, self.pad = vocab, vocab + 1, vocab + 2
        self.tokens = nn.Embedding(vocab + 3, h)
        self.context = SourceContext(config)
        self.position = nn.Embedding(config.max_position_embeddings, h)
        self.blocks = nn.ModuleList(PixelBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, std=config.initializer_range)
                if getattr(layer, "bias", None) is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, ids, targets):
        keys = ids.ne(self.pad)[:, None, None, :]
        memory = self.context.encode(self.tokens(ids), keys)
        prev = F.pad(targets[:, :-1], (1, 0), value=self.bos)
        x = self.tokens(prev) + self.position(torch.arange(prev.size(1), device=ids.device))
        for block in self.blocks:
            x = block(x)
        h = self.context.attend(self.norm(x), memory)
        logits = F.linear(h, self.tokens.weight)
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=self.pad)


def bpe_ids(tokenizer, texts, pad, eos=None):
    rows = [e.ids for e in tokenizer.encode_batch_fast(texts, add_special_tokens=False)]
    width = max(map(len, rows)) + int(eos is not None)
    for row in rows:
        if eos is not None:
            row.append(eos)
        row.extend([pad] * (width - len(row)))
    return torch.tensor(rows, dtype=torch.long)


def measure(functions, rounds, repeat, warmup):
    """Pair runs in alternating order. Each entry reports elapsed ms per batch."""
    timings = {name: [] for name in functions}
    for fn in functions.values():
        for _ in range(warmup):
            fn()
    for i in range(rounds):
        names = list(functions)
        if i % 2:
            names.reverse()
        for name in names:
            fn = functions[name]
            start = time.perf_counter_ns()
            for _ in range(repeat):
                fn()
            timings[name].append((time.perf_counter_ns() - start) / repeat / 1e6)
    return timings


def summary(functions, nbytes, rounds, repeat=1, warmup=3):
    samples = measure(functions, rounds, repeat, warmup)
    result = {}
    for method, times in samples.items():
        result[method] = dict(bytes_per_s=round(nbytes * 1000 / median(times)),
                              median_ms=round(median(times), 6),
                              samples_ms=[round(v, 6) for v in times])
    result["ratio"] = round(median(samples["bpe"]) / median(samples["pixel"]), 4)
    result["pixel_wins"] = sum(a < b for a, b in zip(samples["pixel"], samples["bpe"]))
    return result


def run_case(source, target, tokenizer, external, rounds):
    torch.manual_seed(42)
    cfg = OmniPixelConfig(hidden_size=128, num_attention_heads=4, intermediate_size=512,
                          num_encoder_layers=2, num_hidden_layers=2, max_source_patches=SOURCE_BYTES,
                          max_position_embeddings=TARGET_BYTES + 1, text_patch_pixels=8)
    pixel = PixelForOmni2Text(cfg)
    proc = OmniProcessor(cfg)
    bpe = BPESeq2Seq(cfg, tokenizer.get_vocab_size())
    rows = [[{"text": s}] for s in source]
    pack_x = lambda: proc.pack_text(source)
    pack_b = lambda: bpe_ids(tokenizer, source, bpe.pad)
    pack_y = lambda: bpe_ids(tokenizer, target, bpe.pad, bpe.eos)
    batch = proc(rows, target)
    x, y = pack_b(), pack_y()
    for i, (s, t) in enumerate(zip(source, target)):
        flat = batch["source_values"][i].flatten()
        n = batch["source_metadata"][i, :, 1].sum().item()
        assert bytes(flat[:n].tolist()) == s.encode()
        answer = batch["labels"][i].flatten().tolist()
        assert bytes(answer[:answer.index(256)]) == t.encode()
        assert tokenizer.decode(x[i][x[i] != bpe.pad].tolist()) == s
        assert tokenizer.decode(y[i][y[i] < bpe.eos].tolist()) == t
    source_size = sum(len(s.encode()) for s in source)
    target_size = sum(len(t.encode()) for t in target)
    size = source_size + target_size
    info = dict(source_bytes=source_size, target_bytes=target_size,
                data_sha256=hashlib.sha256(json.dumps([source, target]).encode()).hexdigest(),
                source_steps=[batch["source_values"].size(1), x.size(1)],
                target_steps=[batch["labels"].size(1), y.size(1)],
                parameters={k: sum(p.numel() for p in model.parameters())
                            for k, model in [("pixel", pixel), ("bpe", bpe)]})
    pixel.eval()
    bpe.eval()
    with torch.inference_mode():
        info["pack"] = summary(dict(pixel=pack_x, bpe=pack_b), source_size, rounds, repeat=50)
        if external is not None:
            def external_ids():
                return bpe_ids(external, source, -1)
            for s, row in zip(source, external_ids()):
                assert external.decode(row[row != -1].tolist(), skip_special_tokens=False) == s
            info["external_pack"] = summary(dict(pixel=pack_x, bpe=external_ids),
                                             source_size, rounds, repeat=50)
        score = dict(pixel=lambda: pixel(**batch).loss, bpe=lambda: bpe(x, y))
        for fn in score.values():
            assert torch.isfinite(fn())
        info["cached_score"] = summary(score, size, rounds, repeat=2)
        info["score"] = summary(dict(pixel=lambda: pixel(**proc(rows, target)).loss,
                                     bpe=lambda: bpe(pack_b(), pack_y())), size, rounds, repeat=2)

    def make_update(model, loss_fn):
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        def update():
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn()
            loss.backward()
            optimizer.step()
            return loss.detach()
        return update

    update = dict(pixel=make_update(pixel, lambda: pixel(**proc(rows, target)).loss),
                  bpe=make_update(bpe, lambda: bpe(pack_b(), pack_y())))
    info["train"] = summary(update, size, rounds)
    for fn in update.values():
        assert torch.isfinite(fn())
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("throughput.json"))
    p.add_argument("--corpus", type=Path, help="Use a single local UTF-8 file instead of the built-in fixtures")
    p.add_argument("--tokenizer", type=Path, help="Additional local BPE tokenizer.json for input timing only")
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if min(args.rounds, args.threads) < 1:
        p.error("rounds and threads must be positive")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    corpora = ({"custom": args.corpus.read_text(encoding="utf8")} if args.corpus else
               {"python": (ROOT / "tests/test_omni.py").read_text(encoding="utf8"),
                "ja_en": bilingual()})
    compact = fit_bpe(corpora.values())
    report = dict(torch=str(torch.__version__), tokenizers=tokenizers.__version__,
                  python=platform.python_version(), processor=platform.processor(),
                  os=platform.system(), dtype="float32", threads=args.threads, rounds=args.rounds,
                  bpe_vocab=compact.get_vocab_size(), batch=BATCH, cases={})
    external = None
    if args.tokenizer:
        external = Tokenizer.from_file(str(args.tokenizer))
        if not isinstance(external.model, models.BPE):
            p.error("Expected a Byte Pair Encoding tokenizer")
        external.no_padding()
        external.no_truncation()
        report.update(external_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                      external_vocab=external.get_vocab_size())
    for name, text in corpora.items():
        result = run_case(*corpus_pairs(text), compact, external, args.rounds)
        report["cases"][name] = result
        print(name, result["parameters"], result["source_steps"], result["target_steps"])
        for key, metrics in result.items():
            if isinstance(metrics, dict) and "ratio" in metrics:
                print(f"{key:15} Pixel {metrics['pixel']['bytes_per_s']:,} B/s   "
                      f"BPE {metrics['bpe']['bytes_per_s']:,} B/s  {metrics['ratio']:.2f}x", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
