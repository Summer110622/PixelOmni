"""The compact text path and the general multimodal path must agree."""
import pytest
import torch

from benchmarks.throughput import BPESeq2Seq, bpe_ids, corpus_pairs, bilingual, fit_bpe
from pixel_omni import OmniPixelConfig, OmniProcessor, PixelForOmni2Text


def config(pixels=8):
    return OmniPixelConfig(hidden_size=32, num_attention_heads=2, num_hidden_layers=1,
                           num_encoder_layers=1, intermediate_size=64, max_source_patches=64,
                           max_position_embeddings=16, text_patch_pixels=pixels)


@pytest.mark.parametrize("pixels", [1, 4, 8, 16, 64])
def test_fast_and_mixed_paths(pixels):
    cfg = config(pixels)
    model, processor = PixelForOmni2Text(cfg).eval(), OmniProcessor(cfg)
    texts = ["あ🍉", "a" * 22 + "日", "\0abc\0", "Z" * 103]
    parts = [[{"text": text}] for text in texts]
    compact = processor(parts)
    width = pixels * 3
    assert compact["source_values"].size(-1) == width
    for i, text in enumerate(texts):
        meta = compact["source_metadata"][i]
        n = meta[:, 1].sum().item()
        assert n == len(text.encode())
        assert bytes(compact["source_values"][i].flatten()[:n].tolist()) == text.encode()
    expected = model(**compact).logits
    padded = processor(parts + [[{"audio": ([.1, -.1], 16000)}]])
    actual = model(**padded).logits[:-1]
    torch.testing.assert_close(expected, actual, atol=2e-6, rtol=1e-5)


def test_last_patch_byte_is_visible_but_padding_is_not():
    proc = OmniProcessor(config())
    model = PixelForOmni2Text(proc.config).eval()
    batch = proc.pack_text(["a"*24, "a"*23 + "b", "a"*23, "a"*23])
    batch["source_values"][-1, 0, -1] = 255
    logits = model(**batch).logits
    assert not torch.equal(logits[0], logits[1])
    torch.testing.assert_close(logits[2], logits[3])


def test_no_text_overflow():
    proc = OmniProcessor(config())
    data = proc.pack_text(["z" * 1536])
    assert data["source_values"].shape == (1, 64, 24)
    with pytest.raises(ValueError):
        proc.pack_text(["z" * 1537])


def test_bpe_baseline_roundtrip_causality_and_update():
    src, tgt = corpus_pairs(bilingual())
    tok = fit_bpe(src)
    model = BPESeq2Seq(config(), tok.get_vocab_size())
    texts = [src[0][:29], src[1][:9]]
    answers = [tgt[0][:9], tgt[1][:5]]
    x = bpe_ids(tok, texts, model.pad)
    y = bpe_ids(tok, answers, model.pad, model.eos)
    assert (y == model.eos).sum().item() == 2
    for ids, text in zip(x, texts):
        assert tok.decode(ids[ids != model.pad].tolist()) == text
    states = []
    handle = model.norm.register_forward_hook(lambda m, args, out: states.append(out.detach()))
    loss = model(x, y)
    loss.backward()
    assert torch.isfinite(loss) and model.tokens.weight.grad.isfinite().all()
    changed = y.clone()
    changed[0, 1] = (changed[0, 1] + 1) % tok.get_vocab_size()
    model(x, changed)
    handle.remove()
    torch.testing.assert_close(states[0][:, :2], states[1][:, :2])
