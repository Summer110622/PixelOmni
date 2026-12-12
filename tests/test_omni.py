"""Regression tests for the multimodal source, channel factorization and decoding."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

from pixel_omni import OmniPixelConfig, PixelConfig, PixelForCausalLM, PixelForOmni2Text, OmniProcessor
from pixel_omni.omni_data import EOS
from pixel_omni.omni import _utf8_transitions


@pytest.fixture
def pair():
    torch.manual_seed(7)
    cfg = OmniPixelConfig(hidden_size=32, num_attention_heads=4, intermediate_size=64,
                          num_hidden_layers=1, num_encoder_layers=1, image_size=16,
                          max_source_patches=32, max_position_embeddings=8, max_frames=2,
                          text_patch_pixels=1)
    return PixelForOmni2Text(cfg).eval(), OmniProcessor(cfg)


def mixed():
    img = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    return [{"text": "色?"}, {"image": img},
            {"audio": (np.arange(200, dtype=np.int16), 16000)}, {"video": [img, 255-img]}]


def test_shapes_byte_lengths_and_boundaries(pair):
    _, proc = pair
    batch = proc([mixed(), [{"text": "a\0"}, {"text": "b"}]], ["あ\0", ""])
    meta = batch["source_metadata"]
    assert meta.shape == (2, 17, 4)
    assert meta[0, :, 0].tolist() == [0]*2 + [1]*4 + [2]*3 + [3]*8
    assert meta[0, :, 1].tolist() == [3, 1] + [192]*6 + [16] + [192]*8
    assert meta[0, :, 2].nonzero().flatten().tolist() == [0, 2, 6, 9]
    assert meta[0, -8:, 3].tolist() == [1]*4 + [2]*4
    assert meta[1, :2, 1:3].tolist() == [[2, 1], [1, 1]]
    assert batch["labels"].flatten(1).tolist() == [list("あ".encode()) + [0, EOS, -100],
                                                  [EOS] + [-100]*5]
    assert batch["source_values"][0, 6, :6].tolist() == [0, 0, 1, 0, 2, 0]


def test_padding_cannot_influence_predictions(pair):
    model, proc = pair
    short = [{"text": "x"}]
    a = proc([short], ["日本語"])
    b = proc([short, mixed()], ["日本語", "longer sample"])
    b["source_values"][0, 0, 1:] = 252
    b["source_values"][0, 1:] = 222
    torch.testing.assert_close(model(**a).logits[0], model(**b).logits[0, :4],
                               atol=2e-6, rtol=1e-5)


def test_every_channel_is_causal_and_loss_is_aligned(pair):
    model, proc = pair
    batch = proc([mixed(), [{"text": "a"}]], ["abcdefgh", "ab"])
    out = model(**batch)
    assert out.logits.shape == (2, 3, 3, 257)
    indices = batch["labels"].flatten()
    valid = indices != -100
    logp = out.logits.reshape(-1, 257).double().log_softmax(-1)
    expected = -logp[valid].gather(1, indices[valid, None]).mean()
    torch.testing.assert_close(out.loss.double(), expected, atol=1e-6, rtol=1e-6)
    for i in range(8):
        changed = batch["labels"].clone()
        changed.view(2, -1)[0, i:8] = 111
        new = model(**{**batch, "labels": changed}).logits
        torch.testing.assert_close(out.logits.flatten(1, 2)[:, :i+1], new.flatten(1, 2)[:, :i+1])
        assert not torch.equal(out.logits[0].flatten(0, 1)[i+1], new[0].flatten(0, 1)[i+1])


def test_teacher_forcing_matches_one_triple_at_a_time(pair):
    model, proc = pair
    batch = proc([mixed()], ["文字とa"])
    labels = batch["labels"]
    truth = model(**batch).logits
    memory = model.encode(batch["source_values"], batch["source_metadata"])
    for t in range(labels.shape[1]):
        past = torch.cat((torch.zeros(1, 1, 3, dtype=torch.uint8), labels[:, :t].byte()), dim=1)
        h = model._decode(past, memory, last_only=True)[:, 0]
        for c, layer in enumerate((model.decoder.condition_r, model.decoder.condition_g, None)):
            torch.testing.assert_close(model._scores(h, c), truth[:, t, c])
            if layer is None or labels[0, t, c] == EOS:
                break
            h = h + layer(labels[:, t, c])


def test_backprop_checkpoint_and_reload(pair, tmp_path):
    model, proc = pair
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    batch = proc([mixed()], ["あい"])
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    model(**batch).loss.backward()
    for weight in [model.kind.weight, model.media.weight, model.decoder.input_projection.weight,
                   model.waveform.weight, model.text_channels.weight,
                   model.decoder.channel_heads[2].weight, model.context.kv.weight, model.context.encoder[0].qkv.weight]:
        assert weight.grad is not None and weight.grad.isfinite().all() and weight.grad.abs().sum() > 0
    opt.step()
    model.eval().save_pretrained(tmp_path)
    restored = PixelForOmni2Text.from_pretrained(tmp_path, local_files_only=True).eval()
    torch.testing.assert_close(model(**batch).logits, restored(**batch).logits)


def test_warm_start_copies_pixel_without_aliasing():
    base = PixelForCausalLM(PixelConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=1))
    model = PixelForOmni2Text.from_pixel(base, num_encoder_layers=1)
    for key, p in base.state_dict().items():
        torch.testing.assert_close(p, model.decoder.state_dict()[key])
        assert p.data_ptr() != model.decoder.state_dict()[key].data_ptr()


def test_generation_utf8_limit_independent_eos_and_modes(pair):
    model, proc = pair
    model.train()
    model.decoder.blocks[0].eval()
    src = proc([[{"text": "x"}], [{"text": "y"}]])
    a, b = [0, EOS], list("猫🐈".encode()) + [EOS]

    def force(budget):
        def scores(h, channel):
            n = mock.call_count - 1
            assert channel == n % 3
            logits = h.new_full((2, 257), -50.)
            logits[0, a[min(n, len(a)-1)]] = logits[1, b[n]] = 50.
            return logits
        with patch.object(model, "_scores", side_effect=scores) as mock:
            return model.generate_text(**src, max_new_bytes=budget)

    assert force(0) == ["", ""]
    assert force(6) == ["\0", "猫"]
    assert force(12) == ["\0", "猫🐈"]
    assert model.training and not model.decoder.blocks[0].training


def test_utf8_rejects_surrogates_overlong_and_out_of_range():
    table = _utf8_transitions()
    assert table[0, EOS] == 0 and (table[1:, EOS] < 0).all()
    for raw in (b"\x80", b"\xC0\x80", b"\xED\xA0", b"\xE0\x9F", b"\xF0\x8F", b"\xF4\x90", b"\xF5"):
        state = 0
        for x in raw:
            state = int(table[state, x])
            if state < 0:
                break
        assert state == -1


def test_file_processing(pair, tmp_path):
    from PIL import Image
    import soundfile as sf
    import cv2
    _, proc = pair
    image, audio, video = tmp_path/"test.png", tmp_path/"test.wav", tmp_path/"test.avi"
    frames = [np.full((32, 32, 3), c, np.uint8) for c in [(255, 0, 0), (0, 0, 255)]]
    Image.fromarray(frames[0]).save(image)
    sf.write(audio, np.zeros((48, 2), np.float32), 8000)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
    try:
        if not writer.isOpened():
            pytest.skip("MJPEG unavailable")
        for rgb in frames:
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    values = proc([[{"image": image}, {"audio": audio}, {"video": video}]])["source_values"][0]
    assert values.shape == (13, 192)
    assert values[0, :3].tolist() == [255, 0, 0] and not values[4].any()
    assert values[5, 0] > 240 and values[-1, 2] > 240


@pytest.mark.parametrize("parts", [[], [{"text": ""}], [{"image": np.ones((2, 2))}],
    [{"text": "x"*97}], [{"video": []}], [{"audio": ([np.nan], 8)}],
    [{"text": "a", "image": "b"}], [{"unknown": 5}]])
def test_invalid_parts(pair, parts):
    _, proc = pair
    with pytest.raises(ValueError):
        proc([parts])


def test_no_silent_truncation_or_malformed_labels(pair):
    model, proc = pair
    with pytest.raises(ValueError):
        proc([mixed()], ["あ"*8])
    batch = proc([mixed()], ["あ"])
    batch["labels"][0, 0, 1] = -100
    with pytest.raises(ValueError):
        model(**batch)
    with pytest.raises(ValueError):
        model.generate_text(**proc([mixed()]), max_new_bytes=25)


def test_train_from_local_jsonl_and_reload(pair, tmp_path):
    from examples.omni import fit, read_rows
    from PIL import Image
    import json

    model, _ = pair
    model.save_pretrained(tmp_path / "before")
    Image.fromarray(mixed()[1]["image"]).save(tmp_path / "rgb.png")
    row = {"inputs": [{"text": "色は？"}, {"image": "rgb.png"}], "target": "赤"}
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    data = read_rows(path)
    updated = fit(data, tmp_path / "after", model=tmp_path / "before", steps=1, batch_size=1)
    assert not torch.equal(model.context.out.weight, updated.context.out.weight)
    restored = PixelForOmni2Text.from_pretrained(tmp_path / "after", local_files_only=True)
    torch.testing.assert_close(restored.context.out.weight, updated.context.out.weight)


def test_cpu_autocast_and_sampled_text(pair):
    model, proc = pair
    batch = proc([mixed(), [{"text": "青"}]], ["橙", "🍊"])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.isfinite(model(**batch).loss)
    batch.pop("labels")
    answers = model.generate_text(**batch, do_sample=True, temperature=.9, top_k=5, max_new_bytes=10)
    assert len(answers) == 2
    assert all(len(x.encode("utf-8")) <= 10 for x in answers)
