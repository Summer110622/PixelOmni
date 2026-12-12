import pytest
import torch

from pixel_omni import PixelConfig, PixelForCausalLM


def tiny_model():
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=12,
    )
    return PixelForCausalLM(cfg)


def test_forward_loss_and_shape():
    model = tiny_model()
    x = torch.randint(0, 256, (2, 12, 3)).float()
    out = model(pixel_values=x, labels=x)
    assert out.logits.shape == (2, 12, 3, 256)
    assert out.loss.ndim == 0
    assert torch.isfinite(out.loss)


def test_causal_prefix_invariance():
    torch.manual_seed(1)
    model = tiny_model().eval()
    x = torch.randint(0, 256, (1, 8, 3)).float()
    changed = x.clone()
    changed[:, 5:] = torch.randint(0, 256, changed[:, 5:].shape).float()
    with torch.no_grad():
        a = model(pixel_values=x).logits
        b = model(pixel_values=changed).logits
    torch.testing.assert_close(a[:, :5], b[:, :5], atol=1e-5, rtol=1e-5)


def test_invalid_sequence_and_values():
    model = tiny_model()
    with pytest.raises(ValueError):
        model(pixel_values=torch.zeros(1, 13, 3))
    with pytest.raises(ValueError):
        model(pixel_values=torch.full((1, 4, 3), 300.0))


def test_generation_is_greedy_and_restores_training_mode():
    model = tiny_model().train()
    prompt = torch.randint(0, 256, (1, 3, 3)).float()
    generated = model.generate_pixels(prompt, max_new_pixels=2, do_sample=False)
    assert generated.shape == (1, 5, 3)
    assert model.training


def test_save_load_roundtrip(tmp_path):
    model = tiny_model()
    model.save_pretrained(tmp_path)
    restored = PixelForCausalLM.from_pretrained(tmp_path)
    x = torch.randint(0, 256, (1, 5, 3)).float()
    with torch.no_grad():
        torch.testing.assert_close(model(pixel_values=x).logits, restored(pixel_values=x).logits)
