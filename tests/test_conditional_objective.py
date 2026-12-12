import copy

import pytest
import torch
import torch.nn.functional as F

from pixel_omni import PixelConfig, PixelForCausalLM


@pytest.fixture
def model():
    torch.manual_seed(918)
    m = PixelForCausalLM(PixelConfig(hidden_size=16, intermediate_size=24,
                                     num_hidden_layers=1, num_attention_heads=2,
                                     max_position_embeddings=8))
    # Make choosing a wrong position/channel decisively change log probabilities.
    with torch.no_grad():
        m.condition_r.weight.normal_()
        m.condition_g.weight.normal_()
    return m.eval()


def manual_logits(model, prefix, r, g):
    h = model._hidden(prefix)[:, -1]
    rg = h + model.condition_r(r)
    return torch.stack((model.channel_heads[0](h), model.channel_heads[1](rg),
                        model.channel_heads[2](rg + model.condition_g(g))), dim=1)


def test_arbitrary_observed_labels_match_sequential_conditionals(model):
    x = torch.randint(0, 256, (2, 4, 3), dtype=torch.uint8)
    y = torch.randint(0, 256, (2, 4, 3), dtype=torch.long)
    y[:, 0] = -100
    got = model(pixel_values=x, labels=y)
    expected = torch.stack([manual_logits(model, x[:, :t], y[:, t, 0], y[:, t, 1])
                            for t in range(1, x.size(1))], dim=1)
    torch.testing.assert_close(got.logits[:, :-1], expected)
    independent_nll = -expected.log_softmax(-1).gather(-1, y[:, 1:, :, None]).mean()
    torch.testing.assert_close(got.loss, independent_nll)


def test_partial_masks_use_observed_input_for_conditioning_and_exclude_loss(model):
    x = torch.randint(0, 256, (2, 3, 3))
    y = torch.randint(0, 256, x.shape)
    y[0, 1, 0] = -100
    y[0, 2, 1] = -100
    y[1, 1] = -100
    y[1, 2, 2] = -100
    out = model(pixel_values=x, labels=y)
    all_logits = []
    for t in range(1, 3):
        r = torch.where(y[:, t, 0] < 0, x[:, t, 0], y[:, t, 0])
        g = torch.where(y[:, t, 1] < 0, x[:, t, 1], y[:, t, 1])
        all_logits.append(manual_logits(model, x[:, :t], r, g))
    expected = torch.stack(all_logits, dim=1)
    mask = y[:, 1:] != -100
    ref = F.cross_entropy(expected[mask], y[:, 1:][mask])
    torch.testing.assert_close(out.loss, ref)
    p = list(model.parameters())
    gradients = torch.autograd.grad(out.loss, p)
    manual_gradients = torch.autograd.grad(ref, p)
    for a, b in zip(gradients, manual_gradients):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("length", [1, 3])
def test_all_ignored_yields_finite_differentiable_zero(model, length):
    x = torch.randint(0, 256, (2, length, 3))
    loss = model(pixel_values=x, labels=torch.full_like(x, -100)).loss
    assert loss.requires_grad and loss.item() == 0
    loss.backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in model.parameters())


def test_greedy_logits_match_generator_and_preserve_dtype(model):
    x = torch.randint(0, 256, (2, 3, 3), dtype=torch.uint8)
    model.train()
    model.blocks[0].eval()  # Individually frozen eval mode must also survive.
    y = model.generate_pixels(x, max_new_pixels=2, do_sample=False)
    assert model.training and not model.blocks[0].training
    model.eval()
    for t in (3, 4):
        logits = model(pixel_values=y[:, :t]).logits[:, -1]
        assert torch.equal(y[:, t], logits.argmax(-1).to(x.dtype))
    assert torch.equal(y[:, :3], x) and y.dtype == x.dtype


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 10.5, -1.0, 256.0])
def test_invalid_values_caught_even_for_zero_step_generation(model, bad):
    invalid = torch.zeros((1, 4, 3))
    invalid[0, 0, 0] = bad
    with pytest.raises(ValueError):
        model.generate_pixels(invalid, max_new_pixels=0)
    with pytest.raises(ValueError):
        model(pixel_values=torch.zeros_like(invalid), labels=invalid)


def test_empty_generation_rejected_and_narrow_dtype_cannot_overflow(model):
    with pytest.raises(ValueError, match="nonempty"):
        model.generate_pixels(torch.empty((1, 0, 3)))
    with pytest.raises(TypeError, match="dtype"):
        model.generate_pixels(torch.zeros((1, 1, 3), dtype=torch.int8))


def test_generation_completes_partial_triplet_and_preserves_prompt_bytes(model):
    with torch.no_grad():
        for head, char in zip(model.channel_heads, b"ABC"):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[char] = 100
    for prompt, expected in [("abc", "ABC"), ("abcx", "BCA"), ("abcxy", "CAB"),
                             ("x", "BCA"), ("xy", "CAB"), ("a\0", "CAB"), ("é", "CAB")]:
        assert model.generate_text(prompt, max_new_pixels=1, do_sample=False) == prompt + expected
    for prompt in ("", "a\0", "a\0\0"):
        assert model.generate_text(prompt, max_new_pixels=0, trim_padding=True) == prompt
    with torch.no_grad():
        for head in model.channel_heads:
            head.bias.zero_()
            head.bias[0] = 100
    assert model.generate_text("a\0", max_new_pixels=1, do_sample=False, trim_padding=True) == "a\0"
    with pytest.raises(ValueError, match="nonempty"):
        model.generate_text("", max_new_pixels=1)


def test_gradient_checkpointing_preserves_loss_and_gradients(model):
    a = model.train()
    b = copy.deepcopy(a)
    b.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert b.is_gradient_checkpointing
    x = torch.randint(0, 256, (2, 4, 3))
    losses = [m(pixel_values=x, labels=x).loss for m in (a, b)]
    torch.testing.assert_close(*losses)
    for loss in losses:
        loss.backward()
    for p1, p2 in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p1.grad, p2.grad)
    b.gradient_checkpointing_disable()
    assert not b.is_gradient_checkpointing
