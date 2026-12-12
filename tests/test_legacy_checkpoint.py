import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from pixel_omni import PixelForCausalLM


class OriginalBlock(nn.Module):
    """Original PR-base module names and old explicit attention mask."""
    def __init__(self, h, heads, width):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.attn = nn.MultiheadAttention(h, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(h, width), nn.GELU(), nn.Linear(width, h), nn.Dropout(0))

    def forward(self, x):
        normed = self.n1(x)
        mask = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool).triu(1)
        x = x + self.attn(normed, normed, normed, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class OriginalPixel(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(3, 12)
        self.position = nn.Embedding(16, 12)
        self.blocks = nn.ModuleList(OriginalBlock(12, 3, 24) for _ in range(2))
        self.norm = nn.LayerNorm(12)
        self.channel_heads = nn.ModuleList(nn.Linear(12, 256) for _ in range(3))

    def forward(self, x):
        h = self.input_projection(x.float() / 127.5 - 1) + self.position(torch.arange(x.shape[1]))
        for block in self.blocks:
            h = block(h)
        return torch.stack([head(self.norm(h)) for head in self.channel_heads], dim=2)


def write_old(directory, state, sharded=False):
    cfg = dict(model_type="pixel", architectures=["PixelForCausalLM"], hidden_size=12,
               num_attention_heads=3, num_hidden_layers=2, intermediate_size=24,
               max_position_embeddings=16, channels=3, layer_norm_eps=1e-5)
    (directory / "config.json").write_text(json.dumps(cfg))
    if not sharded:
        save_file(state, directory / "model.safetensors", metadata={"format": "pt"})
        return
    index = {}
    for idx in (0, 1):
        name = f"model-0000{idx + 1}-of-00002.safetensors"
        shard = {k: v for n, (k, v) in enumerate(state.items()) if n % 2 == idx}
        save_file(shard, directory / name, metadata={"format": "pt"})
        index.update(dict.fromkeys(shard, name))
    (directory / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in state.values())},
        "weight_map": index,
    }))


@pytest.mark.parametrize("sharded", [False, True])
def test_old_mha_weights_preserve_scores_loss_and_greedy_completion(tmp_path, sharded):
    torch.manual_seed(43)
    old = OriginalPixel().eval()
    with torch.no_grad():
        for b in old.blocks:
            b.attn.in_proj_bias.uniform_(-.5, .5)
            b.attn.out_proj.bias.uniform_(-.5, .5)
            for norm in (b.n1, b.n2):
                norm.weight.uniform_(.6, 1.4)
                norm.bias.uniform_(-.3, .3)
    write_old(tmp_path, old.state_dict(), sharded=sharded)
    model, info = PixelForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    assert model.config.attention_bias
    assert not info.get("missing_keys") and not info.get("unexpected_keys")
    assert model.condition_r.weight.requires_grad and model.condition_g.weight.requires_grad
    assert not model.condition_r.weight.count_nonzero() and not model.condition_g.weight.count_nonzero()
    torch.testing.assert_close(model.blocks[0].qkv.bias, old.blocks[0].attn.in_proj_bias)
    torch.testing.assert_close(model.blocks[1].out_proj.bias, old.blocks[1].attn.out_proj.bias)

    x = torch.randint(0, 256, (2, 6, 3))
    with torch.no_grad():
        logits = old(x)
        nll = F.cross_entropy(logits[:, :-1].reshape(-1, 256), x[:, 1:].reshape(-1))
        torch.testing.assert_close(model(x).logits, logits, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(model(x, labels=x).loss, nll, atol=2e-5, rtol=1e-5)
        out = x
        for _ in range(2):
            out = torch.cat([out, old(out)[:, -1].argmax(-1)[:, None]], dim=1)
        assert torch.equal(model.generate_pixels(x, max_new_pixels=2, do_sample=False), out)
        model.save_pretrained(tmp_path / "converted")
        restored = PixelForCausalLM.from_pretrained(tmp_path / "converted")
        assert restored.config.attention_bias
        torch.testing.assert_close(restored(x).logits, logits, atol=2e-5, rtol=1e-5)


def test_incomplete_legacy_file_refuses_partially_random_weights(tmp_path):
    state = OriginalPixel().state_dict()
    del state["blocks.0.attn.in_proj_weight"]
    del state["blocks.1.attn.in_proj_weight"]
    write_old(tmp_path, state)
    with pytest.raises(ValueError, match="Incomplete or mixed Pixel checkpoint"):
        PixelForCausalLM.from_pretrained(tmp_path)


def test_incomplete_current_file_requires_conditional_weights(tmp_path):
    from pixel_omni import PixelConfig
    config = PixelConfig(hidden_size=12, num_attention_heads=3, num_hidden_layers=2,
                         intermediate_size=24, max_position_embeddings=16)
    model = PixelForCausalLM(config)
    config.save_pretrained(tmp_path)
    state = model.state_dict()
    del state["condition_g.weight"]
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="missing attention or channel weights"):
        PixelForCausalLM.from_pretrained(tmp_path)
