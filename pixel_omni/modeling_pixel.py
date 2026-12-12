import math
import operator
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_pixel import PixelConfig


class PixelPreTrainedModel(PreTrainedModel):
    config_class = PixelConfig
    base_model_prefix = "pixel"
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True
    # Trainer's token-count heuristic assumes a 2-D token-label tensor.
    accepts_loss_kwargs = False

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


class PixelBlock(nn.Module):
    """Pre-norm SDPA block. Only the Omni source encoder opts out of causality."""

    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = h // self.num_heads
        self.norm1 = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.qkv = nn.Linear(h, 3 * h, bias=config.attention_bias)
        self.out_proj = nn.Linear(h, h, bias=config.attention_bias)
        self.attn_dropout = config.attention_dropout
        self.resid_dropout = nn.Dropout(config.hidden_dropout)
        self.norm2 = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(h, config.intermediate_size),
            nn.GELU(),
            nn.Linear(config.intermediate_size, h),
            nn.Dropout(config.hidden_dropout),
        )

    def forward(self, hidden_states, *, is_causal=True, attention_mask=None):
        batch, length, width = hidden_states.shape
        qkv = self.qkv(self.norm1(hidden_states))
        q, k, v = qkv.chunk(3, dim=-1)
        shape = (batch, length, self.num_heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        hidden_states = hidden_states + self.resid_dropout(self.out_proj(attended))
        return hidden_states + self.mlp(self.norm2(hidden_states))


class PixelForCausalLM(PixelPreTrainedModel):
    """Autoregressive RGB-byte LM with a chain-rule conditional channel head.

    p(R,G,B|context) = p(R|context) p(G|context,R) p(B|context,R,G).
    """

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        self.input_projection = nn.Linear(3, h)
        self.position = nn.Embedding(config.max_position_embeddings, h)
        self.blocks = nn.ModuleList(PixelBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.channel_heads = nn.ModuleList(nn.Linear(h, 256) for _ in range(3))
        self.gradient_checkpointing = False
        self.condition_r = nn.Embedding(256, h)
        self.condition_g = nn.Embedding(256, h)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        from .legacy import load_pixel_checkpoint
        return load_pixel_checkpoint(super().from_pretrained, *args, **kwargs)

    @staticmethod
    def _validate_bytes(values, name, allow_ignore=False):
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if values.is_complex() or values.dtype == torch.bool:
            raise TypeError(f"{name} must contain real integer byte values")
        if values.dtype == torch.uint8:
            return
        if values.is_floating_point():
            valid = (values == values.trunc())
        else:
            # Widen unsigned and narrow integer dtypes before comparisons.
            values = values.long()
            valid = None
        in_range = (values >= 0) & (values <= 255)
        if allow_ignore:
            in_range |= values == -100
        if valid is not None:
            in_range &= valid
        if not torch.all(in_range):
            suffix = " or -100" if allow_ignore else ""
            raise ValueError(f"{name} must contain whole bytes in [0, 255]{suffix}")

    def _hidden(self, pixel_values):
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim != 3 or pixel_values.shape[-1] != 3:
            raise ValueError("pixel_values must have shape [batch, sequence, 3]")
        _, length, _ = pixel_values.shape
        if length == 0:
            raise ValueError("pixel_values sequence must not be empty")
        if length > self.config.max_position_embeddings:
            raise ValueError(f"Sequence length {length} exceeds max_position_embeddings={self.config.max_position_embeddings}")
        self._validate_bytes(pixel_values, "pixel_values")
        return self._encode(pixel_values)

    def _encode(self, pixel_values):
        """Encode an already-validated, nonempty window."""
        positions = torch.arange(pixel_values.shape[1], device=pixel_values.device)
        x = self.input_projection(pixel_values.to(self.input_projection.weight.dtype) / 127.5 - 1.0)
        x = x + self.position(positions).unsqueeze(0)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = self._gradient_checkpointing_func(block.__call__, x)
            else:
                x = block(x)
        return self.norm(x)

    def _channel_logits(self, hidden, rgb_targets=None, greedy_last=False):
        """Return conditionals under the supplied channels or the greedy R,G choices."""
        def channel_choice(scores, channel):
            if rgb_targets is None:
                return scores.argmax(-1)
            observed = rgb_targets[..., channel].long()
            if greedy_last:
                return torch.cat((observed, scores[:, -1:].argmax(-1)), dim=1)
            return observed

        red = self.channel_heads[0](hidden)
        r = channel_choice(red, 0)
        green_hidden = hidden + self.condition_r(r)
        green = self.channel_heads[1](green_hidden)
        g = channel_choice(green, 1)
        blue = self.channel_heads[2](green_hidden + self.condition_g(g))
        return torch.stack((red, green, blue), dim=-2)

    def forward(self, pixel_values=None, labels=None, **kwargs):
        """Logits at position t predict pixel t+1.

        For labeled positions, G/B condition on the observed next R/G. An ignored
        target (-100) is never scored, but its input byte remains available as
        conditioning for other observed channels. With no label (including the
        last position), G/B condition on greedy preceding channels. Those logits
        describe conditionals along one decoding path, not marginal probabilities.
        Loss is the mean negative log probability over scored bytes in this batch.
        """
        hidden = self._hidden(pixel_values)
        if labels is None:
            return CausalLMOutput(logits=self._channel_logits(hidden))
        if not isinstance(labels, torch.Tensor) or labels.shape != pixel_values.shape:
            raise ValueError("labels must have the same [batch, sequence, 3] shape as pixel_values")
        self._validate_bytes(labels, "labels", allow_ignore=True)
        targets = labels[:, 1:].long()
        observed = targets != -100
        conditioning = torch.where(observed, targets, pixel_values[:, 1:].long())
        logits = self._channel_logits(hidden, conditioning, greedy_last=True)
        # Pad the small targets so flattening never copies the full logits tensor.
        shifted = F.pad(targets, (0, 0, 0, 1), value=-100)
        nll = F.cross_entropy(logits.reshape(-1, 256).float(), shifted.reshape(-1),
                              ignore_index=-100, reduction="sum")
        loss = nll / observed.sum().clamp_min(1)
        return CausalLMOutput(loss=loss, logits=logits)

    @staticmethod
    def _generation_options(max_new_pixels, temperature, top_k):
        max_new_pixels, top_k = operator.index(max_new_pixels), operator.index(top_k)
        if max_new_pixels < 0 or top_k < 0:
            raise ValueError("max_new_pixels and top_k must be >= 0")
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        return max_new_pixels, temperature, min(top_k, 256)

    @staticmethod
    def _sample(logits, temperature, top_k, do_sample):
        if not do_sample:
            return logits.argmax(dim=-1)
        scores = logits.float()
        scores = (scores - scores.max(dim=-1, keepdim=True).values) / temperature
        if top_k:
            scores, indices = scores.topk(top_k, dim=-1)
            choice = torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1)
            return indices.gather(-1, choice).squeeze(-1)
        return torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1).squeeze(-1)

    def _draw_pixel(self, context, temperature, top_k, do_sample, known=None):
        h = self._encode(context[:, -self.config.max_position_embeddings:])[:, -1]
        k = 0 if known is None else known.size(1)
        r = known[:, 0] if k else self._sample(self.channel_heads[0](h), temperature, top_k, do_sample)
        h = h + self.condition_r(r)
        g = known[:, 1] if k >= 2 else self._sample(self.channel_heads[1](h), temperature, top_k, do_sample)
        h = h + self.condition_g(g)
        b = self._sample(self.channel_heads[2](h), temperature, top_k, do_sample)
        return torch.stack((r, g, b), dim=-1).to(context.dtype).unsqueeze(1)

    @contextmanager
    def _generation_mode(self):
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            yield
        finally:
            for module, mode in modes:
                module.training = mode

    @torch.no_grad()
    def generate_pixels(self, pixel_values, max_new_pixels=64, temperature=0.8, top_k=40, do_sample=True):
        steps, temperature, top_k = self._generation_options(max_new_pixels, temperature, top_k)
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim not in (2, 3) or pixel_values.shape[-1] != 3:
            raise ValueError("prompt must have shape [sequence, 3] or [batch, sequence, 3]")
        out = pixel_values.unsqueeze(0) if pixel_values.ndim == 2 else pixel_values
        if not out.size(1):
            raise ValueError("a nonempty prompt is required")
        self._validate_bytes(out, "prompt")
        if steps and not out.is_floating_point() and torch.iinfo(out.dtype).max < 255:
            raise TypeError("prompt dtype must represent every byte from 0 to 255")
        out = out.to(device=self.input_projection.weight.device)
        with self._generation_mode():
            for _ in range(steps):
                out = torch.cat((out, self._draw_pixel(out, temperature, top_k, do_sample)), dim=1)
        return out

    @torch.no_grad()
    def generate_text(self, prompt, max_new_pixels=64, temperature=0.8,
                      top_k=40, do_sample=True, trim_padding=False):
        """Append up to 3 * max_new_pixels sampled bytes before optional NUL trimming.

        Preserve all prompt bytes. For incomplete pixels, supply the already-known
        channels as conditions. A one- or two-byte prompt has no complete preceding
        pixel, so use a single zero RGB context as an explicit start convention.
        """
        if not isinstance(prompt, str):
            raise TypeError("prompt must be str")
        steps, temperature, top_k = self._generation_options(max_new_pixels, temperature, top_k)
        raw = prompt.encode("utf-8")
        if not steps:
            return prompt
        if not raw:
            raise ValueError("a nonempty prompt is required")
        device = self.input_projection.weight.device
        split = len(raw) // 3 * 3
        context = torch.tensor(list(raw[:split] or bytes(3)), dtype=torch.uint8, device=device).reshape(1, -1, 3)
        remainder = len(raw) - split
        known = torch.tensor(list(raw[split:]), dtype=torch.long, device=device).reshape(1, remainder)
        generated = []
        with self._generation_mode():
            for step in range(steps + bool(remainder)):
                pixel = self._draw_pixel(context, temperature, top_k, do_sample,
                                         known=known if step == 0 and remainder else None)
                generated.append(pixel)
                context = torch.cat((context[:, -self.config.max_position_embeddings:], pixel), dim=1)
        continuation = torch.cat(generated, dim=1).flatten()[remainder:remainder + 3 * steps]
        tail = bytes(continuation.tolist())
        if trim_padding:
            tail = tail.rstrip(b"\0")
        return prompt + tail.decode("utf-8", errors="replace")
