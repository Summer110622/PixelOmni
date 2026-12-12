"""Omni Pixel: a bidirectional source encoder and the existing autoregressive Pixel LM."""
import operator

import torch
from torch import nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput

from .configuration_pixel import PixelConfig
from .modeling_pixel import PixelBlock, PixelForCausalLM, PixelPreTrainedModel
from .omni_data import AUDIO, EOS, IGNORE, TEXT


class OmniPixelConfig(PixelConfig):
    model_type = "omni_pixel"

    def __init__(self, num_encoder_layers=2, max_source_patches=1024, image_size=32,
                 patch_size=8, max_frames=4, sample_rate=16000, text_patch_pixels=8, **kwargs):
        super().__init__(**kwargs)
        for name, value in (("num_encoder_layers", num_encoder_layers),
                            ("max_source_patches", max_source_patches),
                            ("image_size", image_size), ("patch_size", patch_size),
                            ("text_patch_pixels", text_patch_pixels),
                            ("max_frames", max_frames), ("sample_rate", sample_rate)):
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, value)
        if image_size % patch_size or patch_size % 2:
            raise ValueError("patch_size must be even and divide image_size")
        if text_patch_pixels > patch_size ** 2:
            raise ValueError("A text patch must fit inside a media patch")


class SourceContext(nn.Module):
    """Shared bidirectional encoder, cross-attention and residual feed-forward layer."""

    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.dropout = config.attention_dropout
        self.gradient_checkpointing = False
        h = config.hidden_size
        self.position = nn.Embedding(config.max_source_patches, h)
        self.encoder = nn.ModuleList(PixelBlock(config) for _ in range(config.num_encoder_layers))
        self.memory_norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.kv = nn.Linear(h, 2 * h, bias=False)
        self.query = nn.Linear(h, h, bias=False)
        self.out = nn.Linear(h, h, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(h, eps=config.layer_norm_eps),
                                nn.Linear(h, config.intermediate_size), nn.GELU(),
                                nn.Linear(config.intermediate_size, h), nn.Dropout(config.hidden_dropout))
        self.norm = nn.LayerNorm(h, eps=config.layer_norm_eps)

    def _heads(self, x):
        return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    def encode(self, x, mask):
        x = x + self.position(torch.arange(x.size(1), device=x.device))
        for layer in self.encoder:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(layer, x, is_causal=False, attention_mask=mask, use_reentrant=False)
            else:
                x = layer(x, is_causal=False, attention_mask=mask)
        k, v = self.kv(self.memory_norm(x)).chunk(2, dim=-1)
        return self._heads(k), self._heads(v), mask

    def attend(self, h, memory):
        k, v, mask = memory
        attended = F.scaled_dot_product_attention(
            self._heads(self.query(h)), k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.)
        h = h + self.out(attended.transpose(1, 2).flatten(2))
        return self.norm(h + self.ff(h))


class PixelForOmni2Text(PixelPreTrainedModel):
    """Teacher forcing uses only complete previous triples and earlier channels."""

    config_class = OmniPixelConfig
    base_model_prefix = "omni_pixel"
    main_input_name = "source_values"

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        width = 3 * config.patch_size ** 2
        self.decoder = PixelForCausalLM(config)
        self.media = nn.Linear(width, h)
        self.text_channels = nn.Embedding(256, 8)
        self.text_proj = nn.Linear(3 * config.text_patch_pixels * 9, h)
        self.waveform = nn.Linear(width // 2, h, bias=False)
        self.kind = nn.Embedding(4, h)
        self.length = nn.Embedding(width + 1, h)
        self.start = nn.Embedding(2, h)
        self.frame = nn.Embedding(config.max_frames + 1, h)
        self.context = SourceContext(config)
        # EOS has its own score at each channel, so byte 0 is always data.
        self.stop = nn.ModuleList(nn.Linear(h, 1) for _ in range(3))
        self.post_init()

    @classmethod
    def from_pixel(cls, pixel, **encoder_options):
        """Copy the entire trained Pixel decoder. Extra encoder parameters start fresh."""
        if not isinstance(pixel, PixelForCausalLM):
            raise TypeError("Expected a PixelForCausalLM instance")
        options = pixel.config.to_dict()
        for key in ("model_type", "architectures", "auto_map", "_name_or_path"):
            options.pop(key, None)
        options.update(encoder_options)
        model = cls(OmniPixelConfig(**options))
        model.decoder.load_state_dict(pixel.state_dict(), strict=True)
        return model

    def encode(self, source_values, source_metadata):
        """Encode only user-provided input, and cache projected K/V across decoding steps."""
        cfg = self.config
        text_width = 3 * cfg.text_patch_pixels
        if (source_values.ndim != 3 or source_values.size(-1) not in (text_width, self.media.in_features) or
                source_values.dtype != torch.uint8):
            raise ValueError("Expected packed uint8 source_values [B,N,patch_bytes]")
        b, n, width = source_values.shape
        if not b or not 0 < n <= cfg.max_source_patches:
            raise ValueError("Empty batch or source length out of bounds")
        if source_metadata.shape != (b, n, 4) or source_metadata.dtype != torch.long:
            raise ValueError("Expected int64 source_metadata [B,N,4]")
        kind, length, start, frame = source_metadata.unbind(-1)
        valid = length > 0
        invalid = (length < 0) | (length > width) | ((kind == TEXT) & (length > text_width))
        if width != self.media.in_features:
            invalid |= kind != TEXT
        if (invalid.any(1) | ~valid.any(1)).any():
            raise ValueError("Invalid metadata or all-padding source")
        mask = valid[:, None, None, :]
        active = torch.arange(width, device=length.device) < length[..., None]
        values = source_values.to(self.media.weight.dtype) / 127.5 - 1.
        values = values.masked_fill(~active, 0.)
        # Keep byte identities and raw RGB values. A position-specific linear mix
        # reduces the number of *source* attention positions without dropping bytes.
        ids = source_values[..., :text_width].long()
        embeddings = self.text_channels(ids) * active[..., :text_width, None]
        text = torch.cat((values[..., :text_width], embeddings.flatten(-2)), dim=-1)
        x = self.text_proj(text)
        if width == self.media.in_features:
            x = torch.where((kind == TEXT)[..., None], x, self.media(values))
            # Preserve raw PCM bytes, but expose signed sample amplitudes as well.
            audio = (kind == AUDIO) & valid
            raw = source_values[audio].masked_fill(~active[audio], 0).float()
            if raw.numel():
                high = raw[:, 1::2]
                pcm = (raw[:, ::2] + 256 * high - 65536 * (high >= 128)) / 32768
                features = self.waveform(pcm.to(self.waveform.weight.dtype)).abs()
                x[audio] = x[audio] + features.to(x.dtype)
        x = x + self.kind(kind) + self.length(length) + self.start(start) + self.frame(frame)
        return self.context.encode(x, mask)

    def _decode(self, previous, memory, last_only=False):
        h = self.decoder._encode(previous)
        if last_only:
            h = h[:, -1:]
        return self.context.attend(h, memory)

    def _scores(self, h, channel):
        return torch.cat((self.decoder.channel_heads[channel](h), self.stop[channel](h)), dim=-1)

    def forward(self, source_values, source_metadata, labels=None):
        """Return [B,T,3,257] scores aligned to labels. No labels predicts the first triple."""
        memory = self.encode(source_values, source_metadata)
        b = source_values.size(0)
        previous = source_values.new_zeros((b, 1, 3))
        if labels is not None:
            if (labels.dtype != torch.long or labels.ndim != 3 or labels.size(0) != b
                    or labels.size(2) != 3 or not 0 < labels.size(1) <= self.config.max_position_embeddings):
                raise ValueError("Expected int64 labels [B,T,3] within the decoder context")
            flat = labels.flatten(1)
            end = flat.eq(EOS)
            after = end.long().cumsum(1) - end.long() > 0
            if ((end.sum(1) != 1).any() or (flat.eq(IGNORE) != after).any()
                    or ((flat < 0) & ~after).any() or (flat > EOS).any()):
                raise ValueError("Labels must be bytes, one EOS, then only -100 padding")
            previous = torch.cat((previous, labels[:, :-1].clamp(0, 255).byte()), dim=1)
        h = self._decode(previous, memory)
        scores = []
        for channel, condition in enumerate((self.decoder.condition_r, self.decoder.condition_g, None)):
            logits = self._scores(h, channel)
            scores.append(logits)
            if condition is not None:
                choice = logits.argmax(-1) if labels is None else labels[..., channel]
                h = h + condition(choice.clamp(0, 255))
        logits = torch.stack(scores, dim=2)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, 257).float(), labels.reshape(-1), ignore_index=IGNORE)
        return CausalLMOutput(logits=logits, loss=loss)

    @torch.inference_mode()
    def generate_text(self, source_values, source_metadata, max_new_bytes=None,
                      do_sample=False, temperature=1., top_k=0):
        """Return one UTF-8 answer per example. Stop at EOS or the last complete character."""
        limit = 3 * self.config.max_position_embeddings
        budget = min(limit, 128) if max_new_bytes is None else operator.index(max_new_bytes)
        if not 0 <= budget <= limit:
            raise ValueError(f"max_new_bytes must be between 0 and {limit}")
        _, temperature, _ = self.decoder._generation_options(budget, temperature, top_k)
        top_k = min(operator.index(top_k), 257)
        b = source_values.size(0)
        device = source_values.device
        with self.decoder._generation_mode():
            memory = self.encode(source_values, source_metadata)
            previous = source_values.new_zeros((b, 1, 3))
            transitions = _utf8_transitions().to(device)
            states = torch.zeros(b, dtype=torch.long, device=device)
            finished = torch.zeros(b, dtype=torch.bool, device=device)
            outputs = []
            for offset in range(0, budget, 3):
                h = self._decode(previous, memory, last_only=True)[:, 0]
                for c, condition in enumerate((self.decoder.condition_r, self.decoder.condition_g, None)):
                    scores = self._scores(h, c).float()
                    scores.masked_fill_(transitions[states] < 0, -torch.inf)
                    choice = self.decoder._sample(scores, temperature, top_k, do_sample)
                    choice = choice.masked_fill(finished, EOS)
                    states = transitions[states, choice]
                    finished |= choice.eq(EOS)
                    outputs.append(choice)
                    if finished.all() or offset + c + 1 == budget:
                        break
                    if condition is not None:
                        h = h + condition(choice.clamp_max(255))
                if finished.all() or len(outputs) == budget:
                    break
                pixel = torch.stack(outputs[-3:], dim=1).clamp_max(255).byte()
                previous = torch.cat((previous, pixel[:, None, :]), dim=1)
            if not outputs:
                return [""] * b
            rows = torch.stack(outputs, dim=1).tolist()
            # Only a budget cut can leave a partial code point.
            import codecs
            return [codecs.getincrementaldecoder("utf-8")().decode(
                bytes(row[:row.index(EOS)] if EOS in row else row), final=False
            ) for row in rows]


def _utf8_transitions():
    """0 is a boundary, 1..3 count remaining bytes, 4..7 restrict the next byte."""
    table = torch.full((8, 257), -1, dtype=torch.long)
    table[0, :128] = table[0, EOS] = 0
    table[0, 0xC2:0xE0] = 1
    table[0, 0xE0:0xF0] = 2
    table[0, 0xF0:0xF5] = 3
    for remaining in range(1, 4):
        table[remaining, 0x80:0xC0] = remaining - 1
    # Exclude overlong encodings, UTF-16 surrogates and code points above U+10FFFF.
    for state, lead, low, high, next_state in (
        (4, 0xE0, 0xA0, 0xC0, 1), (5, 0xED, 0x80, 0xA0, 1),
        (6, 0xF0, 0x90, 0xC0, 2), (7, 0xF4, 0x80, 0x90, 2),
    ):
        table[0, lead] = state
        table[state, low:high] = next_state
    return table
