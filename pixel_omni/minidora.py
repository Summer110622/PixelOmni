"""Minidora PNRLM4 decoder integrated with PixelOmni multimodal source encoding.

The recurrent decoder consumes RGB byte triples and cross-attends to the
PixelOmni source memory. Output-only tuning is supported for experiments.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput

from .modeling_pixel import PixelPreTrainedModel
from .omni import OmniPixelConfig, SourceContext, _utf8_transitions
from .omni_data import EOS, IGNORE


class PNRLM4Block(nn.Module):
    """PyTorch reference implementation of the Minidora recurrent block."""

    def __init__(self, config):
        super().__init__()
        e, mf = config.hidden_size, config.intermediate_size
        nh = e // config.head_dim
        scale = (2 * config.num_hidden_layers) ** -0.5
        a0 = torch.exp(torch.linspace(math.log(config.decay_min),
                                      math.log(config.decay_max), e))
        self.la = nn.Parameter(torch.logit(a0))
        self.n1 = nn.Parameter(torch.ones(e))
        self.n2 = nn.Parameter(torch.ones(e))
        self.wi = nn.Parameter(torch.randn(e, e) * e ** -0.5)
        self.wo = nn.Parameter(torch.randn(e, e) * e ** -0.5 * scale)
        self.U = nn.Parameter(torch.zeros(nh, config.head_rank, config.head_dim))
        self.W = nn.Parameter(torch.zeros(nh, config.head_rank, config.head_dim))
        self.wgu = nn.Parameter(torch.randn(2 * mf, e) * e ** -0.5)
        self.wd = nn.Parameter(torch.randn(e, mf) * mf ** -0.5 * scale)
        self.eps = config.rms_norm_eps

    def forward(self, x):
        b, t, e = x.shape
        nh, rank, hd = self.U.shape
        u = F.linear(F.rms_norm(x.float(), (e,), self.n1.float(), self.eps),
                     self.wi.float())
        alpha = torch.sigmoid(self.la.float())
        U, W = self.U.float(), self.W.float()
        state = torch.zeros(b, e, device=x.device, dtype=torch.float32)
        outputs = []
        for i in range(t):
            q = (state.view(b, nh, 1, hd) * U).sum(-1) * 0.8
            recurrent = (q.unsqueeze(-1) * W).sum(2).reshape(b, e)
            candidate = torch.tanh(u[:, i].float() + recurrent)
            state = alpha * state + (1.0 - alpha) * candidate
            outputs.append(state.to(x.dtype))
        h = torch.stack(outputs, dim=1)
        x = x + F.linear(h, self.wo.to(x.dtype))
        g, v = F.linear(
            F.rms_norm(x.float(), (e,), self.n2.float(), self.eps),
            self.wgu.float()
        ).chunk(2, -1)
        return x + F.linear((F.silu(g) * v).to(x.dtype), self.wd.to(x.dtype))


class MinidoraRecurrentDecoder(nn.Module):
    """PNRLM4 RGB decoder with conditional byte heads and explicit EOS scores."""

    def __init__(self, config):
        super().__init__()
        e, vocab = config.hidden_size, config.byte_vocab_size
        self.e0 = nn.Parameter(torch.randn(vocab, e) * 0.05)
        self.e1 = nn.Parameter(torch.randn(vocab, e) * 0.05)
        self.e2 = nn.Parameter(torch.randn(vocab, e) * 0.05)
        self.blks = nn.ModuleList(PNRLM4Block(config)
                                  for _ in range(config.num_hidden_layers))
        self.nf = nn.Parameter(torch.ones(e))
        self.cr = nn.Parameter(torch.randn(vocab, e) * 0.02)
        self.cg = nn.Parameter(torch.randn(vocab, e) * 0.02)
        self.wr = nn.Parameter(torch.randn(vocab, e) * e ** -0.5)
        self.br = nn.Parameter(torch.zeros(vocab))
        self.wg = nn.Parameter(torch.randn(vocab, e) * e ** -0.5)
        self.bg = nn.Parameter(torch.zeros(vocab))
        self.wb = nn.Parameter(torch.randn(vocab, e) * e ** -0.5)
        self.bb = nn.Parameter(torch.zeros(vocab))
        self.stop = nn.ModuleList(nn.Linear(e, 1) for _ in range(3))
        self.config = config

    def encode(self, previous):
        x = (F.embedding(previous[..., 0].long(), self.e0.float())
             + F.embedding(previous[..., 1].long(), self.e1.float())
             + F.embedding(previous[..., 2].long(), self.e2.float()))
        for block in self.blks:
            x = block(x)
        return F.rms_norm(x.float(), (x.size(-1),), self.nf.float(),
                          self.config.rms_norm_eps)

    def scores(self, h, channel):
        weights = (self.wr, self.wg, self.wb)
        biases = (self.br, self.bg, self.bb)
        byte_logits = F.linear(h, weights[channel].float(), biases[channel].float())
        return torch.cat((byte_logits, self.stop[channel](h.float())), dim=-1)

    def load_minidora(self, source):
        """Copy compatible tensors from a loaded summerAIO/minidora model."""
        source_state = source.state_dict()
        own = self.state_dict()
        copied = {}
        for key, value in source_state.items():
            if key in own and own[key].shape == value.shape:
                copied[key] = value
        missing, unexpected = self.load_state_dict(copied, strict=False)
        return {"copied": sorted(copied), "missing": missing,
                "unexpected": unexpected}


class MinidoraForOmni2Text(PixelPreTrainedModel):
    """PixelOmni multimodal source encoder + Minidora PNRLM4 text decoder."""

    config_class = OmniPixelConfig
    base_model_prefix = "minidora_omni"
    main_input_name = "source_values"

    def __init__(self, config):
        if not hasattr(config, "head_dim"):
            config.head_dim = config.hidden_size // config.num_attention_heads
        if not hasattr(config, "head_rank"):
            config.head_rank = 4
        if not hasattr(config, "byte_vocab_size"):
            config.byte_vocab_size = 256
        if not hasattr(config, "rms_norm_eps"):
            config.rms_norm_eps = 1e-6
        if not hasattr(config, "decay_min"):
            config.decay_min = 0.05
        if not hasattr(config, "decay_max"):
            config.decay_max = 0.999
        super().__init__(config)
        self.decoder = MinidoraRecurrentDecoder(config)
        self.context = SourceContext(config)
        # PixelOmni modality adapters. These are persistent trainable/frozen
        # modules, not temporary layers created during each forward pass.
        h = config.hidden_size
        width = 3 * config.patch_size ** 2
        self.media = nn.Linear(width, h)
        self.text_channels = nn.Embedding(256, 8)
        self.text_proj = nn.Linear(3 * config.text_patch_pixels * 9, h)
        self.waveform = nn.Linear(width // 2, h, bias=False)
        self.kind = nn.Embedding(4, h)
        self.length = nn.Embedding(width + 1, h)
        self.start = nn.Embedding(2, h)
        self.frame = nn.Embedding(config.max_frames + 1, h)
        self.post_init()

    @classmethod
    def from_minidora(cls, source, config=None, **source_options):
        """Initialize PNRLM4 from a loaded Minidora checkpoint.

        The PixelOmni source encoder is newly initialized; it is not pretrained
        by the text-only Minidora checkpoint.
        """
        if config is None:
            options = source.config.to_dict()
            for key in ("model_type", "architectures", "auto_map", "_name_or_path"):
                options.pop(key, None)
            options.update(source_options)
            options.setdefault("num_attention_heads", 8)
            options.setdefault("num_encoder_layers", 2)
            options.setdefault("max_source_patches", 1024)
            config = OmniPixelConfig(**options)
        model = cls(config)
        report = model.decoder.load_minidora(source)
        return model, report

    def freeze_except_output(self):
        """Freeze all parameters except conditional byte and EOS output heads."""
        self.requires_grad_(False)
        trainable = (
            "decoder.cr", "decoder.cg",
            "decoder.wr", "decoder.br",
            "decoder.wg", "decoder.bg",
            "decoder.wb", "decoder.bb",
            "decoder.stop",
        )
        for name, parameter in self.named_parameters():
            if any(name == prefix or name.startswith(prefix + ".") for prefix in trainable):
                parameter.requires_grad_(True)
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def encode(self, source_values, source_metadata):
        """Encode packed text/image/audio/video inputs into cached source K/V."""
        cfg = self.config
        text_width = 3 * cfg.text_patch_pixels
        width = self.media.in_features
        if (source_values.ndim != 3 or source_values.size(-1) not in (text_width, width)
                or source_values.dtype != torch.uint8):
            raise ValueError("Expected packed uint8 source_values [B,N,patch_bytes]")
        b, n, _ = source_values.shape
        if not b or not 0 < n <= cfg.max_source_patches:
            raise ValueError("Empty batch or source length out of bounds")
        if source_metadata.shape != (b, n, 4) or source_metadata.dtype != torch.long:
            raise ValueError("Expected int64 source_metadata [B,N,4]")
        kind, length, start, frame = source_metadata.unbind(-1)
        valid = length > 0
        invalid = (length < 0) | (length > source_values.size(-1))
        invalid |= (kind == 0) & (length > text_width)
        if source_values.size(-1) != width:
            invalid |= kind != 0
        if (invalid.any(1) | ~valid.any(1)).any():
            raise ValueError("Invalid metadata or all-padding source")
        mask = valid[:, None, None, :]
        active = torch.arange(source_values.size(-1), device=length.device) < length[..., None]
        values = source_values.to(self.media.weight.dtype) / 127.5 - 1.
        values = values.masked_fill(~active, 0.)
        ids = source_values[..., :text_width].long()
        embeddings = self.text_channels(ids) * active[..., :text_width, None]
        text = torch.cat((values[..., :text_width], embeddings.flatten(-2)), dim=-1)
        x = self.text_proj(text)
        if source_values.size(-1) == width:
            x = torch.where((kind == 0)[..., None], x, self.media(values))
            audio = (kind == 2) & valid
            raw = source_values[audio].masked_fill(~active[audio], 0).float()
            if raw.numel():
                high = raw[:, 1::2]
                pcm = (raw[:, ::2] + 256 * high - 65536 * (high >= 128)) / 32768
                x[audio] = x[audio] + self.waveform(pcm.to(self.waveform.weight.dtype)).abs().to(x.dtype)
        x = x + self.kind(kind) + self.length(length) + self.start(start) + self.frame(frame)
        return self.context.encode(x, mask)

    def forward(self, source_values, source_metadata, labels=None):
        memory = self.encode(source_values, source_metadata)
        b = source_values.size(0)
        if labels is not None:
            if labels.dtype != torch.long or labels.ndim != 3 or labels.shape[0] != b or labels.shape[2] != 3:
                raise ValueError("labels must be int64 [batch, target_length, 3]")
            if not 0 < labels.size(1) <= self.config.max_position_embeddings:
                raise ValueError("Target length exceeds decoder context")
            flat = labels.flatten(1)
            eos = flat.eq(EOS)
            after = eos.long().cumsum(1) - eos.long() > 0
            if ((eos.sum(1) != 1).any() or (flat.eq(IGNORE) != after).any()
                    or ((flat < 0) & ~after).any() or (flat > EOS).any()):
                raise ValueError("Labels must contain bytes, one EOS, then -100 padding")
            previous = torch.cat((source_values.new_zeros((b, 1, 3)),
                                  labels[:, :-1].clamp(0, 255).to(torch.uint8)), dim=1)
        else:
            previous = source_values.new_zeros((b, 1, 3))
        h = self.decoder.encode(previous)
        h = self.context.attend(h, memory)
        logits = []
        for channel, condition in enumerate((self.decoder.cr, self.decoder.cg, None)):
            scores = self.decoder.scores(h, channel)
            logits.append(scores)
            if condition is not None and labels is not None:
                h = h + F.embedding(labels[..., channel].clamp(0, 255), condition.float())
            elif condition is not None:
                h = h + condition(scores[..., :256].argmax(-1))
        logits = torch.stack(logits, dim=2)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, 257).float(),
                                   labels.reshape(-1), ignore_index=IGNORE)
        return CausalLMOutput(loss=loss, logits=logits)

    @torch.inference_mode()
    def generate_text(self, source_values, source_metadata, max_new_bytes=128):
        if not 0 <= max_new_bytes <= 3 * self.config.max_position_embeddings:
            raise ValueError("max_new_bytes exceeds decoder context")
        memory = self.encode(source_values, source_metadata)
        b, device = source_values.size(0), source_values.device
        previous = source_values.new_zeros((b, 1, 3))
        states = torch.zeros(b, dtype=torch.long, device=device)
        transitions = _utf8_transitions().to(device)
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        generated = [[] for _ in range(b)]
        for offset in range(0, max_new_bytes, 3):
            h = self.context.attend(self.decoder.encode(previous), memory)[:, -1]
            pixel = []
            for channel, condition in enumerate((self.decoder.cr, self.decoder.cg, None)):
                scores = self.decoder.scores(h, channel)
                scores = scores.masked_fill(transitions[states] < 0, -torch.inf)
                choice = scores.argmax(-1).masked_fill(finished, EOS)
                states = transitions[states, choice]
                finished |= choice.eq(EOS)
                pixel.append(choice.clamp_max(255))
                for i, token in enumerate(choice.tolist()):
                    if token == EOS:
                        continue
                    generated[i].append(token)
                if channel < 2:
                    if condition is not None:
                        h = h + condition(choice.clamp_max(255))
                if finished.all() or offset + channel + 1 >= max_new_bytes:
                    break
            if finished.all() or len(pixel) < 3:
                break
            previous = torch.cat((previous, torch.stack(pixel, -1).unsqueeze(1).byte()), dim=1)
            if previous.size(1) > self.config.max_position_embeddings:
                previous = previous[:, -self.config.max_position_embeddings:]
        return [bytes(row).decode("utf-8", errors="ignore") for row in generated]
