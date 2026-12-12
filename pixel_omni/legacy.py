"""Losslessly load Pixel checkpoints with the original MultiheadAttention layout."""
import json
import re
from pathlib import Path

from safetensors import safe_open
from torch import nn
from transformers import PreTrainedModel

from .configuration_pixel import PixelConfig


_LEGACY_KEY = re.compile(
    r"(?:pixel\.)?blocks\.\d+\.(?:n[12]\.(?:weight|bias)|attn\.(?:in_proj_(?:weight|bias)|out_proj\.(?:weight|bias)))"
)
_REQUIRED_MODERN = re.compile(
    r"(?:pixel\.)?(?:condition_[rg]\.weight|blocks\.\d+\.(?:qkv|out_proj)\.(?:weight|bias))"
)
# Only these exact layer-local names changed in the original Pixel implementation.
_RENAMES = {
    "n1.weight": "norm1.weight", "n1.bias": "norm1.bias",
    "n2.weight": "norm2.weight", "n2.bias": "norm2.bias",
    "attn.in_proj_weight": "qkv.weight", "attn.in_proj_bias": "qkv.bias",
    "attn.out_proj.weight": "out_proj.weight", "attn.out_proj.bias": "out_proj.bias",
}


class _LegacyBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c.hidden_size
        self.n1 = nn.LayerNorm(h, eps=c.layer_norm_eps)
        self.attn = nn.MultiheadAttention(h, c.num_attention_heads, dropout=c.attention_dropout, batch_first=True)
        self.n2 = nn.LayerNorm(h, eps=c.layer_norm_eps)
        self.mlp = nn.Sequential(nn.Linear(h, c.intermediate_size), nn.GELU(),
                                 nn.Linear(c.intermediate_size, h), nn.Dropout(c.hidden_dropout))


class _LegacyReader(PreTrainedModel):
    """HF handles remote revisions, shard indexes and secure weight deserialization."""
    config_class = PixelConfig
    base_model_prefix = "pixel"

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        self.input_projection = nn.Linear(3, h)
        self.position = nn.Embedding(config.max_position_embeddings, h)
        self.blocks = nn.ModuleList(_LegacyBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.channel_heads = nn.ModuleList(nn.Linear(h, 256) for _ in range(3))
        self.post_init()


def _contains_legacy(keys):
    return any(_LEGACY_KEY.fullmatch(key) for key in keys)


def _is_local_legacy(source, kwargs):
    # Read only the header/index when the standard local safetensors files are present.
    # On the Hub, variant files or other formats, HF's loading report detects the layout.
    state = kwargs.get("state_dict")
    if state is not None:
        return _contains_legacy(state)
    if not isinstance(source, (str, Path)) or kwargs.get("variant") or kwargs.get("use_safetensors") is False:
        return False
    path = Path(source) / (kwargs.get("subfolder") or "")
    single, index = path / "model.safetensors", path / "model.safetensors.index.json"
    if single.is_file():
        with safe_open(single, framework="pt", device="cpu") as weights:
            return _contains_legacy(weights.keys())
    if index.is_file():
        return _contains_legacy(json.loads(index.read_text(encoding="utf8"))["weight_map"])
    return False


def _raise_on_incomplete(info):
    problems = {k: v for k, v in info.items() if v and k in
                ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors")}
    if problems:
        raise ValueError(f"Incomplete or mixed Pixel checkpoint; refusing partial migration: {problems}")


def _load_legacy(native_loader, source, model_args, kwargs):
    # First read the *original* architecture strictly. HF's public loader supports
    # both sharded safetensors and the binary formats allowed by the installed HF.
    file_options = {"cache_dir", "revision", "subfolder", "token", "local_files_only", "force_download",
                    "proxies", "use_auth_token", "variant", "use_safetensors", "config", "state_dict",
                    "_commit_hash", "trust_remote_code"}
    options = {k: v for k, v in kwargs.items() if k in file_options}
    legacy, info = _LegacyReader.from_pretrained(source, **options, torch_dtype="auto", output_loading_info=True)
    _raise_on_incomplete(info)
    cfg = PixelConfig.from_dict(legacy.config.to_dict())
    cfg.attention_bias = True
    state = {}
    for key, tensor in legacy.state_dict().items():
        if key.startswith("blocks."):
            prefix, index, component = key.split(".", 2)
            key = f"{prefix}.{index}.{_RENAMES.get(component, component)}"
        state[key] = tensor
    # Initial conditional offsets must be *zero* for every possible earlier byte.
    # The two tables remain learnable in the converted model.
    exemplar = state["input_projection.weight"]
    for channel in ("r", "g"):
        state[f"condition_{channel}.weight"] = exemplar.new_zeros((256, cfg.hidden_size))
    del legacy
    # The converted weights are already in memory. A Hub/path argument alongside a
    # state_dict is disallowed by current Transformers. Keep placement/dtype settings.
    destination_options = {k: v for k, v in kwargs.items() if k not in file_options}
    destination_options.pop("ignore_mismatched_sizes", None)
    destination_options.pop("key_mapping", None)
    model, loading = native_loader(None, *model_args, config=cfg, state_dict=state,
                                   output_loading_info=True, **destination_options)
    _raise_on_incomplete(loading)
    return model, loading


def load_pixel_checkpoint(native_loader, pretrained_model_name_or_path=None, *model_args, **kwargs):
    """Load current or original weights and preserve the caller's HF return type."""
    source = pretrained_model_name_or_path
    want_info = kwargs.pop("output_loading_info", False)
    if _is_local_legacy(source, kwargs):
        model, info = _load_legacy(native_loader, source, model_args, kwargs)
    else:
        model, info = native_loader(source, *model_args, output_loading_info=True, **kwargs)
        if _contains_legacy(info.get("unexpected_keys", ())):
            # Applies to remote/variant/bin sources without a local safetensors header.
            # Never return the speculative partially initialized modern model.
            del model
            model, info = _load_legacy(native_loader, source, model_args, kwargs)
        else:
            missing = [k for k in info.get("missing_keys", ()) if _REQUIRED_MODERN.fullmatch(k)]
            if missing:
                raise ValueError(f"Incomplete Pixel checkpoint; missing attention or channel weights: {missing}")
    return (model, info) if want_info else model
