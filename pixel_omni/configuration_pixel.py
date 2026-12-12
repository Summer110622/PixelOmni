from transformers import PretrainedConfig


class PixelConfig(PretrainedConfig):
    model_type = "pixel"

    def __init__(
        self,
        hidden_size=384,
        num_hidden_layers=6,
        num_attention_heads=6,
        intermediate_size=1536,
        max_position_embeddings=1024,
        channels=3,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        initializer_range=0.02,
        layer_norm_eps=1e-5,
        use_cache=False,
        attention_bias=False,
        **kwargs,
    ):
        if channels != 3:
            raise ValueError("Pixel uses exactly three RGB channels")
        if hidden_size <= 0 or num_hidden_layers <= 0 or num_attention_heads <= 0:
            raise ValueError("Model dimensions must be positive")
        if hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if intermediate_size <= 0 or max_position_embeddings <= 0:
            raise ValueError("intermediate_size and max_position_embeddings must be positive")
        if not 0.0 <= hidden_dropout < 1.0 or not 0.0 <= attention_dropout < 1.0:
            raise ValueError("Dropout probabilities must be in [0, 1)")
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.channels = channels
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.use_cache = use_cache
        # Pre-SDPA MultiheadAttention checkpoints have trained QKV/output biases.
        self.attention_bias = attention_bias
        super().__init__(**kwargs)
