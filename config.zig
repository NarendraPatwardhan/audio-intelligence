/// Configuration for LFM2.5-Audio-1.5B model.
///
/// Parsed from HuggingFace `config.json` which nests sub-configs:
/// - `lfm`: The LFM2 backbone config (same structure as text-only LFM2)
/// - `encoder`: Conformer encoder config
/// - `depthformer`: Depthformer config
/// - `preprocessor`: Mel spectrogram preprocessing config
///
/// Weight key prefixes in model.safetensors:
///   lfm.*                  — LFM2 backbone
///   conformer.*            — Conformer encoder
///   audio_adapter.model.*  — Adapter MLP
///   audio_embedding.*      — Audio codebook embedding
///   depth_linear.*         — Depth projection
///   depth_embeddings.{0-7}.* — Per-codebook embeddings
///   depthformer.layers.*   — Depthformer transformer layers
///
/// Detokenizer weights are in audio_detokenizer/model.safetensors with its own config.

pub const AudioConfig = struct {
    /// Number of audio codebooks.
    codebooks: u32 = 8,
    /// Whether audio embeddings are tied.
    tie_audio_embeddings: bool = false,

    /// Preprocessor (mel spectrogram) settings.
    preprocessor: PreprocessorConfig = .{},

    /// Conformer encoder settings.
    encoder: EncoderConfig = .{},

    /// Depthformer settings.
    depthformer: DepthformerConfig = .{},

    /// LFM2 backbone config.
    lfm: LfmConfig,
};

pub const PreprocessorConfig = struct {
    sample_rate: u32 = 16000,
    normalize: []const u8 = "per_feature",
    window_size: f32 = 0.025,
    window_stride: f32 = 0.01,
    window: []const u8 = "hann",
    features: u32 = 128,
    n_fft: u32 = 512,
    log: bool = true,
    frame_splicing: u32 = 1,
    dither: f32 = 1e-5,
    pad_to: u32 = 0,
    pad_value: f32 = 0.0,
};

pub const EncoderConfig = struct {
    feat_in: u32 = 128,
    n_layers: u32 = 17,
    d_model: u32 = 512,
    subsampling: []const u8 = "dw_striding",
    subsampling_factor: u32 = 8,
    subsampling_conv_channels: u32 = 256,
    ff_expansion_factor: u32 = 4,
    self_attention_model: []const u8 = "rel_pos",
    n_heads: u32 = 8,
    conv_kernel_size: u32 = 9,
    conv_norm_type: []const u8 = "batch_norm",
    pos_emb_max_len: u32 = 5000,
    untie_biases: bool = true,
};

pub const DepthformerConfig = struct {
    layers: u32 = 6,
    dim: u32 = 1024,
    tie: bool = true,
};

/// LFM2 backbone configuration. Same structure as the text-only LFM2 config
/// but nested under the `lfm` key in the audio model's config.json.
pub const LfmConfig = struct {
    architectures: []const []const u8 = &.{},
    block_auto_adjust_ff_dim: bool = true,
    block_dim: u32 = 2048,
    block_ff_dim: u32 = 12288,
    block_ffn_dim_multiplier: f32 = 1.0,
    block_mlp_init_scale: f32 = 1.0,
    block_multiple_of: u32 = 256,
    block_norm_eps: f32 = 1e-5,
    block_out_init_scale: f32 = 1.0,
    block_use_swiglu: bool = true,
    block_use_xavier_init: bool = true,
    bos_token_id: u32 = 1,
    conv_L_cache: u32 = 3,
    conv_bias: bool = false,
    conv_dim: u32 = 2048,
    conv_use_xavier_init: bool = true,
    dtype: []const u8 = "bfloat16",
    eos_token_id: u32 = 7,
    hidden_size: u32 = 2048,
    initializer_range: f32 = 0.02,
    intermediate_size: u32 = 12288,
    layer_types: []const []const u8 = &.{},
    max_position_embeddings: u32 = 128000,
    model_type: []const u8 = "lfm2",
    norm_eps: f32 = 1e-5,
    num_attention_heads: u32 = 32,
    num_heads: u32 = 32,
    num_hidden_layers: u32 = 16,
    num_key_value_heads: u32 = 8,
    pad_token_id: u32 = 0,
    rope_theta: f32 = 1000000.0,
    tie_embedding: bool = false,
    transformers_version: []const u8 = "",
    use_cache: bool = true,
    use_pos_enc: bool = true,
    vocab_size: u32 = 65536,

    // Audio detokenizer specific fields (used when parsing detokenizer config).
    sliding_window: ?u32 = null,
    output_size: ?u32 = null,
};

/// Special token and code IDs for the audio model.
pub const SpecialTokens = struct {
    /// Token ID for `<|audio_start|>` in text vocabulary.
    pub const audio_start_text_token: u32 = 128;
    /// Token ID for `<|im_end|>` in audio codebook space.
    pub const im_end_audio_token: u32 = 7;
    /// Audio code indicating end of audio output.
    pub const eoaudio_code: u32 = 2048;
    /// Codebook vocab size (0..2048 inclusive).
    pub const codebook_vocab_size: u32 = 2049;
    /// Total audio embedding vocab = codebook_vocab_size * codebooks.
    /// Actually 16392 = 2049 * 8 in the weights.
    pub const audio_embedding_vocab: u32 = 16392;
};
