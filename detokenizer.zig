/// Audio detokenizer — converts audio codes (1, 8, T) to windowed time frames.
///
/// Architecture:
///   FusedEmbedding(8×2048 codes → 512-dim, mean across codebooks)
///   → 6× nearest neighbor upsample
///   → LFM2 backbone (8 layers, hidden=512, sliding_window=30)
///   → Linear(512, 1282) → split to log_magnitude(641) + angle(641)
///   → polar reconstruction → IRFFT(n_fft=1280) → Hann window
///
/// Returns windowed time frames (batch, frames, n_fft=1280).
/// Caller does overlap-add on host to produce final waveform.
///
/// Weight file: detokenizer.safetensors
///   emb.emb.weight: (16384, 512) — FusedEmbedding (8*2048 = 16384)
///   lfm.*: LFM2 backbone weights
///   lin.weight: (1282, 512), lin.bias: (1282,)
///   istft.window: (1280,) — Hann window

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;
const Tensor = zml.Tensor;

const cfg = @import("config.zig");
const backbone = @import("backbone.zig");

pub const n_fft: u32 = 1280;
pub const hop_length: u32 = 320;
pub const n_fft_half: u32 = n_fft / 2 + 1; // 641
pub const upsample_factor: u32 = 6;

/// Detokenizer config (from audio_detokenizer/config.json).
pub const detok_config: cfg.LfmConfig = .{
    .block_dim = 512,
    .block_ff_dim = 3328,
    .conv_dim = 512,
    .hidden_size = 512,
    .intermediate_size = 3328,
    .layer_types = &.{ "conv", "conv", "sliding_attention", "conv", "sliding_attention", "conv", "sliding_attention", "conv" },
    .num_attention_heads = 16,
    .num_heads = 16,
    .num_hidden_layers = 8,
    .num_key_value_heads = 8,
    .sliding_window = 30,
    .vocab_size = 65536,
    .output_size = 1282,
};

pub const Detokenizer = struct {
    fused_embedding: Tensor,
    lfm_backbone: backbone.Backbone,
    lin_weight: Tensor,
    lin_bias: Tensor,
    istft_window: Tensor,

    pub fn init(allocator: std.mem.Allocator, store: zml.io.TensorStore.View) Detokenizer {
        return .{
            .fused_embedding = store.createTensor("emb.emb.weight", .{ .voc, .d }, null),
            .lfm_backbone = backbone.Backbone.init(allocator, store.withPrefix("lfm"), detok_config),
            .lin_weight = store.createTensor("lin.weight", .{ .out, .d }, null),
            .lin_bias = store.createTensor("lin.bias", .{.out}, null),
            .istft_window = store.createTensor("istft.window", .{.out}, null),
        };
    }

    /// Decode audio codes to windowed time-domain frames.
    /// codes: shape (batch=1, codebook=8, seq=T) — values in [0, 2047].
    /// Returns: windowed frames (batch, seq=6*T, out=1280) for host-side overlap-add.
    pub fn forward(
        self: Detokenizer,
        codes: Tensor,
        cache: backbone.Cache,
        attention_metadata: zml.attention.attention.Metadata,
        attention_parameters: zml.attention.attention.Parameters,
    ) struct { Tensor, backbone.Cache } {
        // Step 1: FusedEmbedding — offset codes per codebook, embed, mean.
        const codebook_offsets = Tensor.iota(.init(.{ .codebook = 8 }, .u32), .codebook)
            .convert(.u32)
            .mul(Tensor.scalar(@as(u32, 2048), .u32));
        const offset_codes = codes.add(codebook_offsets.broad(codes.shape()));

        // Gather: (voc=16384, d=512) indexed by (batch, codebook, seq) → (batch, codebook, seq, d)
        var embeds = self.fused_embedding.gather(.{ .voc = offset_codes }, .{});
        // Mean across codebooks
        embeds = embeds.mean(.codebook).squeeze(.codebook);

        // Step 2: 6x nearest-neighbor upsample along seq.
        embeds = embeds.insertAxes(.d, .{.rep});
        const up_shape = embeds.shape().setDim(.rep, upsample_factor);
        embeds = embeds.broad(up_shape);
        embeds = embeds.merge(.{ .seq = .{ .seq, .rep } });

        // Step 3: LFM2 backbone (prefill).
        const actual_seq_len = Tensor.scalar(@as(u32, 0), .u32);
        const tokens_position_offset = Tensor.scalar(@as(u32, 0), .u32).insertAxes(.last, .{.batch});
        const hidden, const new_cache = self.lfm_backbone.forward(
            embeds,
            tokens_position_offset,
            actual_seq_len,
            cache,
            attention_metadata,
            attention_parameters,
            .{ .is_prefill = true },
        );

        // Step 4: Linear projection → (batch, seq, out=1282)
        const spectral = hidden.dot(self.lin_weight, .d)
            .add(self.lin_bias.broad(.init(.{ .batch = hidden.dim(.batch), .seq = hidden.dim(.seq), .out = 1282 }, .f32)));

        // Step 5: Polar reconstruction + IRFFT + windowing.
        const log_mag = spectral.slice1d(.out, .{ .end = n_fft_half });
        const angle_t = spectral.slice1d(.out, .{ .start = n_fft_half });

        const mag = log_mag.exp();
        const real_half = mag.mul(angle_t.cos());
        const imag_half = mag.mul(angle_t.sin());
        const half_complex = Tensor.complex(real_half, imag_half);

        // IRFFT: 641 complex bins → 1280 real samples.
        const time_real = half_complex.fft(.{ .kind = .IRFFT, .length = &.{@as(i64, n_fft)} });

        // Apply Hann window.
        const windowed = time_real.mul(self.istft_window.broad(
            .init(.{ .batch = time_real.dim(.batch), .seq = time_real.dim(.seq), .out = n_fft }, .f32),
        ));

        return .{ windowed, new_cache };
    }

    pub fn deinit(self: Detokenizer, allocator: std.mem.Allocator) void {
        self.lfm_backbone.deinit(allocator);
    }
};

/// Host-side overlap-add: windowed frames → waveform.
/// frames_data: flat f32 of shape (num_frames, n_fft=1280), already windowed on device.
/// hann_window: the ISTFT Hann window (1280 samples), needed for COLA normalization.
/// Returns allocated f32 samples at 24kHz.
pub fn overlapAddHost(allocator: std.mem.Allocator, frames_data: []const f32, num_frames: usize, hann_window: []const f32) ![]f32 {
    const pad: usize = (n_fft - hop_length) / 2; // 480
    const output_len = (num_frames - 1) * hop_length + n_fft;

    const output = try allocator.alloc(f32, output_len);
    @memset(output, 0);
    const window_sum = try allocator.alloc(f32, output_len);
    defer allocator.free(window_sum);
    @memset(window_sum, 0);

    for (0..num_frames) |i| {
        const frame = frames_data[i * n_fft ..][0..n_fft];
        const offset = i * hop_length;
        for (0..n_fft) |j| {
            output[offset + j] += frame[j];
            window_sum[offset + j] += hann_window[j] * hann_window[j];
        }
    }

    // COLA normalization.
    for (0..output_len) |i| {
        if (window_sum[i] > 1e-11) {
            output[i] /= window_sum[i];
        }
    }

    // Trim padding.
    if (output_len <= 2 * pad) {
        allocator.free(output);
        return try allocator.alloc(f32, 0);
    }
    const trimmed_len = output_len - 2 * pad;
    const trimmed = try allocator.alloc(f32, trimmed_len);
    @memcpy(trimmed, output[pad..][0..trimmed_len]);
    allocator.free(output);
    return trimmed;
}
