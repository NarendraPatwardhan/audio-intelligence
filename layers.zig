/// Shared primitive layers used across the LFM2.5-Audio model.
///
/// These building blocks are imported by backbone.zig (main LFM2 transformer),
/// conformer.zig (STT encoder), depthformer.zig (codebook generation), and
/// detokenizer.zig (codes → waveform).
///
/// Each type here is a thin wrapper around a weight tensor and a forward() method.

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;
const Tensor = zml.Tensor;
const Shape = zml.Shape;

const cfg = @import("config.zig");

// --- Weight initialization helpers ---

/// Initialize a Linear layer from a tensor store (no bias).
pub fn initLinear(store: zml.io.TensorStore.View, tag: anytype) Linear {
    return .init(store.createTensor("weight", .{ .out, tag }, null), null, tag);
}

/// Initialize a Linear layer from a tensor store (with bias).
pub fn initLinearWithBias(store: zml.io.TensorStore.View, tag: anytype) Linear {
    return .init(
        store.createTensor("weight", .{ .out, tag }, null),
        store.createTensor("bias", .{.out}, null),
        tag,
    );
}

// --- Primitive layer types ---

/// Dense linear projection: y = x @ W^T + b.
/// Contracts over `in_tag` dimension and produces `out_tag`.
pub const Linear = struct {
    weight: Tensor,
    bias: ?Tensor = null,
    in_tag: Shape.Tag,
    out_tag: Shape.Tag,

    pub fn init(weight: Tensor, bias: ?Tensor, tag: anytype) Linear {
        stdx.debug.guard(weight.shape().hasTag(tag) != null, @src());
        const axis = weight.shape().axis(tag);
        const out_tag = weight.shape().tag(1 - axis);
        return .{
            .weight = weight,
            .bias = bias,
            .in_tag = zml.Shape.toTag(tag),
            .out_tag = out_tag,
        };
    }

    pub fn forward(self: Linear, x: Tensor) Tensor {
        var y = x.dot(self.weight, self.in_tag).renameTag(self.out_tag, self.in_tag);
        return if (self.bias) |bias| y.add(bias.renameTag(self.out_tag, self.in_tag).broad(y.shape())).reuseBuffer(x) else y;
    }
};

/// SwiGLU MLP: w2(silu(w1(x)) * w3(x)).
pub const Mlp = struct {
    w1: Linear,
    w2: Linear,
    w3: Linear,

    pub fn init(store: zml.io.TensorStore.View) Mlp {
        return initWithTag(store, .d);
    }

    pub fn initWithTag(store: zml.io.TensorStore.View, tag: anytype) Mlp {
        return .{
            .w1 = initLinear(store.withPrefix("w1"), tag),
            .w2 = initLinear(store.withPrefix("w2"), tag),
            .w3 = initLinear(store.withPrefix("w3"), tag),
        };
    }

    pub fn forward(self: Mlp, x: Tensor) Tensor {
        return self.w2.forward(self.w1.forward(x).silu().mul(self.w3.forward(x))).reuseBuffer(x);
    }
};

/// Root mean square normalization with learnable scale.
pub const RmsNorm = struct {
    weight: Tensor,
    eps: f32,
    tag: Shape.Tag,

    pub fn init(store: zml.io.TensorStore.View, eps: f32, tag: anytype) RmsNorm {
        return .{ .weight = store.createTensor("weight", .{tag}, null), .eps = eps, .tag = zml.Shape.toTag(tag) };
    }

    pub fn forward(self: RmsNorm, input: Tensor) Tensor {
        const normalized = zml.nn.rmsNorm(input, self.tag, self.eps);
        return normalized.mul(self.weight.broad(input.shape())).reuseBuffer(input);
    }
};

/// Token embedding lookup table.
pub const TokenEmbedding = struct {
    weight: Tensor,

    pub fn init(store: zml.io.TensorStore.View) TokenEmbedding {
        return .{ .weight = store.createTensor("weight", .{ .voc, .d }, null) };
    }

    pub fn forward(self: TokenEmbedding, tokens: Tensor) Tensor {
        stdx.debug.assert(tokens.dtype().isInteger(), "TokenEmbedding expects an integer input, received: {f}", .{tokens});
        return self.weight.gather(.{ .voc = tokens }, .{});
    }

    /// Reverse embedding: project hidden states back to vocabulary logits.
    pub fn unembed(self: TokenEmbedding, embeds: Tensor) Tensor {
        return self.weight.dot(embeds, .d);
    }
};

/// Audio codebook embedding — sums embeddings across 8 codebooks.
/// Weight shape: (16392, 2048) where 16392 = 2049 * 8.
/// Each codebook k has codes offset by k * 2049.
pub const AudioEmbedding = struct {
    embedding: TokenEmbedding,
    embedding_norm: RmsNorm,
    to_logits: Linear,
    codebooks: u32,

    pub fn init(store: zml.io.TensorStore.View, config: cfg.LfmConfig) AudioEmbedding {
        return .{
            .embedding = .init(store.withPrefix("embedding")),
            .embedding_norm = RmsNorm.init(store.withPrefix("embedding_norm"), config.norm_eps, .d),
            .to_logits = initLinear(store.withPrefix("to_logits"), .d),
            .codebooks = 8,
        };
    }

    /// Look up embeddings for 8 codebook codes, sum them.
    /// codes: Tensor with shape {.batch, .codebook=8} where values are raw codes [0..2048].
    /// Returns: Tensor with shape {.batch, .seq=1, .d=2048} (seq dim added for backbone compatibility).
    pub fn forward(self: AudioEmbedding, codes: Tensor) Tensor {
        // Add codebook offsets: code[k] += k * codebook_vocab_size
        const offsets = Tensor.iota(.init(.{ .codebook = self.codebooks }, .u32), .codebook)
            .convert(.u32)
            .mul(Tensor.scalar(cfg.SpecialTokens.codebook_vocab_size, .u32));
        const offset_codes = codes.add(offsets.broad(codes.shape()));

        // Gather embeddings for all codebooks and sum.
        const embeds = self.embedding.forward(offset_codes); // {.batch, .codebook, .d}
        const summed = embeds.sum(.codebook).squeeze(.codebook); // {.batch, .d}
        // Add seq=1 dim for backbone decode compatibility.
        return summed.insertAxes(1, .{.seq}); // {.batch, .seq=1, .d}
    }
};

/// LM head: applies embedding norm + unembeds to logits + samples.
pub const LmHead = struct {
    embedding_norm: RmsNorm,

    pub fn init(store: zml.io.TensorStore.View, config: cfg.LfmConfig) LmHead {
        return .{
            .embedding_norm = RmsNorm.init(store.withPrefix("embedding_norm"), config.norm_eps, .d),
        };
    }

    /// Apply norm, project to vocab logits, and sample.
    pub fn forward(self: LmHead, hidden: Tensor, embed_tokens: TokenEmbedding, rng: Tensor.Rng) struct { Tensor, Tensor.Rng } {
        const logits = embed_tokens.unembed(self.embedding_norm.forward(hidden));
        return zml.nn.sampleTokens(logits, .{}, rng);
    }
};
