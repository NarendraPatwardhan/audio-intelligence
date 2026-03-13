/// Depthformer — 6-layer transformer for generating 8 audio codebooks per timestep.
///
/// Architecture:
///   backbone hidden (2048) → depth_linear (2048 → 1024×8) → 8 sequential codebook steps
///   Each step: input + sum of prior codebook embeddings → 6 transformer layers (with KV cache) → logits (2049)
///
/// Weight prefixes:
///   depth_linear.*              — Linear(2048, 8192)
///   depth_embeddings.{0-7}.*    — SharedEmbedding per codebook
///   depthformer.layers.{0-5}.*  — Transformer layers
///
/// The depthformer does NOT use KV cache across timesteps — each 8-step
/// codebook sequence is processed independently. However, within a single
/// timestep, KV cache accumulates across the 8 codebook steps so that
/// each codebook can attend to previous codebooks' representations.

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;
const Tensor = zml.Tensor;
const Shape = zml.Shape;

const cfg = @import("config.zig");
const layers = @import("layers.zig");

const num_layers = 6;

pub const Depthformer = struct {
    depth_linear: layers.Linear,
    depth_embeddings: []SharedEmbedding,
    layers_: []DepthformerLayer,
    codebooks: u32,
    dim: u32,

    pub fn init(allocator: std.mem.Allocator, store: zml.io.TensorStore.View, config: cfg.AudioConfig) Depthformer {
        const df = config.depthformer;

        const df_layers = allocator.alloc(DepthformerLayer, df.layers) catch unreachable;
        for (df_layers, 0..) |*layer, i| {
            layer.* = DepthformerLayer.init(store.withPrefix("depthformer").withPrefix("layers").withLayer(i), df.dim, config.lfm.norm_eps);
        }

        const depth_embeddings = allocator.alloc(SharedEmbedding, 8) catch unreachable;
        for (depth_embeddings, 0..) |*emb, i| {
            emb.* = SharedEmbedding.init(store.withPrefix("depth_embeddings").withLayer(i), config.lfm.norm_eps);
        }

        return .{
            .depth_linear = layers.Linear.init(
                store.createTensor("depth_linear.weight", .{ .out, .d }, null),
                store.createTensor("depth_linear.bias", .{.out}, null),
                .d,
            ),
            .depth_embeddings = depth_embeddings,
            .layers_ = df_layers,
            .codebooks = config.codebooks,
            .dim = df.dim,
        };
    }

    /// Generate 8 codebook codes from backbone hidden state.
    /// hidden: shape {.batch, .seq=1, .d=2048} — the last hidden state from backbone for current position.
    /// rng: random number generator for sampling.
    /// Returns: (codes shape {.batch, .codebook=8}, updated rng).
    pub fn forward(self: Depthformer, hidden: Tensor, rng: Tensor.Rng) struct { Tensor, Tensor.Rng } {
        stdx.debug.assert(self.layers_.len == num_layers, "Expected {} depthformer layers, got {}", .{ num_layers, self.layers_.len });

        // Squeeze seq dim: (batch, seq=1, d) → (batch, d)
        const h = hidden.squeeze(.seq);
        // Project backbone hidden to 8 depthformer inputs: (batch, 8192) → (batch, 8, 1024)
        const projected = self.depth_linear.forward(h)
            .splitAxis(-1, .{ .codebook = self.codebooks, .df = self.dim });

        var current_rng = rng;
        var codes: [8]Tensor = undefined;

        // KV caches per layer — null initially, grow across codebook steps.
        var layer_k_caches: [num_layers]?Tensor = .{null} ** num_layers;
        var layer_v_caches: [num_layers]?Tensor = .{null} ** num_layers;

        inline for (0..8) |k| {
            // Get the k-th codebook's input slice.
            var input = projected.slice1d(.codebook, .{ .start = k, .end = k + 1 }).squeeze(.codebook);

            // Add embeddings from previously generated codebooks.
            inline for (0..k) |prev| {
                const prev_emb = self.depth_embeddings[prev].embed(codes[prev]);
                input = input.add(prev_emb);
            }

            // Run through depthformer layers with KV cache accumulation.
            var x = input;
            inline for (0..num_layers) |l| {
                x, layer_k_caches[l], layer_v_caches[l] =
                    self.layers_[l].forwardCached(x, layer_k_caches[l], layer_v_caches[l], k);
            }

            // Sample from logits with temperature and top-k.
            const logits = self.depth_embeddings[k].toLogits(x);
            codes[k], current_rng = zml.nn.sampleTokens(logits, .{ .topk = 64, .temperature = 0.8 }, current_rng);
        }

        // Stack codes into (batch, codebook=8).
        var expanded: [8]Tensor = undefined;
        inline for (0..8) |k| {
            expanded[k] = codes[k].insertAxes(.last, .{.codebook});
        }
        const result = Tensor.concatenate(&expanded, .codebook);

        return .{ result, current_rng };
    }

    pub fn deinit(self: Depthformer, allocator: std.mem.Allocator) void {
        allocator.free(self.layers_);
        allocator.free(self.depth_embeddings);
    }
};

/// Per-codebook shared embedding with norm and logit projection.
const SharedEmbedding = struct {
    embedding_weight: Tensor,
    embedding_norm: layers.RmsNorm,
    to_logits_weight: Tensor,

    pub fn init(store: zml.io.TensorStore.View, norm_eps: f32) SharedEmbedding {
        return .{
            .embedding_weight = store.createTensor("embedding.weight", .{ .voc, .df }, null),
            .embedding_norm = layers.RmsNorm.init(store.withPrefix("embedding_norm"), norm_eps, .df),
            .to_logits_weight = store.createTensor("to_logits.weight", .{ .voc, .df }, null),
        };
    }

    /// Embed a code into depthformer space (raw lookup, no norm).
    pub fn embed(self: SharedEmbedding, code: Tensor) Tensor {
        return self.embedding_weight.gather(.{ .voc = code }, .{});
    }

    /// Project hidden state to codebook logits (norm applied before projection).
    pub fn toLogits(self: SharedEmbedding, hidden: Tensor) Tensor {
        const normed = self.embedding_norm.forward(hidden);
        return self.to_logits_weight.dot(normed, .df);
    }
};

/// Single depthformer transformer layer.
const DepthformerLayer = struct {
    // Attention
    qkv_proj: layers.Linear,
    out_proj: layers.Linear,
    q_layernorm: layers.RmsNorm,
    k_layernorm: layers.RmsNorm,
    operator_norm: layers.RmsNorm,

    // FFN
    feed_forward: layers.Mlp,
    ffn_norm: layers.RmsNorm,

    // Config
    head_dim: i64,
    num_heads: i64,
    num_kv_heads: i64,
    rope_opts: zml.nn.RopeOpts,

    pub fn init(store: zml.io.TensorStore.View, dim: u32, norm_eps: f32) DepthformerLayer {
        const head_dim: i64 = 32;
        const num_kv_heads: i64 = 8;

        return .{
            .qkv_proj = layers.Linear.init(
                store.createTensor("operator.qkv_proj.weight", .{ .out, .df }, null),
                null,
                .df,
            ),
            .out_proj = layers.Linear.init(
                store.createTensor("operator.out_proj.weight", .{ .out, .df }, null),
                null,
                .df,
            ),
            .q_layernorm = layers.RmsNorm.init(store.withPrefix("operator").withPrefix("bounded_attention").withPrefix("q_layernorm"), norm_eps, .hd),
            .k_layernorm = layers.RmsNorm.init(store.withPrefix("operator").withPrefix("bounded_attention").withPrefix("k_layernorm"), norm_eps, .hd),
            .operator_norm = layers.RmsNorm.init(store.withPrefix("operator_norm"), norm_eps, .df),
            .feed_forward = layers.Mlp.initWithTag(store.withPrefix("feed_forward"), .df),
            .ffn_norm = layers.RmsNorm.init(store.withPrefix("ffn_norm"), norm_eps, .df),
            .head_dim = head_dim,
            .num_heads = @divExact(@as(i64, dim), head_dim),
            .num_kv_heads = num_kv_heads,
            .rope_opts = .{ .scaling = .{ .default = .{ .rope_theta = 1_000_000.0 } } },
        };
    }

    /// Forward pass with KV cache accumulation across codebook steps.
    pub fn forwardCached(
        self: DepthformerLayer,
        input: Tensor,
        prev_k: ?Tensor,
        prev_v: ?Tensor,
        comptime codebook_pos: u32,
    ) struct { Tensor, Tensor, Tensor } {
        // Self-attention with pre-norm.
        const normed = self.operator_norm.forward(input);

        // Fused QKV projection, then split.
        const qkv = self.qkv_proj.forward(normed);
        const q_size = self.num_heads * self.head_dim;

        // Split QKV: Q(1024) + K(256) + V(256) = 1536
        var q = qkv.slice1d(.df, .{ .end = q_size }).splitAxis(.df, .{ .h = .auto, .hd = self.head_dim });
        var k_new = qkv.slice1d(.df, .{ .start = q_size, .end = q_size + self.num_kv_heads * self.head_dim })
            .splitAxis(.df, .{ .h = .auto, .hd = self.head_dim });
        var v_new = qkv.slice1d(.df, .{ .start = q_size + self.num_kv_heads * self.head_dim })
            .splitAxis(.df, .{ .h = .auto, .hd = self.head_dim });

        q = self.q_layernorm.forward(q);
        k_new = self.k_layernorm.forward(k_new);

        // Apply RoPE at codebook position.
        const pos = Tensor.scalar(@as(u32, codebook_pos), .u32);
        q = zml.nn.rope(q, pos, self.rope_opts);
        k_new = zml.nn.rope(k_new, pos, self.rope_opts);

        // Add seq dims for SDPA.
        q = q.insertAxes(.last, .{.q});
        k_new = k_new.insertAxes(.last, .{.k});
        v_new = v_new.insertAxes(.last, .{.k});

        // Concatenate with previous K/V from earlier codebook steps.
        const full_k = if (prev_k) |pk| Tensor.concatenate(&.{ pk, k_new }, .k) else k_new;
        const full_v = if (prev_v) |pv| Tensor.concatenate(&.{ pv, v_new }, .k) else v_new;

        // Scaled dot-product attention.
        const attn = zml.nn.sdpa(q, full_k, full_v, .{}).squeeze(.q).merge(.{ .df = .{ .h, .hd } });

        const attn_out = self.out_proj.forward(attn);
        const x = input.add(attn_out);

        // FFN
        const result = x.add(self.feed_forward.forward(self.ffn_norm.forward(x)));
        return .{ result, full_k, full_v };
    }
};
