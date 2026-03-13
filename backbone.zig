/// LFM2 backbone model — adapted from examples/lfm/model.zig.
///
/// Key differences from text-only LFM:
/// - `forward()` takes pre-computed embeddings (not token IDs)
/// - Returns hidden states (not sampled tokens) — caller decides text vs audio head
/// - Parameterized for reuse: main backbone (hidden=2048) and detokenizer backbone (hidden=512)
///
/// Weight prefix: `lfm.` in safetensors.

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;
const Tensor = zml.Tensor;
const Shape = zml.Shape;
const attention = zml.attention.attention;

const cfg = @import("config.zig");
const layers = @import("layers.zig");

// Re-export primitive types used by other modules that import backbone.
pub const Linear = layers.Linear;
pub const Mlp = layers.Mlp;
pub const RmsNorm = layers.RmsNorm;
pub const TokenEmbedding = layers.TokenEmbedding;
pub const AudioEmbedding = layers.AudioEmbedding;
pub const LmHead = layers.LmHead;
pub const initLinear = layers.initLinear;
pub const initLinearWithBias = layers.initLinearWithBias;

const log = std.log.scoped(.lfm_audio);

pub const Backbone = struct {
    layers_: []DecoderLayer,
    embedding_norm: RmsNorm,
    num_attention_layers: usize,
    num_conv_layers: usize,

    pub fn init(allocator: std.mem.Allocator, store: zml.io.TensorStore.View, config: cfg.LfmConfig) Backbone {
        stdx.debug.assert(config.layer_types.len == config.num_hidden_layers, "Expected layer_types len {} to match num_hidden_layers {}", .{ config.layer_types.len, config.num_hidden_layers });

        const decoder_layers = allocator.alloc(DecoderLayer, config.num_hidden_layers) catch unreachable;
        var num_attention_layers: usize = 0;
        var num_conv_layers: usize = 0;
        for (decoder_layers, 0..) |*layer, i| {
            const layer_store = store.withPrefix("layers").withLayer(i);
            const kind = DecoderLayer.parseOperatorKind(config.layer_types[i]);
            switch (kind) {
                .conv => num_conv_layers += 1,
                .full_attention, .sliding_attention => num_attention_layers += 1,
            }
            layer.* = DecoderLayer.init(config, layer_store, kind);
        }

        return .{
            .layers_ = decoder_layers,
            .embedding_norm = RmsNorm.init(store.withPrefix("embedding_norm"), config.norm_eps, .d),
            .num_attention_layers = num_attention_layers,
            .num_conv_layers = num_conv_layers,
        };
    }

    /// Forward pass: takes pre-computed embeddings and returns hidden states.
    /// The caller is responsible for embedding lookup (text, audio, or conformer output).
    pub fn forward(
        self: Backbone,
        embeds: Tensor,
        tokens_position_offset: Tensor,
        actual_seq_len: Tensor,
        cache_: Cache,
        attention_metadata: attention.Metadata,
        attention_parameters: attention.Parameters,
        conv_parameters: ConvParameters,
    ) struct { Tensor, Cache } {
        stdx.debug.assert(embeds.shape().hasTags(.{ .batch, .seq, .d }), "Embeds should have tags {{.batch, .seq, .d}}, got {f}", .{embeds.shape()});

        var hidden = embeds;
        var cache = cache_;
        var conv_cache_index = Tensor.scalar(@as(u32, 0), .u32);
        var kv_cache_index = Tensor.scalar(@as(u32, 0), .u32);
        for (self.layers_) |layer| {
            hidden, cache, conv_cache_index, kv_cache_index = layer.forward(hidden, tokens_position_offset, actual_seq_len, cache, conv_cache_index, kv_cache_index, attention_metadata, attention_parameters, conv_parameters);
        }

        // Apply final embedding norm.
        hidden = self.embedding_norm.forward(hidden);

        return .{ hidden, cache.reuseBuffer(cache_) };
    }

    pub fn deinit(self: Backbone, allocator: std.mem.Allocator) void {
        allocator.free(self.layers_);
    }
};

pub const OperatorKind = enum { conv, full_attention, sliding_attention };
const Operator = union(enum) {
    conv: ShortConv,
    self_attn: Attention,
};

pub const DecoderLayer = struct {
    operator: Operator,
    operator_norm: RmsNorm,
    ffn_norm: RmsNorm,
    feed_forward: Mlp,

    pub fn parseOperatorKind(layer_type: []const u8) OperatorKind {
        return std.meta.stringToEnum(OperatorKind, layer_type) orelse {
            stdx.debug.assert(false, "Unsupported layer type {s}", .{layer_type});
            unreachable;
        };
    }

    pub fn init(config: cfg.LfmConfig, store: zml.io.TensorStore.View, kind: OperatorKind) DecoderLayer {
        const operator_norm = RmsNorm.init(store.withPrefix("operator_norm"), config.norm_eps, .d);
        const ffn_norm = RmsNorm.init(store.withPrefix("ffn_norm"), config.norm_eps, .d);
        const feed_forward = Mlp.init(store.withPrefix("feed_forward"));
        const operator: Operator = switch (kind) {
            .conv => .{ .conv = ShortConv.init(config, store.withPrefix("conv")) },
            .full_attention, .sliding_attention => .{ .self_attn = Attention.init(config, store.withPrefix("self_attn"), kind) },
        };

        return .{
            .operator = operator,
            .operator_norm = operator_norm,
            .ffn_norm = ffn_norm,
            .feed_forward = feed_forward,
        };
    }

    pub fn forward(
        self: DecoderLayer,
        input: Tensor,
        tokens_position_offset: Tensor,
        actual_seq_len: Tensor,
        cache_: Cache,
        conv_cache_index_: Tensor,
        kv_cache_index_: Tensor,
        attention_metadata: attention.Metadata,
        attention_parameters: attention.Parameters,
        conv_parameters: ConvParameters,
    ) struct { Tensor, Cache, Tensor, Tensor } {
        var cache = cache_;
        var conv_cache_index = conv_cache_index_;
        var kv_cache_index = kv_cache_index_;
        const residual = switch (self.operator) {
            .conv => |operator| b: {
                const res, const updated_conv_cache = operator.forward(
                    self.operator_norm.forward(input),
                    tokens_position_offset,
                    actual_seq_len,
                    cache.conv,
                    conv_cache_index,
                    conv_parameters,
                );
                cache.conv = updated_conv_cache;
                conv_cache_index = conv_cache_index.add(Tensor.scalar(@as(u32, 1), .u32));
                break :b res;
            },
            .self_attn => |operator| b: {
                const res, const updated_kv_cache = operator.forward(
                    self.operator_norm.forward(input),
                    tokens_position_offset,
                    cache.kv,
                    kv_cache_index,
                    attention_metadata,
                    attention_parameters,
                );
                cache.kv = updated_kv_cache;
                kv_cache_index = kv_cache_index.add(Tensor.scalar(@as(u32, 1), .u32));
                break :b res;
            },
        };
        const x = input.add(residual);
        return .{
            x.add(self.feed_forward.forward(self.ffn_norm.forward(x))).reuseBuffer(input),
            cache.reuseBuffer(cache_),
            conv_cache_index.reuseBuffer(conv_cache_index_),
            kv_cache_index.reuseBuffer(kv_cache_index_),
        };
    }
};

pub const ConvParameters = struct { is_prefill: bool };

pub const ShortConv = struct {
    in_proj: Linear,
    out_proj: Linear,
    kernel: zml.Tensor,
    config: cfg.LfmConfig,

    pub fn init(config: cfg.LfmConfig, store: zml.io.TensorStore.View) ShortConv {
        stdx.debug.assert(!config.conv_bias, "conv_bias is not supported.", .{});
        return ShortConv{
            .in_proj = layers.initLinear(store.withPrefix("in_proj"), .d),
            .out_proj = layers.initLinear(store.withPrefix("out_proj"), .d),
            .kernel = store.createTensor("conv.weight", .{ .out, .in, .kernel_size }, null),
            .config = config,
        };
    }

    pub fn forward(
        self: ShortConv,
        input: Tensor,
        tokens_position_offset: Tensor,
        actual_seq_len: Tensor,
        cache_: ConvCache,
        cache_index: Tensor,
        parameters: ConvParameters,
    ) struct { Tensor, ConvCache } {
        var cache = cache_;
        const BCx = self.in_proj.forward(input);

        const B, const C, const x = BCx.chunkExact(.d, 3);
        const Bx = B.mul(x);

        const conv_out = if (parameters.is_prefill) b: {
            const actual_seq_len_i32 = actual_seq_len.convert(.i32);
            const start = actual_seq_len_i32.sub(Tensor.scalar(@as(i32, @intCast(self.config.conv_L_cache)), .i32)).maximum(Tensor.scalar(@as(i32, 0), .i32));
            const cache_seq_indices = lkp: {
                const n = actual_seq_len_i32.sub(start);
                const left_pad = Tensor.scalar(@as(i32, @intCast(self.config.conv_L_cache)), .i32).sub(n);
                const sh = tokens_position_offset.shape().insert(.last, .{ .seq = self.config.conv_L_cache });
                break :lkp Tensor.iota(sh, .seq).convert(.u32).add(left_pad.convert(.u32).broad(sh)).broad(sh);
            };
            const scatter_data = Bx.dynamicSlice(.{ .seq = @as(Tensor.DynSlice, .{ .start = start.convert(.u32), .len = @intCast(self.config.conv_L_cache) }) });
            cache.state = cache.state.scatterSlices(
                .{ .layer = cache_index, .seq = cache_seq_indices },
                scatter_data,
                .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
            ).reuseBuffer(cache.state);
            const padding = self.config.conv_L_cache - 1;
            const conv_result = Tensor.conv1d(Bx, self.kernel, .{
                .padding = &.{ padding, 0 },
                .input_batch_dimension = Bx.axis(.batch),
                .input_feature_dimension = B.axis(.d),
                .input_spatial_dimensions = B.axis(.seq),
                .kernel_output_feature_dimension = self.kernel.axis(.out),
                .kernel_input_feature_dimension = self.kernel.axis(.in),
                .kernel_spatial_dimensions = self.kernel.axis(.kernel_size),
                .output_batch_dimension = Bx.axis(.batch),
                .output_feature_dimension = Bx.axis(.d),
                .output_spatial_dimensions = Bx.axis(.seq),
                .feature_group_count = Bx.dim(.d),
            });
            break :b conv_result.slice1d(.seq, .{ .end = Bx.dim(.seq) });
        } else b: {
            cache.state = cache.state.rollRight1d(.seq, -1)
                .scatterSlices(
                    .{ .layer = cache_index, .seq = tokens_position_offset.convert(.u32).clamp(.scalar(@as(u32, @intCast(0)), .u32), .scalar(self.config.conv_L_cache - 1, .u32)) },
                    Bx,
                    .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
                ).reuseBuffer(cache.state);
            const kernel = self.kernel.squeeze(.in).rename(.{ .out = .d, .kernel_size = .seq });
            const sh = kernel.shape().insert(.last, .{ .batch = tokens_position_offset.dim(.batch) });

            break :b cache.state.dynamicSlice(.{ .layer = Tensor.DynSlice{ .start = cache_index, .len = 1 } }).squeeze(.layer)
                .mul(kernel.broad(sh).transpose(.{ .batch, .seq, .d }))
                .sum(.seq);
        };

        const y = C.mul(conv_out);

        const output = self.out_proj.forward(y);
        return .{ output.reuseBuffer(input), cache.reuseBuffer(cache_) };
    }
};

pub const Attention = struct {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    q_layernorm: RmsNorm,
    k_layernorm: RmsNorm,

    head_dim: usize,
    num_key_value_groups: usize,
    rope_opts: zml.nn.RopeOpts,
    sliding_window: ?u32,

    pub fn init(config: cfg.LfmConfig, store: zml.io.TensorStore.View, kind: OperatorKind) Attention {
        const head_dim = config.hidden_size / config.num_attention_heads;
        const num_key_value_groups = config.num_attention_heads / config.num_key_value_heads;

        return .{
            .q_proj = layers.initLinear(store.withPrefix("q_proj"), .d),
            .k_proj = layers.initLinear(store.withPrefix("k_proj"), .d),
            .v_proj = layers.initLinear(store.withPrefix("v_proj"), .d),
            .out_proj = layers.initLinear(store.withPrefix("out_proj"), .d),
            .q_layernorm = RmsNorm.init(store.withPrefix("q_layernorm"), config.norm_eps, .hd),
            .k_layernorm = RmsNorm.init(store.withPrefix("k_layernorm"), config.norm_eps, .hd),
            .head_dim = head_dim,
            .num_key_value_groups = num_key_value_groups,
            .rope_opts = .{
                .layout = .sequential,
                .scaling = .{ .default = .{ .rope_theta = config.rope_theta } },
            },
            .sliding_window = if (kind == .sliding_attention) config.sliding_window else null,
        };
    }

    pub fn forward(
        self: Attention,
        x: Tensor,
        tokens_position_offset: Tensor,
        kv_cache: KvCache,
        cache_index: Tensor,
        attention_metadata: attention.Metadata,
        attention_parameters: attention.Parameters,
    ) struct { Tensor, KvCache } {
        var q = self.q_proj.forward(x).splitAxis(-1, .{ .h = .auto, .hd = self.head_dim });
        var k = self.k_proj.forward(x).splitAxis(-1, .{ .h = .auto, .hd = self.head_dim });
        var v = self.v_proj.forward(x).splitAxis(-1, .{ .h = .auto, .hd = self.head_dim });

        q = self.q_layernorm.forward(q);
        k = self.k_layernorm.forward(k);

        const token_positions = b: {
            const sh = tokens_position_offset.shape().insert(.last, .{ .seq = x.dim(.seq) });
            break :b Tensor.iota(sh, .seq).convert(.u32).add(tokens_position_offset.broad(sh));
        };

        q = zml.nn.rope(q, token_positions, self.rope_opts);
        k = zml.nn.rope(k, token_positions, self.rope_opts);

        q = q.rename(.{ .seq = .q });
        k = k.rename(.{ .seq = .k });
        v = v.rename(.{ .seq = .k });

        const new_kv_cache = kv_cache.update(k, v, tokens_position_offset, cache_index);
        k = new_kv_cache.keys(cache_index);
        v = new_kv_cache.values(cache_index);

        stdx.debug.assert(q.dim(.batch) == 1, "LFM attention currently expects batch size 1 for flash attention backend, got {}", .{q.dim(.batch)});
        const attn = switch (attention_parameters) {
            .vanilla => b: {
                const seq_len = k.dim(.k);
                var attn_mask = zml.nn.causalAttnMask(
                    .{ .q = seq_len, .k = seq_len },
                    q.dtype(),
                    self.sliding_window,
                );
                attn_mask = attn_mask.gatherSlices(
                    zml.Shape.init(.{ .q = q.dim(.q) }, attn_mask.dtype()),
                    tokens_position_offset.reshape(.{ .coord = 1 }),
                    .{},
                );
                break :b zml.nn.sdpa(q, k, v, .{ .attn_mask = attn_mask, .allow_cudnn = true })
                    .merge(.{ .d = .{ .h, .hd } });
            },
            else => attention.attention(
                q.squeeze(.batch),
                k.squeeze(.batch),
                v.squeeze(.batch),
                tokens_position_offset.squeeze(.batch),
                attention_metadata,
                attention_parameters,
            ).merge(.{ .d = .{ .h, .hd } }).rename(.{ .q = .seq }).insertAxes(.seq, .{.batch}),
        };

        return .{ self.out_proj.forward(attn).reuseBuffer(x), new_kv_cache.reuseBuffer(kv_cache) };
    }
};

pub const Cache = struct {
    conv: ConvCache,
    kv: KvCache,

    pub fn initBuffers(self: Cache, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, sharding: zml.sharding.Sharding) !zml.Bufferized(Cache) {
        return .{
            .conv = try self.conv.initBuffers(allocator, io, platform, sharding),
            .kv = try self.kv.initBuffers(io, platform, sharding),
        };
    }

    pub fn deinitBuffers(self: *zml.Bufferized(Cache)) void {
        ConvCache.deinitBuffers(&self.conv);
        KvCache.deinitBuffers(&self.kv);
    }

    pub fn reuseBuffer(self: Cache, other: Cache) Cache {
        return .{
            .conv = self.conv.reuseBuffer(other.conv),
            .kv = self.kv.reuseBuffer(other.kv),
        };
    }
};

pub const ConvCache = struct {
    state: Tensor,

    pub fn init(shape: zml.Shape) ConvCache {
        return .{ .state = .fromShape(shape) };
    }

    pub fn initBuffers(self: ConvCache, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, sharding: zml.sharding.Sharding) !zml.Bufferized(ConvCache) {
        const sh = self.state.shape();
        const host = try allocator.alloc(u8, sh.byteSize());
        defer allocator.free(host);
        @memset(host, 0);
        return .{ .state = try zml.Buffer.fromBytes(io, platform, sh, sharding, host) };
    }

    pub fn deinitBuffers(self: *zml.Bufferized(ConvCache)) void {
        self.state.deinit();
    }

    pub fn reuseBuffer(self: ConvCache, other: ConvCache) ConvCache {
        return .{ .state = self.state.reuseBuffer(other.state) };
    }
};

pub const KvCache = struct {
    k: Tensor,
    v: Tensor,

    pub fn init(kv_shape: zml.Shape) KvCache {
        return .{
            .k = .fromShape(kv_shape),
            .v = .fromShape(kv_shape),
        };
    }

    pub fn initBuffers(self: KvCache, io: std.Io, platform: *const zml.Platform, sharding: zml.sharding.Sharding) !zml.Bufferized(KvCache) {
        return .{
            .k = try zml.Buffer.uninitialized(io, platform, self.k.shape(), sharding, .{}),
            .v = try zml.Buffer.uninitialized(io, platform, self.v.shape(), sharding, .{}),
        };
    }

    pub fn deinitBuffers(self: *zml.Bufferized(KvCache)) void {
        self.k.deinit();
        self.v.deinit();
    }

    pub fn reuseBuffer(self: KvCache, other: KvCache) KvCache {
        return .{
            .k = self.k.reuseBuffer(other.k),
            .v = self.v.reuseBuffer(other.v),
        };
    }

    pub fn keys(self: KvCache, cache_index: Tensor) Tensor {
        return self.k.dynamicSlice(.{ .layer = Tensor.DynSlice{ .start = cache_index, .len = 1 } }).squeeze(.layer);
    }

    pub fn values(self: KvCache, cache_index: Tensor) Tensor {
        return self.v.dynamicSlice(.{ .layer = Tensor.DynSlice{ .start = cache_index, .len = 1 } }).squeeze(.layer);
    }

    pub fn update(self: KvCache, new_k: Tensor, new_v: Tensor, token_position: Tensor, cache_index: Tensor) KvCache {
        const k_shape = self.k.shape().drop(.layer);
        const layer = cache_index.broad(token_position.shape());

        return .{
            .k = self.k.scatterSlices(
                .{ .layer = layer, .k = token_position },
                new_k.transpose(k_shape),
                .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
            ).reuseBuffer(self.k),
            .v = self.v.scatterSlices(
                .{ .layer = layer, .k = token_position },
                new_v.transpose(k_shape),
                .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
            ).reuseBuffer(self.v),
        };
    }
};

// --- Buffer management helpers ---

pub fn replaceBuffer(dst: *zml.Buffer, src: *zml.Buffer) void {
    if (!sameBufferHandle(dst.*, src.*)) {
        dst.deinit();
    }
    dst.* = src.*;
}

pub fn replaceCacheBuffers(dst: *zml.Bufferized(Cache), src: *zml.Bufferized(Cache)) void {
    replaceBuffer(&dst.conv.state, &src.conv.state);
    replaceBuffer(&dst.kv.k, &src.kv.k);
    replaceBuffer(&dst.kv.v, &src.kv.v);
}

fn sameBufferHandle(a: zml.Buffer, b: zml.Buffer) bool {
    if (a._shards.len != b._shards.len) return false;
    for (a._shards.constSlice(), b._shards.constSlice()) |a_shard, b_shard| {
        if (a_shard != b_shard) return false;
    }
    return true;
}
