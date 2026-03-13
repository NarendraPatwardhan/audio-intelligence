/// Conformer encoder for STT audio input processing.
///
/// Architecture:
///   Mel spectrogram (128, T) → ConvSubsampling (dw_striding, 8x) → 17 ConformerLayers → AudioAdapterMLP
///
/// ConvSubsampling (dw_striding, factor=8):
///   Conv2d(1, 256, 3, stride=2, pad=1) + ReLU
///   Conv2d(256, 256, 3, stride=2, pad=1, groups=256) + Conv2d(256, 256, 1) + ReLU
///   Conv2d(256, 256, 3, stride=2, pad=1, groups=256) + Conv2d(256, 256, 1) + ReLU
///   Linear(256*16, 512)
///
/// ConformerLayer (x17):
///   FF half-step (LayerNorm + Linear + SwiGLU + Linear, half residual)
///   Self-attention (LayerNorm + RelPosAttention)
///   Conv module (LayerNorm + pointwise_conv1 + GLU + depthwise_conv + BatchNorm + SiLU + pointwise_conv2)
///   FF half-step
///   Final LayerNorm
///
/// AudioAdapterMLP:
///   LayerNorm(512) → Linear(512, 2048) → GELU → Linear(2048, 2048)
///
/// Weight prefixes:
///   conformer.pre_encode.conv.{0,2,3,5,6}.*   — Conv2d subsampling layers
///   conformer.pre_encode.out.*                 — Linear projection
///   conformer.layers.{0-16}.*                  — ConformerLayers
///   audio_adapter.model.{0,1,3}.*              — AudioAdapterMLP

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;
const Tensor = zml.Tensor;
const Shape = zml.Shape;

const cfg = @import("config.zig");
const layers = @import("layers.zig");

/// Audio adapter MLP: connects conformer output (512) to backbone input (2048).
/// Weights: audio_adapter.model.{0=LayerNorm, 1=Linear, 3=Linear}
pub const AudioAdapterMLP = struct {
    layer_norm_weight: Tensor,
    layer_norm_bias: Tensor,
    linear1_weight: Tensor,
    linear1_bias: Tensor,
    linear2_weight: Tensor,
    linear2_bias: Tensor,

    pub fn init(store: zml.io.TensorStore.View) AudioAdapterMLP {
        const s = store.withPrefix("model");
        return .{
            // model.0 = LayerNorm(512)
            .layer_norm_weight = s.createTensor("0.weight", .{.d}, null),
            .layer_norm_bias = s.createTensor("0.bias", .{.d}, null),
            // model.1 = Linear(512, 2048)
            .linear1_weight = s.createTensor("1.weight", .{ .out, .d }, null),
            .linear1_bias = s.createTensor("1.bias", .{.out}, null),
            // model.3 = Linear(2048, 2048) (model.2 = GELU, no weights)
            .linear2_weight = s.createTensor("3.weight", .{ .out, .d }, null),
            .linear2_bias = s.createTensor("3.bias", .{.out}, null),
        };
    }

    pub fn forward(self: AudioAdapterMLP, x: Tensor) Tensor {
        // LayerNorm
        const ln: zml.nn.LayerNorm = .{ .weight = self.layer_norm_weight, .bias = self.layer_norm_bias };
        var h = ln.forward(x);
        // Linear1 + GELU
        h = h.dot(self.linear1_weight, .d);
        h = h.add(self.linear1_bias.broad(h.shape())).renameTag(.out, .d);
        h = h.gelu();
        // Linear2
        h = h.dot(self.linear2_weight, .d);
        h = h.add(self.linear2_bias.broad(h.shape())).renameTag(.out, .d);
        return h;
    }
};

/// BatchNorm for inference (eval mode only — uses stored running stats).
pub const BatchNorm = struct {
    weight: Tensor,
    bias: Tensor,
    running_mean: Tensor,
    running_var: Tensor,
    eps: f32,

    pub fn init(store: zml.io.TensorStore.View, eps: f32) BatchNorm {
        return .{
            .weight = store.createTensor("weight", .{.d}, null),
            .bias = store.createTensor("bias", .{.d}, null),
            .running_mean = store.createTensor("running_mean", .{.d}, null),
            .running_var = store.createTensor("running_var", .{.d}, null),
            .eps = eps,
        };
    }

    pub fn forward(self: BatchNorm, input: Tensor) Tensor {
        // y = (x - running_mean) / sqrt(running_var + eps) * weight + bias
        const mean = self.running_mean.broad(input.shape());
        const inv_std = self.running_var.addConstant(self.eps).rsqrt().broad(input.shape());
        const weight = self.weight.broad(input.shape());
        const bias = self.bias.broad(input.shape());
        return input.sub(mean).mul(inv_std).mul(weight).add(bias);
    }
};

/// LayerNorm with bias.
pub const LayerNormWithBias = struct {
    weight: Tensor,
    bias: Tensor,

    pub fn init(store: zml.io.TensorStore.View) LayerNormWithBias {
        return .{
            .weight = store.createTensor("weight", .{.d}, null),
            .bias = store.createTensor("bias", .{.d}, null),
        };
    }

    pub fn forward(self: LayerNormWithBias, input: Tensor) Tensor {
        const ln: zml.nn.LayerNorm = .{ .weight = self.weight, .bias = self.bias };
        return ln.forward(input);
    }
};

/// Conformer feed-forward module (half-step residual).
/// linear1: Linear(512, 2048) with bias
/// linear2: Linear(2048, 512) with bias
pub const FeedForward = struct {
    linear1: layers.Linear,
    linear2: layers.Linear,

    pub fn init(store: zml.io.TensorStore.View) FeedForward {
        return .{
            .linear1 = layers.Linear.init(
                store.createTensor("linear1.weight", .{ .out, .d }, null),
                store.createTensor("linear1.bias", .{.out}, null),
                .d,
            ),
            .linear2 = layers.Linear.init(
                store.createTensor("linear2.weight", .{ .out, .d }, null),
                store.createTensor("linear2.bias", .{.out}, null),
                .d,
            ),
        };
    }

    pub fn forward(self: FeedForward, x: Tensor) Tensor {
        var h = self.linear1.forward(x);
        h = h.silu(); // SwiGLU-style activation
        return self.linear2.forward(h);
    }
};

/// Conformer convolution module.
/// pointwise_conv1: Conv1d(512, 1024, 1) — with GLU gating → 512
/// depthwise_conv: Conv1d(512, 512, 9, groups=512, padding=4)
/// batch_norm: BatchNorm(512)
/// pointwise_conv2: Conv1d(512, 512, 1)
pub const ConvModule = struct {
    pointwise_conv1_weight: Tensor,
    pointwise_conv1_bias: Tensor,
    depthwise_conv_weight: Tensor,
    depthwise_conv_bias: Tensor,
    batch_norm: BatchNorm,
    pointwise_conv2_weight: Tensor,
    pointwise_conv2_bias: Tensor,
    kernel_size: u32,

    pub fn init(store: zml.io.TensorStore.View, config: cfg.EncoderConfig) ConvModule {
        return .{
            .pointwise_conv1_weight = store.createTensor("pointwise_conv1.weight", .{ .out, .d, .kernel_size }, null),
            .pointwise_conv1_bias = store.createTensor("pointwise_conv1.bias", .{.out}, null),
            .depthwise_conv_weight = store.createTensor("depthwise_conv.weight", .{ .out, .in, .kernel_size }, null),
            .depthwise_conv_bias = store.createTensor("depthwise_conv.bias", .{.out}, null),
            .batch_norm = BatchNorm.init(store.withPrefix("batch_norm"), 1e-5),
            .pointwise_conv2_weight = store.createTensor("pointwise_conv2.weight", .{ .out, .d, .kernel_size }, null),
            .pointwise_conv2_bias = store.createTensor("pointwise_conv2.bias", .{.out}, null),
            .kernel_size = config.conv_kernel_size,
        };
    }

    pub fn forward(self: ConvModule, input: Tensor) Tensor {
        // input: (batch, seq, d=512) → transpose to (batch, d, seq) for conv
        var x = input.transpose(.{ .batch, .d, .seq });

        // Pointwise conv1: (batch, 512, seq) → (batch, 1024, seq) via conv1d with kernel_size=1
        x = Tensor.conv1d(x, self.pointwise_conv1_weight, .{
            .input_batch_dimension = x.axis(.batch),
            .input_feature_dimension = x.axis(.d),
            .input_spatial_dimensions = x.axis(.seq),
            .kernel_output_feature_dimension = self.pointwise_conv1_weight.axis(.out),
            .kernel_input_feature_dimension = self.pointwise_conv1_weight.axis(.d),
            .kernel_spatial_dimensions = self.pointwise_conv1_weight.axis(.kernel_size),
            .output_batch_dimension = x.axis(.batch),
            .output_feature_dimension = x.axis(.d),
            .output_spatial_dimensions = x.axis(.seq),
        });
        x = x.add(self.pointwise_conv1_bias.renameTag(.out, .d).broad(x.shape()));

        // GLU: split into two halves, sigmoid gate one half
        const a, const b = x.chunkExact(.d, 2);
        x = a.mul(b.sigmoid());

        // Depthwise conv: (batch, 512, seq) with groups=512
        const padding = (self.kernel_size - 1) / 2;
        x = Tensor.conv1d(x, self.depthwise_conv_weight, .{
            .padding = &.{ padding, padding },
            .input_batch_dimension = x.axis(.batch),
            .input_feature_dimension = x.axis(.d),
            .input_spatial_dimensions = x.axis(.seq),
            .kernel_output_feature_dimension = self.depthwise_conv_weight.axis(.out),
            .kernel_input_feature_dimension = self.depthwise_conv_weight.axis(.in),
            .kernel_spatial_dimensions = self.depthwise_conv_weight.axis(.kernel_size),
            .output_batch_dimension = x.axis(.batch),
            .output_feature_dimension = x.axis(.d),
            .output_spatial_dimensions = x.axis(.seq),
            .feature_group_count = x.dim(.d),
        });
        x = x.add(self.depthwise_conv_bias.renameTag(.out, .d).broad(x.shape()));

        // BatchNorm
        x = self.batch_norm.forward(x);

        // SiLU activation
        x = x.silu();

        // Pointwise conv2: (batch, 512, seq) → (batch, 512, seq)
        x = Tensor.conv1d(x, self.pointwise_conv2_weight, .{
            .input_batch_dimension = x.axis(.batch),
            .input_feature_dimension = x.axis(.d),
            .input_spatial_dimensions = x.axis(.seq),
            .kernel_output_feature_dimension = self.pointwise_conv2_weight.axis(.out),
            .kernel_input_feature_dimension = self.pointwise_conv2_weight.axis(.d),
            .kernel_spatial_dimensions = self.pointwise_conv2_weight.axis(.kernel_size),
            .output_batch_dimension = x.axis(.batch),
            .output_feature_dimension = x.axis(.d),
            .output_spatial_dimensions = x.axis(.seq),
        });
        x = x.add(self.pointwise_conv2_bias.renameTag(.out, .d).broad(x.shape()));

        // Transpose back to (batch, seq, d)
        return x.transpose(.{ .batch, .seq, .d });
    }
};

/// Relative positional multi-head attention.
/// Uses pos_bias_u, pos_bias_v and linear_pos for relative position encoding.
pub const RelPosAttention = struct {
    linear_q: layers.Linear,
    linear_k: layers.Linear,
    linear_v: layers.Linear,
    linear_out: layers.Linear,
    linear_pos_weight: Tensor,
    pos_bias_u: Tensor,
    pos_bias_v: Tensor,
    n_heads: u32,
    head_dim: u32,

    pub fn init(store: zml.io.TensorStore.View, config: cfg.EncoderConfig) RelPosAttention {
        const head_dim = config.d_model / config.n_heads;
        return .{
            .linear_q = layers.Linear.init(
                store.createTensor("linear_q.weight", .{ .out, .d }, null),
                store.createTensor("linear_q.bias", .{.out}, null),
                .d,
            ),
            .linear_k = layers.Linear.init(
                store.createTensor("linear_k.weight", .{ .out, .d }, null),
                store.createTensor("linear_k.bias", .{.out}, null),
                .d,
            ),
            .linear_v = layers.Linear.init(
                store.createTensor("linear_v.weight", .{ .out, .d }, null),
                store.createTensor("linear_v.bias", .{.out}, null),
                .d,
            ),
            .linear_out = layers.Linear.init(
                store.createTensor("linear_out.weight", .{ .out, .d }, null),
                store.createTensor("linear_out.bias", .{.out}, null),
                .d,
            ),
            .linear_pos_weight = store.createTensor("linear_pos.weight", .{ .out, .d }, null),
            .pos_bias_u = store.createTensor("pos_bias_u", .{ .h, .hd }, null),
            .pos_bias_v = store.createTensor("pos_bias_v", .{ .h, .hd }, null),
            .n_heads = config.n_heads,
            .head_dim = head_dim,
        };
    }

    pub fn forward(self: RelPosAttention, x: Tensor, pos_emb: Tensor) Tensor {
        const seq_len = x.dim(.seq);

        // Q, K, V projections → (batch, seq, h, hd)
        const q = self.linear_q.forward(x).splitAxis(.d, .{ .h = .auto, .hd = self.head_dim });
        const k = self.linear_k.forward(x).splitAxis(.d, .{ .h = .auto, .hd = self.head_dim });
        const v = self.linear_v.forward(x).splitAxis(.d, .{ .h = .auto, .hd = self.head_dim });

        // Position embedding projection → (1, 2*seq-1, h, hd)
        // Convert pos_emb to match weight dtype (pos_emb is f32, weights may be bf16).
        const p = pos_emb.convert(x.dtype()).dot(self.linear_pos_weight, .d).renameTag(.out, .d)
            .splitAxis(.d, .{ .h = .auto, .hd = self.head_dim });

        // Content-based: (q + pos_bias_u) → (batch, seq, h, hd)
        const q_with_bias_u = q.add(self.pos_bias_u.broad(q.shape()));
        // Position-based: (q + pos_bias_v) → (batch, seq, h, hd)
        const q_with_bias_v = q.add(self.pos_bias_v.broad(q.shape()));

        // Content attention: matrix_ac = (q + bias_u) @ k^T → (batch, h, seq, seq)
        const q_u = q_with_bias_u.rename(.{ .seq = .q });
        const k_t = k.rename(.{ .seq = .k });
        const matrix_ac = q_u.dot(k_t, .hd); // (batch, h, q, k)

        // Position attention: matrix_bd = (q + bias_v) @ p^T → (batch, h, seq, 2*seq-1)
        const q_v = q_with_bias_v.rename(.{ .seq = .q });
        const p_t = p.rename(.{ .pos = .k }); // (1, k=2*seq-1, h, hd)
        const matrix_bd_raw = q_v.dot(p_t, .hd); // (batch, h, q, k=2*seq-1)

        // rel_shift: (batch, h, q, 2*seq-1) → (batch, h, q, seq)
        const matrix_bd = relShift(matrix_bd_raw, seq_len);

        // Combined scores: (matrix_ac + matrix_bd) / sqrt(hd)
        const scale = Tensor.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim))), x.dtype());
        const scores = matrix_ac.add(matrix_bd).mul(scale.broad(matrix_ac.shape()));

        // Softmax over keys
        const attn_weights = scores.softmax(.k);

        // Weighted sum: attn_weights @ v → (batch, h, q, hd)
        const v_t = v.rename(.{ .seq = .k });
        const attn = attn_weights.dot(v_t, .k) // (batch, h, q, hd)
            .rename(.{ .q = .seq })
            .transpose(.{ .batch, .seq, .h, .hd })
            .merge(.{ .d = .{ .h, .hd } });

        return self.linear_out.forward(attn);
    }

    /// Relative position shift: converts position-relative scores to absolute.
    /// Input: (batch, h, q, k=2*q-1), Output: (batch, h, q, k=q)
    fn relShift(x: Tensor, seq_len: i64) Tensor {
        const q_len = x.dim(.q);

        // Pad left with one zero column using concatenation.
        var pad_shape = x._shape;
        pad_shape._dims.buffer[@intCast(x.axis(.k))] = 1;
        const padded = Tensor.concatenate(&.{ Tensor.zeroes(pad_shape), x }, .k);

        // Reshape (q, k+1) → (k+1, q) via merge+split
        const merged = padded.merge(.{ .flat = .{ .q, .k } });
        const reshaped = merged.splitAxis(.flat, .{ .k = padded.dim(.k), .q = q_len });

        // Drop first row: (k, q) then reshape back to (q, k) and truncate
        const sliced = reshaped.slice1d(.k, .{ .start = 1 });
        const merged2 = sliced.merge(.{ .flat = .{ .k, .q } });
        const final = merged2.splitAxis(.flat, .{ .q = q_len, .k = sliced.dim(.k) });

        // Truncate to seq_len keys
        return final.slice1d(.k, .{ .end = seq_len });
    }
};

/// Single Conformer layer.
pub const ConformerLayer = struct {
    norm_feed_forward1: LayerNormWithBias,
    feed_forward1: FeedForward,
    norm_self_att: LayerNormWithBias,
    self_attn: RelPosAttention,
    norm_conv: LayerNormWithBias,
    conv: ConvModule,
    norm_feed_forward2: LayerNormWithBias,
    feed_forward2: FeedForward,
    norm_out: LayerNormWithBias,

    pub fn init(store: zml.io.TensorStore.View, config: cfg.EncoderConfig) ConformerLayer {
        return .{
            .norm_feed_forward1 = LayerNormWithBias.init(store.withPrefix("norm_feed_forward1")),
            .feed_forward1 = FeedForward.init(store.withPrefix("feed_forward1")),
            .norm_self_att = LayerNormWithBias.init(store.withPrefix("norm_self_att")),
            .self_attn = RelPosAttention.init(store.withPrefix("self_attn"), config),
            .norm_conv = LayerNormWithBias.init(store.withPrefix("norm_conv")),
            .conv = ConvModule.init(store.withPrefix("conv"), config),
            .norm_feed_forward2 = LayerNormWithBias.init(store.withPrefix("norm_feed_forward2")),
            .feed_forward2 = FeedForward.init(store.withPrefix("feed_forward2")),
            .norm_out = LayerNormWithBias.init(store.withPrefix("norm_out")),
        };
    }

    pub fn forward(self: ConformerLayer, input: Tensor, pos_emb: Tensor) Tensor {
        // FF half-step 1 (0.5 * residual)
        var x = input.add(self.feed_forward1.forward(self.norm_feed_forward1.forward(input)).mul(Tensor.scalar(@as(f32, 0.5), input.dtype())));

        // Self-attention
        x = x.add(self.self_attn.forward(self.norm_self_att.forward(x), pos_emb));

        // Conv module
        x = x.add(self.conv.forward(self.norm_conv.forward(x)));

        // FF half-step 2 (0.5 * residual)
        x = x.add(self.feed_forward2.forward(self.norm_feed_forward2.forward(x)).mul(Tensor.scalar(@as(f32, 0.5), input.dtype())));

        // Final layer norm
        return self.norm_out.forward(x);
    }
};

/// Conv2d subsampling: reduces time dimension by 8x using depthwise striding.
pub const ConvSubsampling = struct {
    conv0_weight: Tensor,
    conv0_bias: Tensor,
    conv2_weight: Tensor,
    conv2_bias: Tensor,
    conv3_weight: Tensor,
    conv3_bias: Tensor,
    conv5_weight: Tensor,
    conv5_bias: Tensor,
    conv6_weight: Tensor,
    conv6_bias: Tensor,
    out: layers.Linear,

    pub fn init(store: zml.io.TensorStore.View) ConvSubsampling {
        const conv_store = store.withPrefix("conv");
        return .{
            .conv0_weight = conv_store.createTensor("0.weight", .{ .out, .in, .kh, .kw }, null),
            .conv0_bias = conv_store.createTensor("0.bias", .{.out}, null),
            .conv2_weight = conv_store.createTensor("2.weight", .{ .out, .in, .kh, .kw }, null),
            .conv2_bias = conv_store.createTensor("2.bias", .{.out}, null),
            .conv3_weight = conv_store.createTensor("3.weight", .{ .out, .in, .kh, .kw }, null),
            .conv3_bias = conv_store.createTensor("3.bias", .{.out}, null),
            .conv5_weight = conv_store.createTensor("5.weight", .{ .out, .in, .kh, .kw }, null),
            .conv5_bias = conv_store.createTensor("5.bias", .{.out}, null),
            .conv6_weight = conv_store.createTensor("6.weight", .{ .out, .in, .kh, .kw }, null),
            .conv6_bias = conv_store.createTensor("6.bias", .{.out}, null),
            .out = layers.Linear.init(
                store.createTensor("out.weight", .{ .out, .d }, null),
                store.createTensor("out.bias", .{.out}, null),
                .d,
            ),
        };
    }

    /// Conv2d subsampling forward: (batch, seq=T, d=128) → (batch, seq=T/8, d=512).
    pub fn forward(self: ConvSubsampling, mel: Tensor) Tensor {
        var x = mel.convert(self.conv0_weight.dtype()).insertAxes(1, .{.ch});

        // Stage 1: Conv2d(1→256, k=3, s=2, p=1) + ReLU
        x = Tensor.conv2d(x, self.conv0_weight, .{
            .window_strides = &.{ 2, 2 },
            .padding = &.{ 1, 1, 1, 1 },
        });
        x = x.add(self.conv0_bias.renameTag(.out, .ch).broad(x.shape()));
        x = x.relu();

        // Stage 2: Depthwise(256, k=3, s=2, g=256) + Pointwise(256, k=1) + ReLU
        x = Tensor.conv2d(x, self.conv2_weight, .{
            .window_strides = &.{ 2, 2 },
            .padding = &.{ 1, 1, 1, 1 },
            .feature_group_count = 256,
        });
        x = x.add(self.conv2_bias.renameTag(.out, .ch).broad(x.shape()));
        x = Tensor.conv2d(x, self.conv3_weight, .{});
        x = x.add(self.conv3_bias.renameTag(.out, .ch).broad(x.shape()));
        x = x.relu();

        // Stage 3: Depthwise(256, k=3, s=2, g=256) + Pointwise(256, k=1) + ReLU
        x = Tensor.conv2d(x, self.conv5_weight, .{
            .window_strides = &.{ 2, 2 },
            .padding = &.{ 1, 1, 1, 1 },
            .feature_group_count = 256,
        });
        x = x.add(self.conv5_bias.renameTag(.out, .ch).broad(x.shape()));
        x = Tensor.conv2d(x, self.conv6_weight, .{});
        x = x.add(self.conv6_bias.renameTag(.out, .ch).broad(x.shape()));
        x = x.relu();

        // (batch, ch=256, seq=T/8, d=16) → transpose → (batch, seq, ch, d)
        x = x.transpose(.{ .batch, .seq, .ch, .d });
        // Merge ch*d → d: (batch, seq, 4096) → Linear → (batch, seq, 512)
        x = x.merge(.{ .d = .{ .ch, .d } });
        return self.out.forward(x);
    }
};

/// Relative positional encoding — generates sinusoidal position embeddings.
pub const RelPositionalEncoding = struct {
    max_len: u32,
    d_model: u32,

    pub fn init(config: cfg.EncoderConfig) RelPositionalEncoding {
        return .{
            .max_len = config.pos_emb_max_len,
            .d_model = config.d_model,
        };
    }

    /// Generate sinusoidal relative position embeddings in-graph.
    /// Returns tensor of shape (1, 2*seq_len-1, d_model).
    pub fn forward(self: RelPositionalEncoding, seq_len: i64) Tensor {
        const d_model: i64 = @intCast(self.d_model);
        const half_d = @divExact(d_model, 2);
        const pe_len = 2 * seq_len - 1;

        // Positions: [seq_len-1, seq_len-2, ..., 0, -1, ..., -(seq_len-1)]
        const positions = Tensor.iota(.init(.{ .pos = pe_len, .half_d = 1 }, .f32), .pos)
            .convert(.f32)
            .mul(Tensor.scalar(@as(f32, -1.0), .f32))
            .add(Tensor.scalar(@as(f32, @floatFromInt(seq_len - 1)), .f32));

        // Frequency terms: exp(-2k * ln(10000) / d_model) for k=0..half_d-1
        const log_10000: f32 = comptime @log(@as(f32, 10000.0));
        const freq_scale: f32 = -2.0 * log_10000 / @as(f32, @floatFromInt(d_model));
        const freq_indices = Tensor.iota(.init(.{ .pos = 1, .half_d = half_d }, .f32), .half_d)
            .convert(.f32)
            .mul(Tensor.scalar(freq_scale, .f32))
            .exp();

        // angles = positions * freq_terms → (pe_len, half_d)
        const target_shape: Shape = .init(.{ .pos = pe_len, .half_d = half_d }, .f32);
        const angles = positions.broad(target_shape).mul(freq_indices.broad(target_shape));

        // Interleave sin and cos: [sin0, cos0, sin1, cos1, ...]
        const sin_vals = angles.sin().insertAxes(.last, .{.interleave}); // (pe_len, half_d, 1)
        const cos_vals = angles.cos().insertAxes(.last, .{.interleave}); // (pe_len, half_d, 1)
        const interleaved = Tensor.concatenate(&.{ sin_vals, cos_vals }, .interleave); // (pe_len, half_d, 2)

        // Merge to (pe_len, d_model) and add batch dim → (1, pe_len, d_model)
        return interleaved.merge(.{ .d = .{ .half_d, .interleave } })
            .insertAxes(0, .{.batch});
    }
};

/// Full conformer encoder.
pub const ConformerEncoder = struct {
    pre_encode: ConvSubsampling,
    layers_: []ConformerLayer,
    adapter: AudioAdapterMLP,
    pos_enc: RelPositionalEncoding,
    config: cfg.EncoderConfig,

    pub fn init(allocator: std.mem.Allocator, store: zml.io.TensorStore.View, config: cfg.AudioConfig) ConformerEncoder {
        const enc = config.encoder;
        const conformer_store = store.withPrefix("conformer");

        const conformer_layers = allocator.alloc(ConformerLayer, enc.n_layers) catch unreachable;
        for (conformer_layers, 0..) |*layer, i| {
            layer.* = ConformerLayer.init(conformer_store.withPrefix("layers").withLayer(i), enc);
        }

        return .{
            .pre_encode = ConvSubsampling.init(conformer_store.withPrefix("pre_encode")),
            .layers_ = conformer_layers,
            .adapter = AudioAdapterMLP.init(store.withPrefix("audio_adapter")),
            .pos_enc = RelPositionalEncoding.init(enc),
            .config = enc,
        };
    }

    /// Forward pass: mel (batch, seq=T, d=128) → embeddings (batch, seq=T/8, d=2048).
    pub fn forward(self: ConformerEncoder, mel: Tensor) Tensor {
        // ConvSubsampling: (batch, T, 128) → (batch, T/8, 512)
        var x = self.pre_encode.forward(mel);

        // Generate relative position embeddings for the subsampled sequence
        const seq_len = x.dim(.seq);
        const pos_emb = self.pos_enc.forward(seq_len);

        // 17 ConformerLayers
        for (self.layers_) |layer| {
            x = layer.forward(x, pos_emb);
        }

        // AudioAdapterMLP: (batch, T/8, 512) → (batch, T/8, 2048)
        return self.adapter.forward(x);
    }

    pub fn deinit(self: ConformerEncoder, allocator: std.mem.Allocator) void {
        allocator.free(self.layers_);
    }
};
