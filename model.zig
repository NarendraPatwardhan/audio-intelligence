/// Complete LFM2.5-Audio model — frontloaded initialization, compilation, and weight loading.
///
/// Architecture:
///   Text input → tokenize → embed → LFM2 backbone → LM head (text tokens)
///                                                  → depthformer (8 audio codes)
///   Audio codes → detokenizer → IRFFT → overlap-add → WAV
///   Audio input → mel spectrogram → conformer encoder → backbone → LM head → text
///
/// Frontloading strategy:
///   All weights are loaded upfront (including detokenizer from separate safetensors).
///   All kernels are compiled sequentially at init (concurrent compilation via
///   io.concurrent causes segfaults on CUDA when results are stored in heap structs).
///   Conformer and detokenizer are compiled for default max sizes; recompiled in
///   the pipeline if the actual input exceeds the pre-compiled size.

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;
const attention = zml.attention.attention;

const cfg = @import("config.zig");
const backbone_mod = @import("backbone.zig");
const layers = @import("layers.zig");
const conformer_mod = @import("conformer.zig");
const depthformer_mod = @import("depthformer.zig");
const detokenizer_mod = @import("detokenizer.zig");

const log = std.log.scoped(.lfm_audio);

/// All compiled kernels and loaded weights, ready for inference.
pub const Model = struct {
    // Model component graphs (used as compilation templates).
    backbone: backbone_mod.Backbone,
    embed_tokens: layers.TokenEmbedding,
    lm_head: layers.LmHead,
    audio_embedding: layers.AudioEmbedding,
    depthformer: depthformer_mod.Depthformer,
    conformer: conformer_mod.ConformerEncoder,
    detokenizer: detokenizer_mod.Detokenizer,

    // Compiled kernels (size-independent, compiled at init).
    prefill_exe: zml.Exe,
    decode_exe: zml.Exe,
    embed_prefill_exe: zml.Exe,
    embed_decode_exe: zml.Exe,
    lm_head_exe: zml.Exe,
    df_exe: zml.Exe,
    audio_emb_exe: zml.Exe,

    // Pre-compiled for default sizes at init; recompiled in pipeline if actual size exceeds.
    conformer_exe: zml.Exe,
    detok_exe: zml.Exe,
    detok_cache_template: backbone_mod.Cache,
    detok_attn_meta_template: attention.Metadata,
    conformer_mel_seq_len: u32,
    detok_num_code_frames: u32,

    // Weight buffers (all loaded at init, including detokenizer).
    weights: LoadedWeights,
    detok_weights: zml.Bufferized(detokenizer_mod.Detokenizer),

    // Runtime state.
    cache: zml.Bufferized(backbone_mod.Cache),
    attn_meta: zml.Bufferized(attention.Metadata),
    rng: zml.Bufferized(zml.Tensor.Rng),

    // Config + tools.
    config: cfg.AudioConfig,
    seqlen: u32,
    sharding: zml.sharding.Sharding,

    // For cleanup.
    allocator: std.mem.Allocator,

    /// Initialize in-place. `self` must point to pre-allocated memory (e.g. via
    /// `allocator.create(Model)`). Fields are written directly to the destination
    /// to avoid copying zml.Exe and Bufferized types which are not safely movable.
    pub fn init(
        self: *Model,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *zml.Platform,
        model_path: []const u8,
        seqlen: u32,
        seed: u32,
        backend: ?attention.Backend,
    ) !void {
        // --- VFS and repo resolution ---
        const repo = try zml.safetensors.resolveModelRepo(io, model_path);

        // --- Load configuration ---
        log.info("Loading configuration...", .{});
        const parsed_config = try loadConfig(cfg.AudioConfig, allocator, io, repo);
        defer parsed_config.deinit();
        const config = parsed_config.value;

        // --- Initialize model components from tensor store ---
        log.info("Initializing model...", .{});
        var registry: zml.safetensors.TensorRegistry = try .fromRepo(allocator, io, repo);
        defer registry.deinit();
        var store: zml.io.TensorStore = .fromRegistry(allocator, &registry);
        defer store.deinit();

        self.backbone = backbone_mod.Backbone.init(allocator, store.view().withPrefix("lfm"), config.lfm);
        self.embed_tokens = layers.TokenEmbedding.init(store.view().withPrefix("lfm").withPrefix("embed_tokens"));
        self.lm_head = layers.LmHead.init(store.view().withPrefix("lfm"), config.lfm);
        self.audio_embedding = layers.AudioEmbedding.init(store.view().withPrefix("audio_embedding"), config.lfm);
        self.depthformer = depthformer_mod.Depthformer.init(allocator, store.view(), config);
        self.conformer = conformer_mod.ConformerEncoder.init(allocator, store.view(), config);

        // --- Load detokenizer from separate safetensors ---
        const detok_path = try std.fmt.allocPrint(allocator, "{s}/audio_detokenizer/model.safetensors", .{model_path});
        defer allocator.free(detok_path);
        var detok_registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, detok_path);
        defer detok_registry.deinit();
        var detok_store: zml.io.TensorStore = .fromRegistry(allocator, &detok_registry);
        defer detok_store.deinit();
        self.detokenizer = detokenizer_mod.Detokenizer.init(allocator, detok_store.view());

        // --- Select attention backend ---
        const attention_backend = backend orelse b: {
            const selected = attention.Backend.auto(platform);
            log.info("Selected attention backend: {}", .{selected});
            break :b selected;
        };

        // --- Sharding ---
        const sharding = try zml.sharding.replicatedSharding(platform);

        // --- Compile all kernels concurrently ---
        var progress = std.Progress.start(io, .{ .root_name = model_path });
        errdefer progress.end();

        const compilation_opts = CompilationOptions.init(
            self.backbone,
            config.lfm,
            seqlen,
            attention_backend,
            .bf16,
            &.{sharding},
        );

        // Compile all kernels and load weights sequentially.
        // Concurrent compilation/loading via io.concurrent causes segfaults on
        // CUDA with the PJRT plugin (corrupted exe/buffer state in meta.zig visitors).
        // The original zml example uses concurrent futures from main() stack locals,
        // but storing results in a heap-allocated Model struct triggers the bug.
        self.embed_prefill_exe = try compileEmbedTokens(allocator, io, platform, self.embed_tokens, compilation_opts, seqlen, &progress);
        self.embed_decode_exe = try compileEmbedTokens(allocator, io, platform, self.embed_tokens, compilation_opts, 1, &progress);
        self.lm_head_exe = try compileLmHead(allocator, io, platform, self.lm_head, self.embed_tokens, compilation_opts, &progress);
        self.df_exe = try compileDepthformer(allocator, io, platform, self.depthformer, compilation_opts, &progress);
        self.audio_emb_exe = try compileAudioEmbedding(allocator, io, platform, self.audio_embedding, compilation_opts, &progress);
        self.prefill_exe = try compileBackbone(allocator, io, platform, self.backbone, compilation_opts, seqlen, true, &progress);
        self.decode_exe = try compileBackbone(allocator, io, platform, self.backbone, compilation_opts, 1, false, &progress);

        self.conformer_mel_seq_len = 256;
        self.conformer_exe = try compileConformer(allocator, io, platform, self.conformer, 256, &.{sharding}, &progress);

        self.detok_num_code_frames = seqlen / 4;
        const detok_result = try compileDetokenizer(allocator, io, platform, self.detokenizer, seqlen / 4, &.{sharding}, &progress);
        self.detok_exe = detok_result.exe;
        self.detok_cache_template = detok_result.cache;
        self.detok_attn_meta_template = detok_result.attn_meta;

        self.weights = try loadWeights(
            &self.backbone, &self.embed_tokens, &self.lm_head, &self.audio_embedding, &self.depthformer, &self.conformer,
            allocator, io, platform, &store, &.{sharding}, &progress,
        );
        self.detok_weights = try loadDetokWeights(
            &self.detokenizer, allocator, io, platform, &detok_store, &.{sharding}, &progress,
        );

        progress.end();
        log.info("All kernels compiled and weights loaded.", .{});

        // --- Initialize runtime state ---
        self.cache = try compilation_opts.cache.initBuffers(allocator, io, platform, sharding);
        self.attn_meta = try compilation_opts.attention_metadata.initBuffer(io, platform, sharding);
        self.rng = try zml.Tensor.Rng.initBuffer(platform, @as(u128, seed), io, sharding);

        self.config = config;
        self.seqlen = seqlen;
        self.sharding = sharding;
        self.allocator = allocator;
    }

    /// Reset the backbone cache to zeros for a new inference run.
    pub fn resetCache(self: *Model, io: std.Io, platform: *const zml.Platform) !void {
        backbone_mod.Cache.deinitBuffers(&self.cache);
        const compilation_opts = CompilationOptions.init(
            self.backbone,
            self.config.lfm,
            self.seqlen,
            .vanilla, // backend doesn't matter for cache shape
            .bf16,
            &.{self.sharding},
        );
        self.cache = try compilation_opts.cache.initBuffers(self.allocator, io, platform, self.sharding);
    }

    pub fn deinit(self: *Model) void {
        self.backbone.deinit(self.allocator);
        self.depthformer.deinit(self.allocator);
        self.conformer.deinit(self.allocator);
        self.detokenizer.deinit(self.allocator);

        self.prefill_exe.deinit();
        self.decode_exe.deinit();
        self.embed_prefill_exe.deinit();
        self.embed_decode_exe.deinit();
        self.lm_head_exe.deinit();
        self.df_exe.deinit();
        self.audio_emb_exe.deinit();
        self.conformer_exe.deinit();
        self.detok_exe.deinit();

        self.weights.deinit(self.allocator);
        self.allocator.free(self.detok_weights.lfm_backbone.layers_);

        backbone_mod.Cache.deinitBuffers(&self.cache);
        attention.Metadata.deinitBuffer(&self.attn_meta);
        zml.Tensor.Rng.deinitBuffer(&self.rng);
    }
};

// --- Weight loading ---

pub const LoadedWeights = struct {
    backbone: zml.Bufferized(backbone_mod.Backbone),
    embed_tokens: zml.Bufferized(layers.TokenEmbedding),
    lm_head: zml.Bufferized(layers.LmHead),
    audio_embedding: zml.Bufferized(layers.AudioEmbedding),
    depthformer: zml.Bufferized(depthformer_mod.Depthformer),
    conformer: zml.Bufferized(conformer_mod.ConformerEncoder),

    pub fn deinit(self: *LoadedWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.backbone.layers_);
        allocator.free(self.depthformer.depth_embeddings);
        allocator.free(self.depthformer.layers_);
        allocator.free(self.conformer.layers_);
    }
};

fn loadWeights(
    lfm_backbone: *const backbone_mod.Backbone,
    embed_tokens: *const layers.TokenEmbedding,
    lm_head: *const layers.LmHead,
    audio_embedding: *const layers.AudioEmbedding,
    df: *const depthformer_mod.Depthformer,
    conformer: *const conformer_mod.ConformerEncoder,
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: *zml.io.TensorStore,
    shardings: []const zml.sharding.Sharding,
    progress: *std.Progress.Node,
) !LoadedWeights {
    const load_opts: zml.io.LoadOpts = .{
        .dma_chunks = 32,
        .dma_chunk_size = 128 * zml.MiB,
        .progress = progress,
        .store = store,
        .shardings = shardings,
        .parallelism = 16,
    };

    return .{
        .backbone = try zml.io.load(backbone_mod.Backbone, lfm_backbone, allocator, io, platform, load_opts),
        .embed_tokens = try zml.io.load(layers.TokenEmbedding, embed_tokens, allocator, io, platform, load_opts),
        .lm_head = try zml.io.load(layers.LmHead, lm_head, allocator, io, platform, load_opts),
        .audio_embedding = try zml.io.load(layers.AudioEmbedding, audio_embedding, allocator, io, platform, load_opts),
        .depthformer = try zml.io.load(depthformer_mod.Depthformer, df, allocator, io, platform, load_opts),
        .conformer = try zml.io.load(conformer_mod.ConformerEncoder, conformer, allocator, io, platform, load_opts),
    };
}

fn loadDetokWeights(
    detok: *const detokenizer_mod.Detokenizer,
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: *zml.io.TensorStore,
    shardings: []const zml.sharding.Sharding,
    progress: *std.Progress.Node,
) !zml.Bufferized(detokenizer_mod.Detokenizer) {
    const load_opts: zml.io.LoadOpts = .{
        .dma_chunks = 32,
        .dma_chunk_size = 128 * zml.MiB,
        .progress = progress,
        .store = store,
        .shardings = shardings,
        .parallelism = 16,
    };
    return try zml.io.load(detokenizer_mod.Detokenizer, detok, allocator, io, platform, load_opts);
}

// --- Kernel compilation helpers ---

const CompilationOptions = struct {
    hidden_dim: usize,
    batch_dim: usize,
    cache: backbone_mod.Cache,
    attention_metadata: attention.Metadata,
    attention_parameters: attention.Parameters,
    rng: zml.Tensor.Rng,
    shardings: []const zml.sharding.Sharding,

    pub fn init(
        mdl: backbone_mod.Backbone,
        config: cfg.LfmConfig,
        seqlen_: u32,
        backend_: attention.Backend,
        dtype: zml.dtype.DataType,
        shardings: []const zml.sharding.Sharding,
    ) CompilationOptions {
        stdx.debug.assert(seqlen_ >= config.conv_L_cache, "seqlen ({}) must be at least conv_L_cache ({})", .{ seqlen_, config.conv_L_cache });
        const cache: backbone_mod.Cache = .{
            .kv = .init(.init(.{
                .layer = mdl.num_attention_layers,
                .batch = 1,
                .k = seqlen_,
                .h = config.num_key_value_heads,
                .hd = config.hidden_size / config.num_attention_heads,
            }, dtype)),
            .conv = .init(.init(.{
                .layer = mdl.num_conv_layers,
                .batch = 1,
                .seq = config.conv_L_cache,
                .d = config.hidden_size,
            }, dtype)),
        };

        return .{
            .hidden_dim = config.hidden_size,
            .batch_dim = 1,
            .cache = cache,
            .attention_metadata = .init(.fromBackend(backend_, seqlen_, config.num_attention_heads)),
            .attention_parameters = .init(.fromBackend(backend_)),
            .rng = .init(),
            .shardings = shardings,
        };
    }
};

fn compileBackbone(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    mdl: backbone_mod.Backbone,
    opts: CompilationOptions,
    seqlen_: u32,
    is_prefill: bool,
    progress: *std.Progress.Node,
) !zml.Exe {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(if (is_prefill) "Compiling backbone prefill..." else "Compiling backbone decode...", 1);
    defer node.end();
    const now: std.Io.Timestamp = .now(io, .awake);
    defer log.info("Compiled backbone {s} [{f}]", .{ if (is_prefill) "prefill" else "decode", now.untilNow(io, .awake) });

    const embeds: zml.Tensor = .init(.{ .batch = opts.batch_dim, .seq = seqlen_, .d = opts.hidden_dim }, .bf16);
    const token_position_offset: zml.Tensor = .init(.{ .batch = opts.batch_dim }, .u32);
    const actual_seq_len: zml.Tensor = .init(.{}, .u32);

    return try platform.compile(allocator, io, mdl, .forward, .{
        embeds,
        token_position_offset,
        actual_seq_len,
        opts.cache,
        opts.attention_metadata,
        opts.attention_parameters,
        backbone_mod.ConvParameters{ .is_prefill = is_prefill },
    }, .{ .shardings = opts.shardings });
}

fn compileEmbedTokens(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    embed_tokens: layers.TokenEmbedding,
    opts: CompilationOptions,
    seqlen_: u32,
    progress: *std.Progress.Node,
) !zml.Exe {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Compiling embed_tokens...", 1);
    defer node.end();

    const tokens: zml.Tensor = .init(.{ .batch = opts.batch_dim, .seq = seqlen_ }, .u32);
    return try platform.compile(allocator, io, embed_tokens, .forward, .{tokens}, .{ .shardings = opts.shardings });
}

fn compileLmHead(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    lm_head: layers.LmHead,
    embed_tokens: layers.TokenEmbedding,
    opts: CompilationOptions,
    progress: *std.Progress.Node,
) !zml.Exe {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Compiling lm_head...", 1);
    defer node.end();

    const hidden: zml.Tensor = .init(.{ .batch = opts.batch_dim, .seq = 1, .d = opts.hidden_dim }, .bf16);
    return try platform.compile(allocator, io, lm_head, .forward, .{ hidden, embed_tokens, opts.rng }, .{ .shardings = opts.shardings });
}

fn compileDepthformer(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    df: depthformer_mod.Depthformer,
    opts: CompilationOptions,
    progress: *std.Progress.Node,
) !zml.Exe {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Compiling depthformer...", 1);
    defer node.end();

    const hidden: zml.Tensor = .init(.{ .batch = opts.batch_dim, .seq = 1, .d = opts.hidden_dim }, .bf16);
    return try platform.compile(allocator, io, df, .forward, .{ hidden, opts.rng }, .{ .shardings = opts.shardings });
}

fn compileAudioEmbedding(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    audio_emb: layers.AudioEmbedding,
    opts: CompilationOptions,
    progress: *std.Progress.Node,
) !zml.Exe {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Compiling audio_embedding...", 1);
    defer node.end();

    const codes: zml.Tensor = .init(.{ .batch = opts.batch_dim, .codebook = 8 }, .u32);
    return try platform.compile(allocator, io, audio_emb, .forward, .{codes}, .{ .shardings = opts.shardings });
}

const DetokCompileResult = struct {
    exe: zml.Exe,
    cache: backbone_mod.Cache,
    attn_meta: attention.Metadata,
};

pub fn compileConformer(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    conformer: conformer_mod.ConformerEncoder,
    mel_seq_len: u32,
    shardings: []const zml.sharding.Sharding,
    progress: *std.Progress.Node,
) !zml.Exe {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Compiling conformer...", 1);
    defer node.end();
    const now: std.Io.Timestamp = .now(io, .awake);
    defer log.info("Compiled conformer [{f}]", .{now.untilNow(io, .awake)});

    const mel: zml.Tensor = .init(.{ .batch = 1, .seq = mel_seq_len, .d = 128 }, .f32);
    return try platform.compile(allocator, io, conformer, .forward, .{mel}, .{ .shardings = shardings });
}

pub fn compileDetokenizer(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    detok: detokenizer_mod.Detokenizer,
    num_code_frames: u32,
    shardings: []const zml.sharding.Sharding,
    progress: *std.Progress.Node,
) !DetokCompileResult {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Compiling detokenizer...", 1);
    defer node.end();
    const now: std.Io.Timestamp = .now(io, .awake);
    defer log.info("Compiled detokenizer [{f}]", .{now.untilNow(io, .awake)});

    const detok_cfg = detokenizer_mod.detok_config;
    const upsampled_seq: u32 = num_code_frames * detokenizer_mod.upsample_factor;

    const cache: backbone_mod.Cache = .{
        .kv = .init(.init(.{
            .layer = detok.lfm_backbone.num_attention_layers,
            .batch = 1,
            .k = upsampled_seq,
            .h = detok_cfg.num_key_value_heads,
            .hd = detok_cfg.hidden_size / detok_cfg.num_attention_heads,
        }, .f32)),
        .conv = .init(.init(.{
            .layer = detok.lfm_backbone.num_conv_layers,
            .batch = 1,
            .seq = detok_cfg.conv_L_cache,
            .d = detok_cfg.hidden_size,
        }, .f32)),
    };

    const attn_meta: attention.Metadata = .init(.fromBackend(.vanilla, upsampled_seq, detok_cfg.num_attention_heads));
    const attn_params: attention.Parameters = .init(.fromBackend(.vanilla));

    const codes: zml.Tensor = .init(.{ .batch = 1, .codebook = 8, .seq = num_code_frames }, .u32);

    const exe = try platform.compile(allocator, io, detok, .forward, .{
        codes, cache, attn_meta, attn_params,
    }, .{ .shardings = shardings });

    return .{ .exe = exe, .cache = cache, .attn_meta = attn_meta };
}

// --- Utility functions ---

pub fn loadConfig(comptime T: type, allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !std.json.Parsed(T) {
    const file = try dir.openFile(io, "config.json", .{});
    defer file.close(io);

    var buffer: [256]u8 = undefined;
    var file_reader = file.reader(io, &buffer);
    var reader: std.json.Reader = .init(allocator, &file_reader.interface);
    defer reader.deinit();

    return try std.json.parseFromTokenSource(T, allocator, &reader, .{ .ignore_unknown_fields = true });
}

pub fn loadTokenizer(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, progress: *std.Progress.Node) !zml.tokenizer.Tokenizer {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Loading tokenizer...", 1);
    defer node.end();
    const now: std.Io.Timestamp = .now(io, .awake);
    defer log.info("Loaded tokenizer [{f}]", .{now.untilNow(io, .awake)});
    const bytes = b: {
        const file = try dir.openFile(io, "tokenizer.json", .{});
        defer file.close(io);
        var file_reader = file.reader(io, &.{});
        break :b try file_reader.interface.readAlloc(allocator, try file.length(io));
    };
    defer allocator.free(bytes);

    return try .fromBytes(allocator, io, bytes);
}

/// Load tokenizer without progress tracking (for use outside concurrent init).
pub fn loadTokenizerDirect(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !zml.tokenizer.Tokenizer {
    const now: std.Io.Timestamp = .now(io, .awake);
    defer log.info("Loaded tokenizer [{f}]", .{now.untilNow(io, .awake)});
    const bytes = b: {
        const file = try dir.openFile(io, "tokenizer.json", .{});
        defer file.close(io);
        var file_reader = file.reader(io, &.{});
        break :b try file_reader.interface.readAlloc(allocator, try file.length(io));
    };
    defer allocator.free(bytes);

    return try .fromBytes(allocator, io, bytes);
}
