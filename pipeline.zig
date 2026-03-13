/// Inference pipelines for LFM2.5-Audio — TTS and STT.
///
/// Both pipelines take a fully-initialized `*Model` and perform inference.
/// All kernels are pre-compiled at init. If the actual input size exceeds
/// the pre-compiled conformer/detokenizer max, they are recompiled in-place.

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;
const attention = zml.attention.attention;

const audio = @import("audio.zig");
const backbone_mod = @import("backbone.zig");
const cfg = @import("config.zig");
const conformer_mod = @import("conformer.zig");
const detokenizer_mod = @import("detokenizer.zig");
const layers = @import("layers.zig");
const model_mod = @import("model.zig");

const log = std.log.scoped(.lfm_audio);

// --- TTS Pipeline ---

pub fn runTts(
    model: *model_mod.Model,
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    input_text: []const u8,
    output_path: []const u8,
    voice: []const u8,
    max_tokens: u32,
    tokenizer: zml.tokenizer.Tokenizer,
) !void {
    log.info("TTS input: \"{s}\"", .{input_text});
    log.info("Voice: {s}", .{voice});
    log.info("Output: {s}", .{output_path});

    // Step 1: Tokenize the prompt.
    const prompt_tokens = try tokenizeTtsPrompt(allocator, tokenizer, input_text, voice);
    defer allocator.free(prompt_tokens);
    log.info("Prompt tokens: {} tokens", .{prompt_tokens.len});

    if (prompt_tokens.len > model.seqlen) {
        log.err("Prompt too long: {} tokens > seqlen {}", .{ prompt_tokens.len, model.seqlen });
        return;
    }

    // Step 2: Embed prompt tokens.
    log.info("Embedding prompt tokens...", .{});
    const tokens_slice: zml.Slice = try .alloc(allocator, .init(.{ .batch = 1, .seq = model.seqlen }, .u32));
    defer tokens_slice.free(allocator);
    const tokens_data = tokens_slice.items(u32);
    @memset(tokens_data, 0);
    @memcpy(tokens_data[0..prompt_tokens.len], prompt_tokens);

    var tokens_buf: zml.Buffer = try .fromSlice(io, platform, tokens_slice, model.sharding);
    defer tokens_buf.deinit();

    // Run embed_tokens prefill.
    var embeds_buf: zml.Buffer = b: {
        var exe_args = try model.embed_prefill_exe.args(allocator);
        defer exe_args.deinit(allocator);
        var results = try model.embed_prefill_exe.results(allocator);
        defer results.deinit(allocator);
        exe_args.set(.{ &model.weights.embed_tokens, &tokens_buf });
        model.embed_prefill_exe.call(exe_args, &results);
        break :b results.get(zml.Buffer);
    };
    defer embeds_buf.deinit();

    // Step 3: Run backbone prefill.
    log.info("Running prefill...", .{});
    const token_pos_slice: zml.Slice = .init(.init(.{ .batch = 1 }, .u32), std.mem.sliceAsBytes(&[_]u32{0}));
    var token_pos_buf: zml.Buffer = try .fromSlice(io, platform, token_pos_slice, model.sharding);
    defer token_pos_buf.deinit();

    var actual_seq_len_buf: zml.Buffer = try .scalar(io, platform, @as(u32, @intCast(prompt_tokens.len)), .u32, model.sharding);
    defer actual_seq_len_buf.deinit();

    {
        var exe_args = try model.prefill_exe.args(allocator);
        defer exe_args.deinit(allocator);
        var results = try model.prefill_exe.results(allocator);
        defer results.deinit(allocator);

        exe_args.set(.{ &model.weights.backbone, &embeds_buf, &token_pos_buf, &actual_seq_len_buf, &model.cache, &model.attn_meta });
        model.prefill_exe.call(exe_args, &results);

        var new_hidden, var new_cache = results.get(struct { zml.Buffer, zml.Bufferized(backbone_mod.Cache) });
        backbone_mod.replaceBuffer(&embeds_buf, &new_hidden);
        backbone_mod.replaceCacheBuffers(&model.cache, &new_cache);
    }

    // Step 4: Extract hidden at last prompt position for first LM head call.
    log.info("Running decode...", .{});
    var token_pos: u32 = @intCast(prompt_tokens.len);

    var current_token: u32 = b: {
        var exe_args = try model.lm_head_exe.args(allocator);
        defer exe_args.deinit(allocator);
        var results = try model.lm_head_exe.results(allocator);
        defer results.deinit(allocator);

        actual_seq_len_buf.deinit();
        actual_seq_len_buf = try .scalar(io, platform, @as(u32, 0), .u32, model.sharding);

        // Read back the full hidden and extract last position.
        const hidden_shape = embeds_buf.shape();
        const hidden_slice: zml.Slice = try .alloc(allocator, hidden_shape);
        defer hidden_slice.free(allocator);
        try embeds_buf.toSlice(io, hidden_slice);

        const hidden_bytes = hidden_slice.data();
        const d_size = hidden_shape.dim(.d);
        const elem_size: i64 = @intCast(hidden_shape.dtype().sizeOf());
        const row_bytes: usize = @intCast(d_size * elem_size);
        const offset = (prompt_tokens.len - 1) * row_bytes;
        const last_hidden_data = hidden_bytes[offset..][0..row_bytes];

        const hidden_1_shape: zml.Shape = .init(.{ .batch = 1, .seq = 1, .d = d_size }, hidden_shape.dtype());
        var hidden_1_buf: zml.Buffer = try .fromBytes(io, platform, hidden_1_shape, model.sharding, last_hidden_data);
        defer hidden_1_buf.deinit();

        exe_args.set(.{ &model.weights.lm_head, &hidden_1_buf, &model.weights.embed_tokens, &model.rng });
        model.lm_head_exe.call(exe_args, &results);

        var sampled_buf, var new_rng = results.get(struct { zml.Buffer, zml.Bufferized(zml.Tensor.Rng) });
        defer sampled_buf.deinit();
        backbone_mod.replaceBuffer(&model.rng._state, &new_rng._state);

        const token_result: zml.Slice = try .alloc(allocator, sampled_buf.shape());
        defer token_result.free(allocator);
        try sampled_buf.toSlice(io, token_result);
        break :b token_result.items(u32)[0];
    };

    // Free the large prefill hidden buffer.
    embeds_buf.deinit();
    embeds_buf = try .scalar(io, platform, @as(u32, 0), .u32, model.sharding);

    var stdout = std.Io.File.stdout().writer(io, &.{});
    var tokenizer_decoder = try tokenizer.decoder();
    defer tokenizer_decoder.deinit();

    // Audio codes collected during generation.
    var audio_codes: std.ArrayList(u32) = .empty;
    defer audio_codes.deinit(allocator);

    const Modality = enum { text, audio_gen };
    var modality: Modality = .text;
    var generated: u32 = 0;

    const audio_start_token = cfg.SpecialTokens.audio_start_text_token;
    const im_end_token = tokenizer.tokenToId("<|im_end|>") orelse 7;
    var prev_audio_codes: ?[8]u32 = null;

    log.info("First generated token: {}", .{current_token});

    // Step 5: Autoregressive decode loop.
    generation: while (generated < max_tokens and token_pos < model.seqlen) {
        switch (modality) {
            .text => {
                if (current_token == im_end_token) {
                    log.info("Reached end of generation (im_end).", .{});
                    break :generation;
                }
                if (current_token == audio_start_token) {
                    log.info("Switching to audio generation at position {}.", .{token_pos});
                    modality = .audio_gen;
                } else {
                    if (try tokenizer_decoder.next(current_token)) |chunk| {
                        stdout.interface.writeAll(chunk) catch {};
                        stdout.interface.flush() catch {};
                    }
                }

                const next_token = try decodeTextStep(model, allocator, io, platform, current_token, token_pos);
                current_token = next_token;
                token_pos += 1;
                generated += 1;
            },
            .audio_gen => {
                const codes = try decodeAudioStep(model, allocator, io, platform, current_token, prev_audio_codes, token_pos);

                var is_eo_audio = false;
                for (codes) |code| {
                    if (code == cfg.SpecialTokens.eoaudio_code) {
                        is_eo_audio = true;
                        break;
                    }
                }

                if (is_eo_audio) {
                    log.info("End of audio at position {}.", .{token_pos});
                    break :generation;
                }

                try audio_codes.appendSlice(allocator, &codes);
                token_pos += 1;
                generated += 1;
                prev_audio_codes = codes;
            },
        }
    }

    stdout.interface.writeAll("\n") catch {};
    stdout.interface.flush() catch {};

    log.info("Generated {} tokens, collected {} audio code frames.", .{ generated, audio_codes.items.len / 8 });

    // Step 6: Detokenize audio codes to waveform.
    if (audio_codes.items.len > 0) {
        const num_frames: u32 = @intCast(audio_codes.items.len / 8);
        log.info("Detokenizing {} audio code frames...", .{num_frames});

        // Recompile detokenizer only if actual code frames exceed the pre-compiled max.
        if (num_frames > model.detok_num_code_frames) {
            log.info("Recompiling detokenizer for {} code frames (pre-compiled for {})...", .{ num_frames, model.detok_num_code_frames });
            var recompile_progress = std.Progress.start(io, .{});
            defer recompile_progress.end();
            const result = try model_mod.compileDetokenizer(
                allocator, io, @constCast(platform), model.detokenizer,
                num_frames, &.{model.sharding}, &recompile_progress,
            );
            model.detok_exe.deinit();
            model.detok_exe = result.exe;
            model.detok_cache_template = result.cache;
            model.detok_attn_meta_template = result.attn_meta;
            model.detok_num_code_frames = num_frames;
        }

        // Initialize detokenizer cache for this run.
        var detok_cache = try model.detok_cache_template.initBuffers(allocator, io, platform, model.sharding);
        defer backbone_mod.Cache.deinitBuffers(&detok_cache);
        var detok_attn_meta = try model.detok_attn_meta_template.initBuffer(io, platform, model.sharding);
        defer attention.Metadata.deinitBuffer(&detok_attn_meta);

        // Prepare codes buffer: transpose from interleaved to (codebook, seq) layout.
        // Pad to compiled size if actual frames < pre-compiled max.
        const padded_frames = model.detok_num_code_frames;
        const codes_data = try allocator.alloc(u32, 8 * padded_frames);
        defer allocator.free(codes_data);
        @memset(codes_data, 0);
        for (0..num_frames) |f| {
            for (0..8) |c| {
                codes_data[c * padded_frames + f] = audio_codes.items[f * 8 + c];
            }
        }
        const codes_shape: zml.Shape = .init(.{ .batch = 1, .codebook = 8, .seq = padded_frames }, .u32);
        var codes_buf: zml.Buffer = try .fromBytes(io, platform, codes_shape, model.sharding, std.mem.sliceAsBytes(codes_data));
        defer codes_buf.deinit();

        // Run detokenizer.
        log.info("Running detokenizer...", .{});
        var frames_buf: zml.Buffer = undefined;
        {
            var ea = try model.detok_exe.args(allocator);
            defer ea.deinit(allocator);
            var er = try model.detok_exe.results(allocator);
            defer er.deinit(allocator);
            ea.set(.{ &model.detok_weights, &codes_buf, &detok_cache, &detok_attn_meta });
            model.detok_exe.call(ea, &er);

            const Result = struct { zml.Buffer, zml.Bufferized(backbone_mod.Cache) };
            var res = er.get(Result);
            frames_buf = res[0];
            backbone_mod.replaceCacheBuffers(&detok_cache, &res[1]);
        }
        defer frames_buf.deinit();

        // Read windowed frames back to host.
        const frames_slice: zml.Slice = try .alloc(allocator, frames_buf.shape());
        defer frames_slice.free(allocator);
        try frames_buf.toSlice(io, frames_slice);
        const frames_data = frames_slice.items(f32);

        // Read Hann window for overlap-add COLA normalization.
        const window_shape: zml.Shape = .init(.{ .out = detokenizer_mod.n_fft }, .f32);
        const window_slice: zml.Slice = try .alloc(allocator, window_shape);
        defer window_slice.free(allocator);
        try model.detok_weights.istft_window.toSlice(io, window_slice);
        const hann_window = window_slice.items(f32);

        // Host-side overlap-add.
        const upsampled_frames = num_frames * detokenizer_mod.upsample_factor;
        log.info("Running overlap-add ({} frames)...", .{upsampled_frames});
        const samples = try detokenizer_mod.overlapAddHost(allocator, frames_data, upsampled_frames, hann_window);
        defer allocator.free(samples);

        log.info("Generated {} audio samples ({d:.2}s at 24kHz).", .{ samples.len, @as(f64, @floatFromInt(samples.len)) / 24000.0 });

        try audio.writeWav(io, output_path, samples, 24000);
        log.info("Written to {s}", .{output_path});
    } else {
        log.info("No audio codes generated.", .{});
    }

    log.info("TTS complete.", .{});
}

// --- STT Pipeline ---

pub fn runStt(
    model: *model_mod.Model,
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    input_path: []const u8,
    max_tokens: u32,
    tokenizer: zml.tokenizer.Tokenizer,
) !void {
    log.info("STT input: {s}", .{input_path});

    // Step 1: Read and resample WAV to 16kHz.
    var wav = try audio.readWav(allocator, io, input_path);
    defer wav.deinit();
    log.info("Read WAV: {} samples at {} Hz", .{ wav.samples.len, wav.sample_rate });

    const samples_16k = if (wav.sample_rate != 16000) b: {
        const resampled = try audio.resample(allocator, wav.samples, wav.sample_rate, 16000);
        log.info("Resampled to 16kHz: {} samples", .{resampled.len});
        break :b resampled;
    } else b: {
        const copy = try allocator.alloc(f32, wav.samples.len);
        @memcpy(copy, wav.samples);
        break :b copy;
    };
    defer allocator.free(samples_16k);

    // Step 2: Compute mel spectrogram on host.
    var mel = try audio.melSpectrogram(allocator, samples_16k, model.config.preprocessor);
    defer mel.deinit();
    log.info("Mel spectrogram: {} frames x {} features", .{ mel.n_frames, mel.n_mels });

    // Step 3: Upload mel to GPU and run conformer.
    // Recompile conformer only if actual mel frames exceed the pre-compiled max.
    if (mel.n_frames > model.conformer_mel_seq_len) {
        log.info("Recompiling conformer for {} mel frames (pre-compiled for {})...", .{ mel.n_frames, model.conformer_mel_seq_len });
        const mel_tensor: zml.Tensor = .init(.{ .batch = 1, .seq = mel.n_frames, .d = mel.n_mels }, .f32);
        const new_exe = try @constCast(platform).compile(allocator, io, model.conformer, .forward, .{mel_tensor}, .{ .shardings = &.{model.sharding} });
        model.conformer_exe.deinit();
        model.conformer_exe = new_exe;
        model.conformer_mel_seq_len = @intCast(mel.n_frames);
    }

    // Pad mel to compiled size if needed.
    const padded_mel_frames: usize = @intCast(model.conformer_mel_seq_len);
    const padded_mel_data = try allocator.alloc(f32, padded_mel_frames * mel.n_mels);
    defer allocator.free(padded_mel_data);
    @memset(padded_mel_data, 0);
    @memcpy(padded_mel_data[0 .. mel.n_frames * mel.n_mels], mel.data);

    const mel_shape: zml.Shape = .init(.{ .batch = 1, .seq = @as(i64, @intCast(padded_mel_frames)), .d = mel.n_mels }, .f32);
    var mel_buf: zml.Buffer = try .fromBytes(io, platform, mel_shape, model.sharding, std.mem.sliceAsBytes(padded_mel_data));
    defer mel_buf.deinit();

    log.info("Running conformer encoder...", .{});
    var audio_embeddings_buf: zml.Buffer = b: {
        var ea = try model.conformer_exe.args(allocator);
        defer ea.deinit(allocator);
        var er = try model.conformer_exe.results(allocator);
        defer er.deinit(allocator);
        ea.set(.{ &model.weights.conformer, &mel_buf });
        model.conformer_exe.call(ea, &er);
        break :b er.get(zml.Buffer);
    };
    defer audio_embeddings_buf.deinit();

    const emb_seq_len = audio_embeddings_buf.shape().dim(.seq);
    log.info("Conformer output: {} embedding frames", .{emb_seq_len});

    // Step 4: Tokenize the STT prompt prefix and suffix.
    const prefix_tokens = try tokenizeSttPromptPrefix(allocator, tokenizer);
    defer allocator.free(prefix_tokens);
    const suffix_tokens = try tokenizeSttPromptSuffix(allocator, tokenizer);
    defer allocator.free(suffix_tokens);
    log.info("Prompt: {} prefix tokens + {} audio embeddings + {} suffix tokens", .{
        prefix_tokens.len, emb_seq_len, suffix_tokens.len,
    });

    const total_prefix_len: u32 = @intCast(prefix_tokens.len);
    const audio_emb_len: u32 = @intCast(emb_seq_len);
    const total_prompt_len = total_prefix_len + audio_emb_len + @as(u32, @intCast(suffix_tokens.len));

    if (total_prompt_len > model.seqlen) {
        log.err("Prompt too long: {} > seqlen {}", .{ total_prompt_len, model.seqlen });
        return;
    }

    // Step 5: Prefill backbone with text prefix tokens.
    log.info("Prefilling text prefix ({} tokens)...", .{prefix_tokens.len});

    const prefix_padded = try allocator.alloc(u32, model.seqlen);
    defer allocator.free(prefix_padded);
    @memset(prefix_padded, 0);
    @memcpy(prefix_padded[0..prefix_tokens.len], prefix_tokens);

    const prefix_slice: zml.Slice = .init(.init(.{ .batch = 1, .seq = model.seqlen }, .u32), std.mem.sliceAsBytes(prefix_padded));
    var prefix_buf: zml.Buffer = try .fromSlice(io, platform, prefix_slice, model.sharding);
    defer prefix_buf.deinit();

    var embeds_buf: zml.Buffer = b: {
        var ea = try model.embed_prefill_exe.args(allocator);
        defer ea.deinit(allocator);
        var er = try model.embed_prefill_exe.results(allocator);
        defer er.deinit(allocator);
        ea.set(.{ &model.weights.embed_tokens, &prefix_buf });
        model.embed_prefill_exe.call(ea, &er);
        break :b er.get(zml.Buffer);
    };
    defer embeds_buf.deinit();

    var token_pos_buf: zml.Buffer = try .fromSlice(io, platform, .init(.init(.{ .batch = 1 }, .u32), std.mem.sliceAsBytes(&[_]u32{0})), model.sharding);
    defer token_pos_buf.deinit();

    var actual_seq_len_buf: zml.Buffer = try .scalar(io, platform, total_prefix_len, .u32, model.sharding);
    defer actual_seq_len_buf.deinit();

    {
        var ea = try model.prefill_exe.args(allocator);
        defer ea.deinit(allocator);
        var er = try model.prefill_exe.results(allocator);
        defer er.deinit(allocator);
        ea.set(.{ &model.weights.backbone, &embeds_buf, &token_pos_buf, &actual_seq_len_buf, &model.cache, &model.attn_meta });
        model.prefill_exe.call(ea, &er);

        var new_hidden, var new_cache = er.get(struct { zml.Buffer, zml.Bufferized(backbone_mod.Cache) });
        backbone_mod.replaceBuffer(&embeds_buf, &new_hidden);
        backbone_mod.replaceCacheBuffers(&model.cache, &new_cache);
    }

    // Step 6: Feed audio embeddings to backbone one at a time.
    log.info("Feeding {} audio embeddings to backbone...", .{audio_emb_len});

    const audio_emb_slice: zml.Slice = try .alloc(allocator, audio_embeddings_buf.shape());
    defer audio_emb_slice.free(allocator);
    try audio_embeddings_buf.toSlice(io, audio_emb_slice);
    const audio_emb_data = audio_emb_slice.data();
    const hidden_dim = audio_embeddings_buf.shape().dim(.d);
    const elem_size: usize = @intCast(audio_embeddings_buf.shape().dtype().sizeOf());
    const row_bytes: usize = @intCast(hidden_dim * @as(i64, @intCast(elem_size)));

    var token_pos: u32 = total_prefix_len;
    for (0..@as(usize, @intCast(audio_emb_len))) |emb_idx| {
        const offset = emb_idx * row_bytes;
        const emb_1_shape: zml.Shape = .init(.{ .batch = 1, .seq = 1, .d = hidden_dim }, audio_embeddings_buf.shape().dtype());
        var emb_1_buf: zml.Buffer = try .fromBytes(io, platform, emb_1_shape, model.sharding, audio_emb_data[offset..][0..row_bytes]);
        defer emb_1_buf.deinit();

        const pos_data = [_]u32{token_pos};
        var pos_buf: zml.Buffer = try .fromSlice(io, platform, .init(.init(.{ .batch = 1 }, .u32), std.mem.sliceAsBytes(&pos_data)), model.sharding);
        defer pos_buf.deinit();

        var seq_0_buf: zml.Buffer = try .scalar(io, platform, @as(u32, 0), .u32, model.sharding);
        defer seq_0_buf.deinit();

        {
            var ea = try model.decode_exe.args(allocator);
            defer ea.deinit(allocator);
            var er = try model.decode_exe.results(allocator);
            defer er.deinit(allocator);
            ea.set(.{ &model.weights.backbone, &emb_1_buf, &pos_buf, &seq_0_buf, &model.cache, &model.attn_meta });
            model.decode_exe.call(ea, &er);

            _, var new_cache = er.get(struct { zml.Buffer, zml.Bufferized(backbone_mod.Cache) });
            backbone_mod.replaceCacheBuffers(&model.cache, &new_cache);
        }

        token_pos += 1;
    }

    // Step 7: Feed suffix tokens.
    log.info("Decoding {} suffix tokens...", .{suffix_tokens.len});
    var current_token: u32 = undefined;
    for (suffix_tokens) |tok| {
        current_token = try decodeTextStep(model, allocator, io, platform, tok, token_pos);
        token_pos += 1;
    }

    // Step 8: Autoregressive text decode.
    log.info("Starting autoregressive text decoding...", .{});
    var tokenizer_decoder = try tokenizer.decoder();
    defer tokenizer_decoder.deinit();

    var transcript = std.ArrayList(u8).empty;
    defer transcript.deinit(allocator);

    const im_end_token = tokenizer.tokenToId("<|im_end|>") orelse 7;
    var generated: u32 = 0;
    while (generated < max_tokens and token_pos < model.seqlen) {
        if (current_token == im_end_token) {
            break;
        }

        if (try tokenizer_decoder.next(current_token)) |chunk| {
            transcript.appendSlice(allocator, chunk) catch {};
        }

        const next_token = try decodeTextStep(model, allocator, io, platform, current_token, token_pos);
        current_token = next_token;
        token_pos += 1;
        generated += 1;
    }

    log.info("Transcription ({} tokens): \"{s}\"", .{ generated, transcript.items });
}

// --- Decode step helpers ---

/// Single text decode step: embed → backbone → LM head → sampled token.
fn decodeTextStep(
    model: *model_mod.Model,
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    current_token: u32,
    token_pos: u32,
) !u32 {
    // Embed token.
    const token_slice: zml.Slice = .init(.init(.{ .batch = 1, .seq = 1 }, .u32), std.mem.sliceAsBytes(&[_]u32{current_token}));
    var token_buf: zml.Buffer = try .fromSlice(io, platform, token_slice, model.sharding);
    defer token_buf.deinit();

    var embed_buf: zml.Buffer = b: {
        var ea = try model.embed_decode_exe.args(allocator);
        defer ea.deinit(allocator);
        var er = try model.embed_decode_exe.results(allocator);
        defer er.deinit(allocator);
        ea.set(.{ &model.weights.embed_tokens, &token_buf });
        model.embed_decode_exe.call(ea, &er);
        break :b er.get(zml.Buffer);
    };
    defer embed_buf.deinit();

    // Backbone decode.
    const pos_slice: zml.Slice = .init(.init(.{ .batch = 1 }, .u32), std.mem.sliceAsBytes(&[_]u32{token_pos}));
    var pos_buf: zml.Buffer = try .fromSlice(io, platform, pos_slice, model.sharding);
    defer pos_buf.deinit();

    var actual_seq_len_buf: zml.Buffer = try .scalar(io, platform, @as(u32, 0), .u32, model.sharding);
    defer actual_seq_len_buf.deinit();

    var hidden_buf: zml.Buffer = b: {
        var ea = try model.decode_exe.args(allocator);
        defer ea.deinit(allocator);
        var er = try model.decode_exe.results(allocator);
        defer er.deinit(allocator);
        ea.set(.{ &model.weights.backbone, &embed_buf, &pos_buf, &actual_seq_len_buf, &model.cache, &model.attn_meta });
        model.decode_exe.call(ea, &er);

        const new_hidden, var new_cache = er.get(struct { zml.Buffer, zml.Bufferized(backbone_mod.Cache) });
        backbone_mod.replaceCacheBuffers(&model.cache, &new_cache);
        break :b new_hidden;
    };
    defer hidden_buf.deinit();

    // LM head.
    var ea = try model.lm_head_exe.args(allocator);
    defer ea.deinit(allocator);
    var er = try model.lm_head_exe.results(allocator);
    defer er.deinit(allocator);
    ea.set(.{ &model.weights.lm_head, &hidden_buf, &model.weights.embed_tokens, &model.rng });
    model.lm_head_exe.call(ea, &er);

    var sampled_buf, var new_rng = er.get(struct { zml.Buffer, zml.Bufferized(zml.Tensor.Rng) });
    defer sampled_buf.deinit();
    backbone_mod.replaceBuffer(&model.rng._state, &new_rng._state);

    const result_slice: zml.Slice = try .alloc(allocator, sampled_buf.shape());
    defer result_slice.free(allocator);
    try sampled_buf.toSlice(io, result_slice);
    return result_slice.items(u32)[0];
}

/// Single audio decode step: embed input → backbone → depthformer → 8 codes.
fn decodeAudioStep(
    model: *model_mod.Model,
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    current_token: u32,
    prev_codes: ?[8]u32,
    token_pos: u32,
) ![8]u32 {
    // Step 1: Get input embedding.
    var embed_buf: zml.Buffer = if (prev_codes) |codes| b: {
        var codes_buf: zml.Buffer = try .fromSlice(io, platform, .init(
            .init(.{ .batch = 1, .codebook = 8 }, .u32),
            std.mem.sliceAsBytes(&codes),
        ), model.sharding);
        defer codes_buf.deinit();

        var ea = try model.audio_emb_exe.args(allocator);
        defer ea.deinit(allocator);
        var er_ = try model.audio_emb_exe.results(allocator);
        defer er_.deinit(allocator);
        ea.set(.{ &model.weights.audio_embedding, &codes_buf });
        model.audio_emb_exe.call(ea, &er_);
        break :b er_.get(zml.Buffer);
    } else b: {
        const token_slice: zml.Slice = .init(.init(.{ .batch = 1, .seq = 1 }, .u32), std.mem.sliceAsBytes(&[_]u32{current_token}));
        var token_buf: zml.Buffer = try .fromSlice(io, platform, token_slice, model.sharding);
        defer token_buf.deinit();

        var ea = try model.embed_decode_exe.args(allocator);
        defer ea.deinit(allocator);
        var er_ = try model.embed_decode_exe.results(allocator);
        defer er_.deinit(allocator);
        ea.set(.{ &model.weights.embed_tokens, &token_buf });
        model.embed_decode_exe.call(ea, &er_);
        break :b er_.get(zml.Buffer);
    };
    defer embed_buf.deinit();

    // Step 2: Backbone decode.
    const pos_slice: zml.Slice = .init(.init(.{ .batch = 1 }, .u32), std.mem.sliceAsBytes(&[_]u32{token_pos}));
    var pos_buf: zml.Buffer = try .fromSlice(io, platform, pos_slice, model.sharding);
    defer pos_buf.deinit();

    var actual_seq_len_buf: zml.Buffer = try .scalar(io, platform, @as(u32, 0), .u32, model.sharding);
    defer actual_seq_len_buf.deinit();

    var hidden_buf: zml.Buffer = b: {
        var ea = try model.decode_exe.args(allocator);
        defer ea.deinit(allocator);
        var er_ = try model.decode_exe.results(allocator);
        defer er_.deinit(allocator);
        ea.set(.{ &model.weights.backbone, &embed_buf, &pos_buf, &actual_seq_len_buf, &model.cache, &model.attn_meta });
        model.decode_exe.call(ea, &er_);

        const new_hidden, var new_cache = er_.get(struct { zml.Buffer, zml.Bufferized(backbone_mod.Cache) });
        backbone_mod.replaceCacheBuffers(&model.cache, &new_cache);
        break :b new_hidden;
    };
    defer hidden_buf.deinit();

    // Step 3: Depthformer.
    var codes_buf: zml.Buffer = undefined;
    {
        var ea = try model.df_exe.args(allocator);
        defer ea.deinit(allocator);
        var er_ = try model.df_exe.results(allocator);
        defer er_.deinit(allocator);
        ea.set(.{ &model.weights.depthformer, &hidden_buf, &model.rng });
        model.df_exe.call(ea, &er_);

        const new_codes, var new_rng = er_.get(struct { zml.Buffer, zml.Bufferized(zml.Tensor.Rng) });
        codes_buf = new_codes;
        backbone_mod.replaceBuffer(&model.rng._state, &new_rng._state);
    }
    defer codes_buf.deinit();

    const codes_slice: zml.Slice = try .alloc(allocator, codes_buf.shape());
    defer codes_slice.free(allocator);
    try codes_buf.toSlice(io, codes_slice);
    const codes_data = codes_slice.items(u32);

    var codes: [8]u32 = undefined;
    @memcpy(&codes, codes_data[0..8]);
    return codes;
}

// --- Tokenization helpers ---

pub fn tokenizeTtsPrompt(
    allocator: std.mem.Allocator,
    tokenizer: zml.tokenizer.Tokenizer,
    text: []const u8,
    voice: []const u8,
) ![]u32 {
    var encoder = try tokenizer.encoder();
    defer encoder.deinit();

    const im_start = tokenizer.tokenToId("<|im_start|>") orelse return error.NoSuchToken;
    const im_end = tokenizer.tokenToId("<|im_end|>") orelse return error.NoSuchToken;
    const bos = tokenizer.tokenToId("<|startoftext|>") orelse return error.NoSuchToken;
    const system_tok = tokenizer.tokenToId("system") orelse return error.NoSuchToken;
    const user_tok = tokenizer.tokenToId("user") orelse return error.NoSuchToken;
    const assistant_tok = tokenizer.tokenToId("assistant") orelse return error.NoSuchToken;
    const newline = (try encoder.encode("\n"))[0];

    var tokens: std.ArrayList(u32) = try .initCapacity(allocator, text.len + 32);

    // <|startoftext|><|im_start|>system\nPerform TTS. Use the {voice} voice.<|im_end|>\n
    try tokens.appendSlice(allocator, &.{ bos, im_start, system_tok, newline });

    var sys_buf: [256]u8 = undefined;
    const sys_prompt = std.fmt.bufPrint(&sys_buf, "Perform TTS. Use the {s} voice.", .{voice}) catch "Perform TTS.";
    try tokens.appendSlice(allocator, try encoder.encode(sys_prompt));
    try tokens.appendSlice(allocator, &.{ im_end, newline });

    // <|im_start|>user\n{text}<|im_end|>\n
    try tokens.appendSlice(allocator, &.{ im_start, user_tok, newline });
    try tokens.appendSlice(allocator, try encoder.encode(text));
    try tokens.appendSlice(allocator, &.{ im_end, newline });

    // <|im_start|>assistant\n
    try tokens.appendSlice(allocator, &.{ im_start, assistant_tok, newline });

    return tokens.toOwnedSlice(allocator);
}

fn tokenizeSttPromptPrefix(
    allocator: std.mem.Allocator,
    tokenizer: zml.tokenizer.Tokenizer,
) ![]u32 {
    var encoder = try tokenizer.encoder();
    defer encoder.deinit();

    const im_start = tokenizer.tokenToId("<|im_start|>") orelse return error.NoSuchToken;
    const im_end = tokenizer.tokenToId("<|im_end|>") orelse return error.NoSuchToken;
    const bos = tokenizer.tokenToId("<|startoftext|>") orelse return error.NoSuchToken;
    const system_tok = tokenizer.tokenToId("system") orelse return error.NoSuchToken;
    const user_tok = tokenizer.tokenToId("user") orelse return error.NoSuchToken;
    const newline = (try encoder.encode("\n"))[0];

    var tokens: std.ArrayList(u32) = try .initCapacity(allocator, 32);

    try tokens.appendSlice(allocator, &.{ bos, im_start, system_tok, newline });
    try tokens.appendSlice(allocator, try encoder.encode("Perform ASR."));
    try tokens.appendSlice(allocator, &.{ im_end, newline });
    try tokens.appendSlice(allocator, &.{ im_start, user_tok, newline });

    return tokens.toOwnedSlice(allocator);
}

fn tokenizeSttPromptSuffix(
    allocator: std.mem.Allocator,
    tokenizer: zml.tokenizer.Tokenizer,
) ![]u32 {
    var encoder = try tokenizer.encoder();
    defer encoder.deinit();

    const im_start = tokenizer.tokenToId("<|im_start|>") orelse return error.NoSuchToken;
    const im_end = tokenizer.tokenToId("<|im_end|>") orelse return error.NoSuchToken;
    const assistant_tok = tokenizer.tokenToId("assistant") orelse return error.NoSuchToken;
    const newline = (try encoder.encode("\n"))[0];

    var tokens: std.ArrayList(u32) = try .initCapacity(allocator, 8);
    try tokens.appendSlice(allocator, &.{ im_end, newline, im_start, assistant_tok, newline });

    return tokens.toOwnedSlice(allocator);
}
