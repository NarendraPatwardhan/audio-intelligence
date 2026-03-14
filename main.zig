/// LFM2.5-Audio-1.5B — Speech-to-Text and Text-to-Speech CLI.
///
/// Usage:
///   bazel run //:audio-intelligence -- --mode=tts --input="Hello world" --output=output.wav
///   bazel run //:audio-intelligence -- --mode=stt --input=audio.wav

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;
const attention = zml.attention.attention;

const audio = @import("audio.zig");
const model_mod = @import("model.zig");
const pipeline = @import("pipeline.zig");

pub const std_options: std.Options = .{
    .log_level = .info,
};

const log = std.log.scoped(.lfm_audio);

const Args = struct {
    model: []const u8 = "hf://LiquidAI/LFM2.5-Audio-1.5B",
    mode: Mode = .tts,
    input: ?[]const u8 = null,
    output: ?[]const u8 = null,
    voice: []const u8 = "US male voice",
    @"max-tokens": u32 = 0,
    seqlen: u32 = 2048,
    seed: u32 = 42,
    backend: ?attention.Backend = null,

    const Mode = enum { stt, tts };

    pub const help =
        \\Use audio-intelligence [options]
        \\
        \\ Run LFM2.5-Audio for speech-to-text or text-to-speech.
        \\
        \\ Options:
        \\   --model=<path>        HuggingFace repo or local path (default: LiquidAI/LFM2.5-Audio-1.5B)
        \\   --mode=<stt|tts>      Operation mode (default: tts)
        \\   --input=<string>      Input text (TTS) or WAV path (STT) (required)
        \\   --output=<path>       Output WAV path (TTS) or text file (STT)
        \\   --voice=<string>      Voice for TTS (default: "US male voice")
        \\   --max-tokens=<n>      Max generation tokens (default: 512 for STT, 2048 for TTS)
        \\   --seqlen=<n>          Backbone sequence length (default: 2048)
        \\   --seed=<n>            RNG seed for sampling (default: 42)
        \\   --backend=<text>      Attention backend ([vanilla, cuda_fa2, cuda_fa3], default: auto)
        \\
    ;
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    // 1. Parse CLI args.
    const args = stdx.flags.parse(init.minimal.args, Args);

    if (args.input == null) {
        log.err("--input is required. Use --input=\"text\" for TTS or --input=file.wav for STT.", .{});
        return;
    }

    const max_tokens = if (args.@"max-tokens" != 0)
        args.@"max-tokens"
    else switch (args.mode) {
        .stt => @as(u32, 512),
        .tts => @as(u32, 2048),
    };

    // 2. Set up VFS (file, https, hf).
    var http_client: std.http.Client = .{ .allocator = allocator, .io = init.io };
    try http_client.initDefaultProxies(allocator, init.environ_map);
    defer http_client.deinit();

    var vfs_file: zml.io.VFS.File = .init(allocator, init.io, .{});
    defer vfs_file.deinit();

    var vfs_https: zml.io.VFS.HTTP = try .init(allocator, init.io, &http_client, .https);
    defer vfs_https.deinit();

    var hf_vfs: zml.io.VFS.HF = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer hf_vfs.deinit();

    var vfs: zml.io.VFS = try .init(allocator, init.io);
    defer vfs.deinit();

    try vfs.register("file", vfs_file.io());
    try vfs.register("https", vfs_https.io());
    try vfs.register("hf", hf_vfs.io());

    const io = vfs.io();

    // 3. Initialize platform (auto-detect CPU/CUDA).
    const platform: *zml.Platform = try .auto(allocator, io, .{
        .cuda = .{ .allocator = .{ .bfc = .{ .preallocate = true, .memory_fraction = 0.8 } } },
    });
    defer platform.deinit(allocator);

    log.info("\n{f}", .{platform.fmtVerbose()});

    // 4. Load tokenizer separately (avoids pointer invalidation through Model struct).
    const repo = try zml.safetensors.resolveModelRepo(io, args.model);
    var tokenizer = try model_mod.loadTokenizerDirect(allocator, io, repo);
    defer tokenizer.deinit();

    // 5. Initialize model (frontloaded — all weights + kernels compiled here).
    const model = try allocator.create(model_mod.Model);
    defer allocator.destroy(model);
    try model.init(
        allocator,
        io,
        platform,
        args.model,
        args.seqlen,
        args.seed,
        args.backend,
    );
    defer model.deinit();

    // 6. Dispatch to pipeline.
    switch (args.mode) {
        .tts => {
            const result = try pipeline.runTts(
                model,
                allocator,
                io,
                platform,
                args.input.?,
                args.voice,
                max_tokens,
                tokenizer,
            );
            defer if (result.samples.len > 0) allocator.free(result.samples);

            if (result.samples.len > 0) {
                const output_path = args.output orelse "output.wav";
                try audio.writeWav(io, output_path, result.samples, result.sample_rate);
                log.info("Written to {s}", .{output_path});
            }
        },
        .stt => {
            var wav = try audio.readWav(allocator, io, args.input.?);
            defer wav.deinit();

            const result = try pipeline.runStt(
                model,
                allocator,
                io,
                platform,
                wav,
                max_tokens,
                tokenizer,
            );
            defer allocator.free(result.text);

            var stdout = std.Io.File.stdout().writer(io, &.{});
            stdout.interface.writeAll(result.text) catch {};
            stdout.interface.writeAll("\n") catch {};
            stdout.interface.flush() catch {};
        },
    }
}
