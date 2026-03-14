/// LFM2.5-Audio-1.5B — HTTP Server with OpenAI-compatible Audio API.
///
/// Endpoints:
///   POST /v1/audio/speech          — TTS (JSON body → WAV response)
///   POST /v1/audio/transcriptions  — STT (WAV body or multipart → JSON)
///   GET  /v1/models                — List available models
///   GET  /health                   — Health check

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

const log = std.log.scoped(.lfm_server);

const max_request_body: u64 = 32 * 1024 * 1024; // 32MB

const Args = struct {
    model: []const u8 = "hf://LiquidAI/LFM2.5-Audio-1.5B",
    host: []const u8 = "0.0.0.0",
    port: u16 = 8080,
    workers: u32 = 1,
    seqlen: u32 = 2048,
    seed: u32 = 42,
    backend: ?attention.Backend = null,

    pub const help =
        \\Use audio-intelligence-server [options]
        \\
        \\ HTTP server for LFM2.5-Audio speech-to-text and text-to-speech.
        \\
        \\ Options:
        \\   --model=<path>     HuggingFace repo or local path (default: LiquidAI/LFM2.5-Audio-1.5B)
        \\   --host=<addr>      Listen address (default: 0.0.0.0)
        \\   --port=<n>         Listen port (default: 8080)
        \\   --workers=<n>      Number of model instances (default: 1)
        \\   --seqlen=<n>       Backbone sequence length (default: 2048)
        \\   --seed=<n>         RNG seed for sampling (default: 42)
        \\   --backend=<text>   Attention backend (vanilla, cuda_fa2, cuda_fa3; default: auto)
        \\
    ;
};

// --- Model Pool ---

const ModelPool = struct {
    models: []model_mod.Model,
    in_use: []bool,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    count: u32,
    allocator: std.mem.Allocator,
    io: std.Io,

    fn init(
        allocator: std.mem.Allocator,
        n: u32,
        io: std.Io,
        platform: *zml.Platform,
        model_path: []const u8,
        seqlen: u32,
        seed: u32,
        backend: ?attention.Backend,
    ) !ModelPool {
        const models = try allocator.alloc(model_mod.Model, n);
        errdefer allocator.free(models);
        const in_use = try allocator.alloc(bool, n);
        errdefer allocator.free(in_use);
        @memset(in_use, false);

        for (0..n) |i| {
            log.info("Initializing model instance {}/{}...", .{ i + 1, n });
            try models[i].init(allocator, io, platform, model_path, seqlen, seed, backend);
        }

        return .{
            .models = models,
            .in_use = in_use,
            .count = n,
            .allocator = allocator,
            .io = io,
        };
    }

    fn acquire(self: *ModelPool) *model_mod.Model {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        while (true) {
            for (0..self.count) |i| {
                if (!self.in_use[i]) {
                    self.in_use[i] = true;
                    return &self.models[i];
                }
            }
            self.cond.waitUncancelable(self.io, &self.mutex);
        }
    }

    fn release(self: *ModelPool, model: *model_mod.Model) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const base = @intFromPtr(self.models.ptr);
        const ptr = @intFromPtr(model);
        const idx = (ptr - base) / @sizeOf(model_mod.Model);
        self.in_use[idx] = false;
        self.cond.signal(self.io);
    }

    fn availableCount(self: *ModelPool) u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var count: u32 = 0;
        for (self.in_use) |busy| {
            if (!busy) count += 1;
        }
        return count;
    }

    fn deinit(self: *ModelPool) void {
        for (self.models) |*m| m.deinit();
        self.allocator.free(self.models);
        self.allocator.free(self.in_use);
    }
};

// --- Shared context for handler threads ---

const ServerContext = struct {
    pool: *ModelPool,
    tokenizer: zml.tokenizer.Tokenizer,
    io: std.Io,
    platform: *const zml.Platform,
    allocator: std.mem.Allocator,
};

// --- Entry point ---

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    // 1. Parse CLI args.
    const args = stdx.flags.parse(init.minimal.args, Args);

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

    // 3. Initialize platform.
    const platform: *zml.Platform = try .auto(allocator, io, .{
        .cuda = .{ .allocator = .{ .bfc = .{ .preallocate = true, .memory_fraction = 0.8 } } },
    });
    defer platform.deinit(allocator);

    log.info("\n{f}", .{platform.fmtVerbose()});

    // 4. Load tokenizer.
    const repo = try zml.safetensors.resolveModelRepo(io, args.model);
    var tokenizer = try model_mod.loadTokenizerDirect(allocator, io, repo);
    defer tokenizer.deinit();

    // 5. Initialize model pool.
    var pool = try ModelPool.init(allocator, args.workers, io, platform, args.model, args.seqlen, args.seed, args.backend);
    defer pool.deinit();

    // 6. Start TCP listener.
    const address: std.Io.net.IpAddress = .{ .ip4 = .{
        .bytes = parseIp4Bytes(args.host) orelse .{ 0, 0, 0, 0 },
        .port = args.port,
    } };

    var server = try std.Io.net.IpAddress.listen(address, io, .{ .reuse_address = true });
    defer server.deinit(io);

    log.info("Server listening on {s}:{}", .{ args.host, args.port });

    var ctx = ServerContext{
        .pool = &pool,
        .tokenizer = tokenizer,
        .io = io,
        .platform = platform,
        .allocator = allocator,
    };

    // 7. Accept loop.
    while (true) {
        const stream = server.accept(io) catch |err| {
            log.err("Accept error: {}", .{err});
            continue;
        };

        const thread = std.Thread.spawn(.{}, handleConnection, .{ stream, &ctx }) catch |err| {
            log.err("Thread spawn error: {}", .{err});
            stream.close(io);
            continue;
        };
        thread.detach();
    }
}

fn parseIp4Bytes(host: []const u8) ?[4]u8 {
    if (std.mem.eql(u8, host, "0.0.0.0")) return .{ 0, 0, 0, 0 };
    if (std.mem.eql(u8, host, "127.0.0.1") or std.mem.eql(u8, host, "localhost")) return .{ 127, 0, 0, 1 };
    var parts: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, host, '.');
    for (&parts) |*p| {
        const s = it.next() orelse return null;
        p.* = std.fmt.parseInt(u8, s, 10) catch return null;
    }
    return parts;
}

// --- Connection handler ---

fn handleConnection(stream: std.Io.net.Stream, ctx: *ServerContext) void {
    defer stream.close(ctx.io);

    var read_buf: [16384]u8 = undefined;
    var net_reader = stream.reader(ctx.io, &read_buf);
    var write_buf: [16384]u8 = undefined;
    var net_writer = stream.writer(ctx.io, &write_buf);

    var http_server = std.http.Server.init(&net_reader.interface, &net_writer.interface);

    // Handle requests (support keep-alive).
    while (true) {
        var request = http_server.receiveHead() catch break;
        handleRequest(&request, ctx) catch |err| {
            log.err("Request handler error: {}", .{err});
            sendJsonError(&request, .internal_server_error, "Internal server error", "server_error") catch break;
        };
    }
}

fn handleRequest(request: *std.http.Server.Request, ctx: *ServerContext) !void {
    const target = request.head.target;
    const method = request.head.method;

    log.info("{s} {s}", .{ @tagName(method), target });

    if (method == .GET) {
        if (std.mem.eql(u8, target, "/health")) {
            return handleHealth(request, ctx);
        } else if (std.mem.eql(u8, target, "/v1/models")) {
            return handleModels(request);
        }
    } else if (method == .POST) {
        if (std.mem.eql(u8, target, "/v1/audio/speech")) {
            return handleTts(request, ctx);
        } else if (std.mem.eql(u8, target, "/v1/audio/transcriptions")) {
            return handleStt(request, ctx);
        }
    }

    return sendJsonError(request, .not_found, "Not found", "invalid_request_error");
}

// --- Endpoint handlers ---

fn handleHealth(request: *std.http.Server.Request, ctx: *ServerContext) !void {
    const available = ctx.pool.availableCount();
    var buf: [256]u8 = undefined;
    const json = std.fmt.bufPrint(&buf,
        \\{{"status":"ok","workers":{{"total":{},"available":{}}}}}
    , .{ ctx.pool.count, available }) catch unreachable;

    try request.respond(json, .{
        .status = .ok,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    });
}

fn handleModels(request: *std.http.Server.Request) !void {
    const json =
        \\{"data":[{"id":"lfm2.5-audio-1.5b","object":"model","owned_by":"liquidai"}]}
    ;

    try request.respond(json, .{
        .status = .ok,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    });
}

const TtsJsonRequest = struct {
    input: []const u8,
    voice: []const u8 = "US male voice",
    max_tokens: ?u32 = null,
};

fn handleTts(request: *std.http.Server.Request, ctx: *ServerContext) !void {
    const allocator = ctx.allocator;

    // Read JSON body.
    const content_length = request.head.content_length orelse {
        return sendJsonError(request, .length_required, "Content-Length required", "invalid_request_error");
    };
    if (content_length > max_request_body) {
        return sendJsonError(request, .payload_too_large, "Request body too large", "invalid_request_error");
    }

    var body_buf: [4096]u8 = undefined;
    const body_reader = request.readerExpectNone(&body_buf);
    const body = try body_reader.readAlloc(allocator, @intCast(content_length));
    defer allocator.free(body);

    // Parse JSON.
    var parsed = std.json.parseFromSlice(TtsJsonRequest, allocator, body, .{ .ignore_unknown_fields = true }) catch {
        return sendJsonError(request, .bad_request, "Invalid JSON body", "invalid_request_error");
    };
    defer parsed.deinit();
    const tts_req = parsed.value;

    if (tts_req.input.len == 0) {
        return sendJsonError(request, .bad_request, "\"input\" field is required and must not be empty", "invalid_request_error");
    }

    const max_tokens = tts_req.max_tokens orelse 2048;

    // Acquire model and run TTS.
    const model = ctx.pool.acquire();
    defer ctx.pool.release(model);

    log.info("TTS: \"{s}\" voice=\"{s}\"", .{ tts_req.input, tts_req.voice });

    const result = pipeline.runTts(
        model, allocator, ctx.io, ctx.platform,
        tts_req.input, tts_req.voice, max_tokens, ctx.tokenizer,
    ) catch |err| {
        log.err("TTS pipeline error: {}", .{err});
        return sendJsonError(request, .internal_server_error, "TTS inference failed", "server_error");
    };
    defer if (result.samples.len > 0) allocator.free(result.samples);

    if (result.samples.len == 0) {
        return sendJsonError(request, .internal_server_error, "No audio generated", "server_error");
    }

    // Encode WAV and respond.
    const wav_bytes = try audio.encodeWav(allocator, result.samples, result.sample_rate);
    defer allocator.free(wav_bytes);

    log.info("TTS response: {} bytes WAV", .{wav_bytes.len});

    try request.respond(wav_bytes, .{
        .status = .ok,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "audio/wav" },
        },
    });
}

fn handleStt(request: *std.http.Server.Request, ctx: *ServerContext) !void {
    const allocator = ctx.allocator;

    // Extract headers before reading body (body read may invalidate header pointers).
    const content_length = request.head.content_length orelse {
        return sendJsonError(request, .length_required, "Content-Length required", "invalid_request_error");
    };
    if (content_length > max_request_body) {
        return sendJsonError(request, .payload_too_large, "Request body too large", "invalid_request_error");
    }
    const content_type = request.head.content_type orelse "audio/wav";
    const ct_copy = try allocator.dupe(u8, content_type);
    defer allocator.free(ct_copy);

    // Read body.
    var body_buf: [4096]u8 = undefined;
    const body_reader = request.readerExpectNone(&body_buf);
    const body = try body_reader.readAlloc(allocator, @intCast(content_length));
    defer allocator.free(body);

    var wav_bytes: []const u8 = undefined;

    if (std.mem.startsWith(u8, ct_copy, "audio/wav") or
        std.mem.startsWith(u8, ct_copy, "audio/wave") or
        std.mem.startsWith(u8, ct_copy, "application/octet-stream"))
    {
        wav_bytes = body;
    } else if (std.mem.startsWith(u8, ct_copy, "multipart/form-data")) {
        const boundary = extractBoundary(ct_copy) orelse {
            return sendJsonError(request, .bad_request, "Missing multipart boundary", "invalid_request_error");
        };
        wav_bytes = extractMultipartFile(body, boundary) orelse {
            return sendJsonError(request, .bad_request, "No file found in multipart body", "invalid_request_error");
        };
    } else {
        return sendJsonError(request, .unsupported_media_type, "Use audio/wav or multipart/form-data", "invalid_request_error");
    }

    // Decode WAV from bytes.
    var wav = audio.decodeWav(allocator, wav_bytes) catch {
        return sendJsonError(request, .bad_request, "Invalid WAV data", "invalid_request_error");
    };
    defer wav.deinit();

    // Acquire model and run STT.
    const model = ctx.pool.acquire();
    defer ctx.pool.release(model);

    log.info("STT: {} samples at {} Hz", .{ wav.samples.len, wav.sample_rate });

    const result = pipeline.runStt(
        model, allocator, ctx.io, ctx.platform,
        wav, 512, ctx.tokenizer,
    ) catch |err| {
        log.err("STT pipeline error: {}", .{err});
        return sendJsonError(request, .internal_server_error, "STT inference failed", "server_error");
    };
    defer allocator.free(result.text);

    // Build JSON response.
    const escaped = try jsonEscapeString(allocator, result.text);
    defer allocator.free(escaped);

    var resp_buf: [16384]u8 = undefined;
    const json = std.fmt.bufPrint(&resp_buf,
        \\{{"text":"{s}"}}
    , .{escaped}) catch {
        return sendJsonError(request, .internal_server_error, "Response too large", "server_error");
    };

    log.info("STT response: \"{s}\"", .{result.text});

    try request.respond(json, .{
        .status = .ok,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    });
}

// --- HTTP helpers ---

fn sendJsonError(
    request: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
    error_type: []const u8,
) !void {
    var buf: [1024]u8 = undefined;
    const json = std.fmt.bufPrint(&buf,
        \\{{"error":{{"message":"{s}","type":"{s}","code":{}}}}}
    , .{ message, error_type, @intFromEnum(status) }) catch
        \\{"error":{"message":"Internal error","type":"server_error","code":500}}
    ;

    try request.respond(json, .{
        .status = status,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    });
}

// --- JSON string escaping ---

fn jsonEscapeString(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    var result: std.ArrayList(u8) = try .initCapacity(allocator, s.len);
    errdefer result.deinit(allocator);

    for (s) |c| {
        switch (c) {
            '"' => try result.appendSlice(allocator, "\\\""),
            '\\' => try result.appendSlice(allocator, "\\\\"),
            '\n' => try result.appendSlice(allocator, "\\n"),
            '\r' => try result.appendSlice(allocator, "\\r"),
            '\t' => try result.appendSlice(allocator, "\\t"),
            else => {
                if (c < 0x20) {
                    var esc_buf: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&esc_buf, "\\u{x:0>4}", .{c}) catch unreachable;
                    try result.appendSlice(allocator, esc);
                } else {
                    try result.append(allocator, c);
                }
            },
        }
    }

    return result.toOwnedSlice(allocator);
}

// --- Multipart form-data parser ---

fn extractBoundary(content_type: []const u8) ?[]const u8 {
    const prefix = "boundary=";
    const idx = std.mem.indexOf(u8, content_type, prefix) orelse return null;
    var boundary = content_type[idx + prefix.len ..];

    // Remove quotes if present.
    if (boundary.len >= 2 and boundary[0] == '"') {
        boundary = boundary[1..];
        if (std.mem.indexOfScalar(u8, boundary, '"')) |end| {
            boundary = boundary[0..end];
        }
    }

    // Trim at semicolon or whitespace.
    if (std.mem.indexOfAny(u8, boundary, "; \t")) |end| {
        boundary = boundary[0..end];
    }

    return if (boundary.len > 0) boundary else null;
}

fn extractMultipartFile(body: []const u8, boundary: []const u8) ?[]const u8 {
    var search_buf: [256]u8 = undefined;
    const delimiter = std.fmt.bufPrint(&search_buf, "--{s}", .{boundary}) catch return null;

    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, body, pos, delimiter)) |part_start| {
        const after_delim = part_start + delimiter.len;
        if (after_delim >= body.len) break;

        // Skip CRLF after delimiter.
        var header_start = after_delim;
        if (header_start + 2 <= body.len and std.mem.eql(u8, body[header_start..][0..2], "\r\n")) {
            header_start += 2;
        } else if (header_start + 2 <= body.len and std.mem.eql(u8, body[header_start..][0..2], "--")) {
            break; // End marker.
        } else {
            pos = after_delim;
            continue;
        }

        // Find end of part headers (double CRLF).
        const headers_end = std.mem.indexOf(u8, body[header_start..], "\r\n\r\n") orelse {
            pos = after_delim;
            continue;
        };

        const headers = body[header_start..][0..headers_end];
        const content_start = header_start + headers_end + 4;

        // Check if this part has a filename (file upload) or name="file".
        if (std.mem.indexOf(u8, headers, "filename=") != null or
            std.mem.indexOf(u8, headers, "name=\"file\"") != null)
        {
            // Find the next boundary to determine content end.
            if (std.mem.indexOfPos(u8, body, content_start, delimiter)) |next_boundary| {
                var content_end = next_boundary;
                if (content_end >= 2 and std.mem.eql(u8, body[content_end - 2 ..][0..2], "\r\n")) {
                    content_end -= 2;
                }
                return body[content_start..content_end];
            }
        }

        pos = content_start;
    }

    return null;
}
