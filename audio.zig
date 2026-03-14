/// Audio I/O utilities — WAV file reading/writing, mel spectrogram, resampling.
///
/// Used by the STT pipeline for input audio preprocessing and
/// the TTS pipeline for output waveform writing.
///
/// WAV format: 44-byte RIFF header + raw PCM samples.
/// Supports 16-bit and 32-bit float PCM mono WAV files.

const std = @import("std");
const cfg = @import("config.zig");

/// WAV file header (44 bytes).
const WavHeader = extern struct {
    riff_id: [4]u8 = "RIFF".*,
    file_size: u32,
    wave_id: [4]u8 = "WAVE".*,
    fmt_id: [4]u8 = "fmt ".*,
    fmt_size: u32 = 16,
    audio_format: u16 = 1, // PCM
    num_channels: u16,
    sample_rate: u32,
    byte_rate: u32,
    block_align: u16,
    bits_per_sample: u16,
    data_id: [4]u8 = "data".*,
    data_size: u32,
};

pub const WavData = struct {
    samples: []f32,
    sample_rate: u32,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *WavData) void {
        self.allocator.free(self.samples);
    }
};

/// Read a 16-bit PCM WAV file and return f32 samples normalized to [-1, 1].
pub fn readWav(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !WavData {
    // Read entire file into memory for simple parsing.
    const file = try std.Io.Dir.openFile(.cwd(), io, path, .{});
    defer file.close(io);
    var read_buf: [4096]u8 = undefined;
    var reader = file.reader(io, &read_buf);
    const file_data = try reader.interface.readAlloc(allocator, try file.length(io));
    defer allocator.free(file_data);

    if (file_data.len < @sizeOf(WavHeader)) return error.InvalidWavFile;

    var header: WavHeader = undefined;
    @memcpy(std.mem.asBytes(&header), file_data[0..@sizeOf(WavHeader)]);

    if (!std.mem.eql(u8, &header.riff_id, "RIFF") or
        !std.mem.eql(u8, &header.wave_id, "WAVE") or
        !std.mem.eql(u8, &header.fmt_id, "fmt "))
    {
        return error.InvalidWavFile;
    }

    // Find the data chunk by scanning past the fmt header.
    var pos: usize = 12; // after RIFF header (12 bytes)
    var data_offset: usize = 0;
    var data_size: u32 = 0;
    while (pos + 8 <= file_data.len) {
        const chunk_id = file_data[pos..][0..4];
        const chunk_size = std.mem.readInt(u32, file_data[pos + 4 ..][0..4], .little);

        if (std.mem.eql(u8, chunk_id, "fmt ")) {
            // Re-read fmt chunk to get audio_format, bits_per_sample, etc.
            if (pos + 8 + chunk_size <= file_data.len and chunk_size >= 16) {
                @memcpy(std.mem.asBytes(&header.audio_format), file_data[pos + 8 ..][0..2]);
                @memcpy(std.mem.asBytes(&header.num_channels), file_data[pos + 10 ..][0..2]);
                @memcpy(std.mem.asBytes(&header.sample_rate), file_data[pos + 12 ..][0..4]);
                @memcpy(std.mem.asBytes(&header.bits_per_sample), file_data[pos + 22 ..][0..2]);
            }
        } else if (std.mem.eql(u8, chunk_id, "data")) {
            data_size = chunk_size;
            data_offset = pos + 8;
            break;
        }
        pos += 8 + chunk_size;
        // Chunks are word-aligned
        if (chunk_size % 2 != 0) pos += 1;
    }

    if (data_offset == 0) return error.InvalidWavFile;
    if (header.audio_format != 1) return error.UnsupportedFormat; // Only PCM
    if (header.num_channels != 1) return error.UnsupportedFormat; // Only mono

    const bytes_per_sample = header.bits_per_sample / 8;
    const num_samples = data_size / bytes_per_sample;
    const samples = try allocator.alloc(f32, num_samples);
    errdefer allocator.free(samples);

    const pcm_data = file_data[data_offset..][0..data_size];

    if (header.bits_per_sample == 16) {
        for (0..num_samples) |i| {
            const sample = std.mem.readInt(i16, pcm_data[i * 2 ..][0..2], .little);
            samples[i] = @as(f32, @floatFromInt(sample)) / 32768.0;
        }
    } else if (header.bits_per_sample == 32) {
        for (0..num_samples) |i| {
            const bits = std.mem.readInt(u32, pcm_data[i * 4 ..][0..4], .little);
            samples[i] = @as(f32, @bitCast(bits));
        }
    } else {
        return error.UnsupportedFormat;
    }

    return .{
        .samples = samples,
        .sample_rate = header.sample_rate,
        .allocator = allocator,
    };
}

/// Write f32 samples as a 16-bit PCM mono WAV file.
pub fn writeWav(io: std.Io, path: []const u8, samples: []const f32, sample_rate: u32) !void {
    const num_samples: u32 = @intCast(samples.len);
    const data_size = num_samples * 2; // 16-bit = 2 bytes per sample

    const header: WavHeader = .{
        .file_size = 36 + data_size,
        .num_channels = 1,
        .sample_rate = sample_rate,
        .byte_rate = sample_rate * 2,
        .block_align = 2,
        .bits_per_sample = 16,
        .data_size = data_size,
    };

    const file = try std.Io.Dir.createFile(.cwd(), io, path, .{});
    defer file.close(io);

    var write_buf: [4096]u8 = undefined;
    var writer = file.writer(io, &write_buf);

    try writer.interface.writeAll(std.mem.asBytes(&header));

    // Convert f32 to i16 and write.
    var buf: [2048]i16 = undefined;
    var offset: usize = 0;
    while (offset < samples.len) {
        const chunk_size = @min(buf.len, samples.len - offset);
        for (0..chunk_size) |i| {
            const clamped = @max(-1.0, @min(1.0, samples[offset + i]));
            buf[i] = @intFromFloat(clamped * 32767.0);
        }
        try writer.interface.writeAll(std.mem.sliceAsBytes(buf[0..chunk_size]));
        offset += chunk_size;
    }
    try writer.interface.flush();
}

/// Encode f32 samples as a 16-bit PCM mono WAV byte buffer.
pub fn encodeWav(allocator: std.mem.Allocator, samples: []const f32, sample_rate: u32) ![]u8 {
    const num_samples: u32 = @intCast(samples.len);
    const data_size = num_samples * 2;

    const header: WavHeader = .{
        .file_size = 36 + data_size,
        .num_channels = 1,
        .sample_rate = sample_rate,
        .byte_rate = sample_rate * 2,
        .block_align = 2,
        .bits_per_sample = 16,
        .data_size = data_size,
    };

    const total_size: usize = @sizeOf(WavHeader) + data_size;
    var buf = try std.ArrayList(u8).initCapacity(allocator, total_size);
    errdefer buf.deinit(allocator);

    buf.appendSlice(allocator, std.mem.asBytes(&header)) catch unreachable;

    for (samples) |s| {
        const clamped = @max(-1.0, @min(1.0, s));
        const sample_i16: i16 = @intFromFloat(clamped * 32767.0);
        buf.appendSlice(allocator, std.mem.asBytes(&sample_i16)) catch unreachable;
    }

    return buf.toOwnedSlice(allocator);
}

/// Decode a WAV byte buffer into f32 samples (in-memory, no file I/O).
pub fn decodeWav(allocator: std.mem.Allocator, data: []const u8) !WavData {
    if (data.len < @sizeOf(WavHeader)) return error.InvalidWavFile;

    var header: WavHeader = undefined;
    @memcpy(std.mem.asBytes(&header), data[0..@sizeOf(WavHeader)]);

    if (!std.mem.eql(u8, &header.riff_id, "RIFF") or
        !std.mem.eql(u8, &header.wave_id, "WAVE") or
        !std.mem.eql(u8, &header.fmt_id, "fmt "))
    {
        return error.InvalidWavFile;
    }

    // Find data chunk by scanning past fmt header.
    var pos: usize = 12;
    var data_offset: usize = 0;
    var data_size: u32 = 0;
    while (pos + 8 <= data.len) {
        const chunk_id = data[pos..][0..4];
        const chunk_size = std.mem.readInt(u32, data[pos + 4 ..][0..4], .little);

        if (std.mem.eql(u8, chunk_id, "fmt ")) {
            if (pos + 8 + chunk_size <= data.len and chunk_size >= 16) {
                @memcpy(std.mem.asBytes(&header.audio_format), data[pos + 8 ..][0..2]);
                @memcpy(std.mem.asBytes(&header.num_channels), data[pos + 10 ..][0..2]);
                @memcpy(std.mem.asBytes(&header.sample_rate), data[pos + 12 ..][0..4]);
                @memcpy(std.mem.asBytes(&header.bits_per_sample), data[pos + 22 ..][0..2]);
            }
        } else if (std.mem.eql(u8, chunk_id, "data")) {
            data_size = chunk_size;
            data_offset = pos + 8;
            break;
        }
        pos += 8 + chunk_size;
        if (chunk_size % 2 != 0) pos += 1;
    }

    if (data_offset == 0) return error.InvalidWavFile;
    if (header.audio_format != 1) return error.UnsupportedFormat;
    if (header.num_channels != 1) return error.UnsupportedFormat;

    const bytes_per_sample = header.bits_per_sample / 8;
    const num_samples = data_size / bytes_per_sample;
    const samples = try allocator.alloc(f32, num_samples);
    errdefer allocator.free(samples);

    const pcm_data = data[data_offset..][0..data_size];

    if (header.bits_per_sample == 16) {
        for (0..num_samples) |i| {
            const sample = std.mem.readInt(i16, pcm_data[i * 2 ..][0..2], .little);
            samples[i] = @as(f32, @floatFromInt(sample)) / 32768.0;
        }
    } else if (header.bits_per_sample == 32) {
        for (0..num_samples) |i| {
            const bits = std.mem.readInt(u32, pcm_data[i * 4 ..][0..4], .little);
            samples[i] = @as(f32, @bitCast(bits));
        }
    } else {
        return error.UnsupportedFormat;
    }

    return .{
        .samples = samples,
        .sample_rate = header.sample_rate,
        .allocator = allocator,
    };
}

// --- Mel Spectrogram ---

pub const MelResult = struct {
    /// Row-major (n_frames, n_mels) mel spectrogram data.
    data: []f32,
    n_frames: u32,
    n_mels: u32,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *MelResult) void {
        self.allocator.free(self.data);
    }
};

/// Compute normalized log-mel spectrogram on host (CPU).
/// Input: f32 samples at 16kHz (mono).
/// Output: (n_frames, n_mels) per-feature normalized log-mel spectrogram.
pub fn melSpectrogram(allocator: std.mem.Allocator, samples: []const f32, pp: cfg.PreprocessorConfig) !MelResult {
    const sample_rate_f: f32 = @floatFromInt(pp.sample_rate);
    const win_length: usize = @intFromFloat(pp.window_size * sample_rate_f);
    const hop_length: usize = @intFromFloat(pp.window_stride * sample_rate_f);
    const n_fft: usize = @intCast(pp.n_fft);
    const n_mels: usize = @intCast(pp.features);
    const n_freq: usize = n_fft / 2 + 1;

    if (samples.len < win_length) return error.AudioTooShort;

    // Pre-emphasis (coeff = 0.97)
    const preemph = try allocator.alloc(f32, samples.len);
    defer allocator.free(preemph);
    preemph[0] = samples[0];
    for (1..samples.len) |i| {
        preemph[i] = samples[i] - 0.97 * samples[i - 1];
    }

    // Generate Hann window
    const window = try generateHannWindow(allocator, win_length);
    defer allocator.free(window);

    // Generate Slaney-normalized mel filterbank
    const mel_fb = try generateMelFilterbank(allocator, n_fft, n_mels, pp.sample_rate);
    defer allocator.free(mel_fb);

    // Frame count
    const n_frames: usize = (samples.len - win_length) / hop_length + 1;

    // Allocate output (n_frames x n_mels)
    const mel_data = try allocator.alloc(f32, n_frames * n_mels);

    // FFT scratch buffers
    var fft_re: [512]f32 = undefined;
    var fft_im: [512]f32 = undefined;
    var power_spec: [257]f32 = undefined;

    // Process each frame
    for (0..n_frames) |frame_idx| {
        const start = frame_idx * hop_length;

        // Apply window and zero-pad to n_fft
        @memset(&fft_re, 0);
        @memset(&fft_im, 0);
        for (0..win_length) |i| {
            fft_re[i] = preemph[start + i] * window[i];
        }

        // FFT
        fft512(&fft_re, &fft_im);

        // Power spectrum: |X(f)|^2
        for (0..n_freq) |f| {
            power_spec[f] = fft_re[f] * fft_re[f] + fft_im[f] * fft_im[f];
        }

        // Mel filterbank: (n_mels, n_freq) @ power_spec → (n_mels,)
        for (0..n_mels) |m| {
            var sum: f32 = 0;
            for (0..n_freq) |f| {
                sum += mel_fb[m * n_freq + f] * power_spec[f];
            }
            // Log compression with floor
            mel_data[frame_idx * n_mels + m] = @log(@max(sum, 1e-10));
        }
    }

    // Per-feature normalization: (x - mean) / (std + eps) per mel bin
    for (0..n_mels) |m| {
        var sum: f32 = 0;
        for (0..n_frames) |f| {
            sum += mel_data[f * n_mels + m];
        }
        const mean = sum / @as(f32, @floatFromInt(n_frames));

        var var_sum: f32 = 0;
        for (0..n_frames) |f| {
            const diff = mel_data[f * n_mels + m] - mean;
            var_sum += diff * diff;
        }
        const std_dev = @sqrt(var_sum / @as(f32, @floatFromInt(n_frames))) + 1e-5;

        for (0..n_frames) |f| {
            mel_data[f * n_mels + m] = (mel_data[f * n_mels + m] - mean) / std_dev;
        }
    }

    return .{
        .data = mel_data,
        .n_frames = @intCast(n_frames),
        .n_mels = @intCast(n_mels),
        .allocator = allocator,
    };
}

fn generateHannWindow(allocator: std.mem.Allocator, length: usize) ![]f32 {
    const window = try allocator.alloc(f32, length);
    const n: f32 = @floatFromInt(length - 1);
    for (0..length) |i| {
        const t: f32 = @floatFromInt(i);
        window[i] = 0.5 * (1.0 - @cos(2.0 * std.math.pi * t / n));
    }
    return window;
}

fn hzToMel(hz: f32) f32 {
    return 2595.0 * @log(1.0 + hz / 700.0) / @log(10.0);
}

fn melToHz(mel: f32) f32 {
    return 700.0 * (@exp(mel / 2595.0 * @log(10.0)) - 1.0);
}

/// Generate Slaney-normalized mel filterbank matrix (n_mels x n_freq).
fn generateMelFilterbank(allocator: std.mem.Allocator, n_fft: usize, n_mels: usize, sample_rate: u32) ![]f32 {
    const n_freq = n_fft / 2 + 1;
    const fmax: f32 = @as(f32, @floatFromInt(sample_rate)) / 2.0;
    const fmin: f32 = 0.0;

    const mel_min = hzToMel(fmin);
    const mel_max = hzToMel(fmax);

    // n_mels + 2 evenly spaced mel-scale points, converted back to Hz
    const n_points = n_mels + 2;
    const mel_points = try allocator.alloc(f32, n_points);
    defer allocator.free(mel_points);

    for (0..n_points) |i| {
        const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_points - 1));
        mel_points[i] = melToHz(mel_min + t * (mel_max - mel_min));
    }

    // FFT bin frequencies
    const fft_freqs = try allocator.alloc(f32, n_freq);
    defer allocator.free(fft_freqs);
    for (0..n_freq) |i| {
        fft_freqs[i] = @as(f32, @floatFromInt(i)) * @as(f32, @floatFromInt(sample_rate)) / @as(f32, @floatFromInt(n_fft));
    }

    // Build triangular filterbank with Slaney normalization
    const fb = try allocator.alloc(f32, n_mels * n_freq);
    @memset(fb, 0);

    for (0..n_mels) |m| {
        const f_lower = mel_points[m];
        const f_center = mel_points[m + 1];
        const f_upper = mel_points[m + 2];
        const slaney_norm = 2.0 / (f_upper - f_lower);

        for (0..n_freq) |f| {
            const freq = fft_freqs[f];
            if (freq >= f_lower and freq <= f_center and f_center > f_lower) {
                fb[m * n_freq + f] = slaney_norm * (freq - f_lower) / (f_center - f_lower);
            } else if (freq > f_center and freq <= f_upper and f_upper > f_center) {
                fb[m * n_freq + f] = slaney_norm * (f_upper - freq) / (f_upper - f_center);
            }
        }
    }

    return fb;
}

/// Radix-2 DIT FFT, in-place, N=512.
fn fft512(re: *[512]f32, im: *[512]f32) void {
    const n: usize = 512;
    const log_n: u5 = 9;

    // Bit-reversal permutation
    for (0..n) |i| {
        const j = bitReverse(i, log_n);
        if (i < j) {
            std.mem.swap(f32, &re[i], &re[j]);
            std.mem.swap(f32, &im[i], &im[j]);
        }
    }

    // Butterfly stages
    var size: usize = 2;
    while (size <= n) : (size *= 2) {
        const half = size / 2;
        const angle_step: f32 = -2.0 * std.math.pi / @as(f32, @floatFromInt(size));
        var block: usize = 0;
        while (block < n) : (block += size) {
            for (0..half) |k| {
                const angle = angle_step * @as(f32, @floatFromInt(k));
                const wr = @cos(angle);
                const wi = @sin(angle);
                const even = block + k;
                const odd = block + k + half;
                const tr = wr * re[odd] - wi * im[odd];
                const ti = wr * im[odd] + wi * re[odd];
                re[odd] = re[even] - tr;
                im[odd] = im[even] - ti;
                re[even] = re[even] + tr;
                im[even] = im[even] + ti;
            }
        }
    }
}

fn bitReverse(n: usize, bits: u5) usize {
    var reversed: usize = 0;
    var val = n;
    for (0..@as(usize, bits)) |_| {
        reversed = (reversed << 1) | (val & 1);
        val >>= 1;
    }
    return reversed;
}

/// Simple linear resampling from src_rate to dst_rate.
pub fn resample(allocator: std.mem.Allocator, samples: []const f32, src_rate: u32, dst_rate: u32) ![]f32 {
    if (src_rate == dst_rate) {
        const out = try allocator.alloc(f32, samples.len);
        @memcpy(out, samples);
        return out;
    }

    const ratio = @as(f64, @floatFromInt(dst_rate)) / @as(f64, @floatFromInt(src_rate));
    const out_len: usize = @intFromFloat(@as(f64, @floatFromInt(samples.len)) * ratio);
    const out = try allocator.alloc(f32, out_len);

    for (0..out_len) |i| {
        const src_pos = @as(f64, @floatFromInt(i)) / ratio;
        const idx = @as(usize, @intFromFloat(src_pos));
        const frac: f32 = @floatCast(src_pos - @as(f64, @floatFromInt(idx)));

        if (idx + 1 < samples.len) {
            out[i] = samples[idx] * (1.0 - frac) + samples[idx + 1] * frac;
        } else if (idx < samples.len) {
            out[i] = samples[idx];
        } else {
            out[i] = 0.0;
        }
    }

    return out;
}
