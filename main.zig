const std = @import("std");
const zml = @import("zml");

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    // Initialize platform (auto-detects CPU/CUDA/etc.)
    var platform: *zml.Platform = try .auto(allocator, init.io, .{});
    defer platform.deinit(allocator);

    std.log.info("Running on: {f}", .{platform.fmtVerbose()});
}
