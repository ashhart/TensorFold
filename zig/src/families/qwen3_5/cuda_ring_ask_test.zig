//! What rank 0 asks a ring from the environment: TF_KV_SHARE as the prompt store parses it, and the families it serves.
const std = @import("std");
const ring = @import("cuda_ring.zig");

test "Qwen stage: TF_KV_SHARE unset, blank or 0 asks no pages of a ring; a count asks them" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const env = @import("sys").env;
    const name = "TF_KV_SHARE";
    const before = if (std.c.getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            std.testing.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    _ = env.unsetenv(name);
    try std.testing.expect(!ring.kvShare());
    for ([_][:0]const u8{ "", "0", " " }) |v| {
        _ = env.setenv(name, v, 1);
        try std.testing.expect(!ring.kvShare());
    }
    _ = env.setenv(name, "4", 1);
    try std.testing.expect(ring.kvShare());
}

test "Qwen stage: TF_STAGE_* on another CUDA family is refused by name on rank 0; this family and no ring pass" {
    const Other = struct {
        pub const Options = struct { context: usize };
    };
    try std.testing.expectStringStartsWith(ring.other(Other, true) orelse "", "a stage ring (TF_STAGE_*) serves qwen3_5");
    try std.testing.expect(ring.other(Other, false) == null);
    try std.testing.expect(ring.other(@import("cuda_native.zig"), true) == null);
}
