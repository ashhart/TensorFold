// Standalone native CUDA server entrypoint module for Mistral 5 Nano (NemoChonk).
const std = @import("std");
const api = @import("engine_api");
const inner = @import("cuda/serve_engine.zig");
pub const backends = inner.backends;
pub const families = inner.families;
pub const serves = inner.serves;
pub const chip = inner.chip;
pub const refusal = inner.refusal;
pub const open = inner.open;
pub const follow = inner.follow;

test "cuda_serve exports follow with server/engines.zig signature and refuses unsupported rank args" {
    comptime {
        if (!@hasDecl(@This(), "follow")) @compileError("cuda_serve must export follow for server/engines.zig");
        const FollowFn = *const fn (std.mem.Allocator, std.mem.Allocator, std.Io, api.Open, *[]const u8) anyerror!bool;
        const follow_fn: FollowFn = &follow;
        _ = follow_fn;
        const OpenFn = *const fn (std.mem.Allocator, std.mem.Allocator, std.Io, api.Open, *[]const u8) anyerror!?api.Opened;
        const open_fn: OpenFn = &open;
        _ = open_fn;
    }
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    const bad_family = try follow(arena.allocator(), std.testing.allocator, std.testing.io, .{
        .dir = "/nonexistent",
        .model_type = "qwen3_5",
        .tp = 2,
        .rank = 1,
    }, &problem);
    try std.testing.expect(!bad_family);
    try std.testing.expect(std.mem.indexOf(u8, problem, "mistral_large5") != null);

    problem = "";
    const bad_rank = try follow(arena.allocator(), std.testing.allocator, std.testing.io, .{
        .dir = "/nonexistent",
        .model_type = "nemochonk",
        .tp = 2,
        .rank = 2,
    }, &problem);
    try std.testing.expect(!bad_rank);
    try std.testing.expect(std.mem.indexOf(u8, problem, "--rank") != null);

    problem = "";
    const bad_tp = try follow(arena.allocator(), std.testing.allocator, std.testing.io, .{
        .dir = "/nonexistent",
        .model_type = "nemochonk",
        .tp = 4,
        .rank = 1,
    }, &problem);
    try std.testing.expect(!bad_tp);
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp") != null);

    problem = "";
    const ok_drafter = try follow(arena.allocator(), std.testing.allocator, std.testing.io, .{
        .dir = "",
        .model_type = "mistral_large5",
        .tp = 2,
        .rank = 1,
        .drafts = true,
        .drafter = "/tmp/dflash2",
    }, &problem);
    try std.testing.expect(!ok_drafter);
    try std.testing.expect(std.mem.indexOf(u8, problem, "--drafter") != null);
}

test {
    _ = inner;
}
