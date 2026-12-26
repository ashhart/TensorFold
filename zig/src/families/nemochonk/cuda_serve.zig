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

test "cuda_serve refuses uneven TP vocab geometry before collective setup" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();

    var odd_tmp = t.tmpDir(.{});
    defer odd_tmp.cleanup();
    var even_tmp = t.tmpDir(.{});
    defer even_tmp.cleanup();

    const odd_params =
        \\{"dim":3072,"n_layers":2,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,
        \\"vocab_size":262145,"hybrid_layer_pattern":"M-",
        \\"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3}}
    ;
    const even_params =
        \\{"dim":3072,"n_layers":2,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,
        \\"vocab_size":262144,"hybrid_layer_pattern":"M-",
        \\"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3}}
    ;
    try odd_tmp.dir.writeFile(t.io, .{ .sub_path = "params.json", .data = odd_params });
    try even_tmp.dir.writeFile(t.io, .{ .sub_path = "params.json", .data = even_params });
    const odd_dir = try odd_tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(odd_dir);
    const even_dir = try even_tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(even_dir);

    var problem: []const u8 = "";
    const opened_odd = try open(arena.allocator(), t.allocator, t.io, .{
        .dir = odd_dir,
        .model_type = "nemochonk",
        .tp = 2,
        .rank = 0,
    }, &problem);
    try t.expect(opened_odd == null);
    try t.expect(std.mem.indexOf(u8, problem, "vocab_size") != null);

    problem = "";
    const followed_odd = try follow(arena.allocator(), t.allocator, t.io, .{
        .dir = odd_dir,
        .model_type = "nemochonk",
        .tp = 2,
        .rank = 1,
    }, &problem);
    try t.expect(!followed_odd);
    try t.expect(std.mem.indexOf(u8, problem, "vocab_size") != null);

    if (std.c.getenv("NCCL_COMM_ID") == null) {
        problem = "";
        const opened_even = try open(arena.allocator(), t.allocator, t.io, .{
            .dir = even_dir,
            .model_type = "nemochonk",
            .tp = 2,
            .rank = 0,
        }, &problem);
        try t.expect(opened_even == null);
        try t.expect(std.mem.indexOf(u8, problem, "NCCL_COMM_ID") != null);

        problem = "";
        const followed_even = try follow(arena.allocator(), t.allocator, t.io, .{
            .dir = even_dir,
            .model_type = "nemochonk",
            .tp = 2,
            .rank = 1,
        }, &problem);
        try t.expect(!followed_even);
        try t.expect(std.mem.indexOf(u8, problem, "NCCL_COMM_ID") != null);
    }
}

test {
    _ = inner;
}
