//! TF_FLASHNEXT_HEAD_MXFP8 CUDA load contract: exact dense BF16 routing, shard parity, and zero-lossy refusal.
const std = @import("std");
const core = @import("core");
const env = @import("sys").env;
const head = @import("head_mxfp8.zig");
const recode = @import("cuda_head_mxfp8.zig");
const shards = @import("cuda_head.zig");
const geom = @import("cuda_shape.zig");
const memory = @import("flashnext_memory").shape;
const Tensor = core.safetensors.Tensor;
const t = std.testing;
const a = t.allocator;

const shard_name = "TF_FLASHNEXT_SHARD_HEAD";

fn weights(rows: usize, cols: usize, seed: u64) ![]u8 {
    const out = try a.alloc(u8, rows * cols * 2);
    var g = std.Random.SplitMix64.init(seed);
    for (0..rows * cols) |i| {
        const r = g.next();
        const exp: i32 = @as(i32, @intCast((i / 32 + r % 3) % 25)) - 20;
        var v = std.math.ldexp(@as(f32, @floatFromInt(r % 1000)) / 999.0, exp);
        if (r % 13 == 0) v = 0;
        if (r & 0x200 != 0) v = -v;
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little);
    }
    return out;
}

fn bf16(bytes: []const u8, rows: usize, cols: usize) Tensor {
    return .{ .dtype = .bf16, .rank = 2, .shape = .{ rows, cols, 0, 0, 0 }, .bytes = bytes };
}

fn same(x: Tensor, y: Tensor) !void {
    try t.expectEqual(x.dtype, y.dtype);
    try t.expectEqual(x.rank, y.rank);
    try t.expectEqualSlices(usize, &x.shape, &y.shape);
    try t.expectEqual(x.bytes.ptr, y.bytes.ptr);
    try t.expectEqual(x.bytes.len, y.bytes.len);
}

test "Flash Next MXFP8 head: CUDA shapes keep exact BF16 load when off and refuse runtime re-code when on" {
    const q = recode.model(geom.qwen4_moe);
    try t.expect(q.qwen4_35b);
    try t.expectEqual(@as(u64, memory.qwen4_35b.vocab), q.vocab);
    try t.expectEqual(@as(u64, memory.qwen4_35b.hidden), q.hidden);
    try t.expectEqual(@as(u64, 248320), q.vocab);
    try t.expectEqual(@as(u64, 2048), q.hidden);
    try t.expectError(error.HeadMxfp8Refused, head.plan(true, q, .bf16, q.vocab, q.hidden));
    const big = recode.model(geom.flashnext);
    try t.expect(!big.qwen4_35b);
    try t.expectError(error.HeadMxfp8Refused, head.plan(true, big, .bf16, big.vocab, big.hidden));
    try t.expectEqual(head.Plan.bf16, try head.plan(false, big, .bf16, big.vocab, big.hidden));
}

test "Flash Next MXFP8 head: off routes every BF16 head to the dense load with the engine's own rows" {
    defer _ = env.unsetenv(shard_name);
    _ = env.unsetenv(shard_name);
    const w = try weights(512, 64, 3);
    defer a.free(w);
    const whole = bf16(w, 512, 64);
    const small: head.Model = .{ .qwen4_35b = true, .vocab = 512, .hidden = 64 };
    const other: head.Model = .{ .qwen4_35b = false, .vocab = 512, .hidden = 64 };
    const odd: head.Model = .{ .qwen4_35b = true, .vocab = 7, .hidden = 32 };
    for ([_]head.Model{ small, other, odd }) |m| {
        const r = try recode.route(false, m, whole, 1, 0);
        try t.expectEqual(head.Plan.bf16, r.plan);
        try same(whole, r.part);
    }
    var flat = whole;
    flat.rank = 1;
    try t.expectEqual(head.Plan.bf16, (try recode.route(false, small, flat, 1, 0)).plan);
    // TF_FLASHNEXT_SHARD_HEAD=1: the rows the pinned expression keeps, and its own refusals
    _ = env.setenv(shard_name, "1", 1);
    for ([_]usize{ 2, 4 }) |world| for (0..world) |rank| {
        const r = try recode.route(false, small, whole, world, rank);
        try t.expectEqual(head.Plan.bf16, r.plan);
        try same(try shards.shard(whole, world, rank), r.part);
    };
    try t.expectError(error.BadHeadSharding, recode.route(false, small, whole, 1, 0));
    try t.expectError(error.BadHeadSharding, recode.route(false, small, whole, 2, 2));
    _ = env.setenv(shard_name, "on", 1);
    try t.expectError(error.InvalidEnvironment, recode.route(false, small, whole, 2, 0));
}

test "Flash Next MXFP8 head: on refuses before reading shard settings or rows" {
    defer _ = env.unsetenv(shard_name);
    _ = env.unsetenv(shard_name);
    const w = try weights(512, 64, 5);
    defer a.free(w);
    const whole = bf16(w, 512, 64);
    const small: head.Model = .{ .qwen4_35b = true, .vocab = 512, .hidden = 64 };
    try t.expectError(error.HeadMxfp8Refused, recode.route(true, small, whole, 1, 0));
    _ = env.setenv(shard_name, "on", 1);
    try t.expectError(error.HeadMxfp8Refused, recode.route(true, small, whole, 2, 0));
}

test "Flash Next MXFP8 head: the default load stays the pinned dense call, and startup always refuses 1" {
    _ = &recode.loadBf16;
    const src = @embedFile("cuda_head_mxfp8.zig");
    const rows = ".part = if (try shards.enabled()) try shards.shard(t, world, rank) else t";
    try t.expect(std.mem.count(u8, src, rows) == 1);
    const engine = @embedFile("cuda_prompt.zig");
    const sharded = "@import(\"cuda_head.zig\")";
    const dense = "@import(\"cuda_projection.zig\").dense(gpa, driver, ";
    const pinned = dense ++ "if (try " ++ sharded ++ ".enabled()) try " ++ sharded ++
        ".shard(head_tensor, world, rank) else head_tensor);";
    try t.expect(std.mem.count(u8, engine, pinned) == 1);
    try t.expect(std.mem.indexOf(u8, engine, "head_mxfp8") == null);
    const refuse = "try @import(\"head_mxfp8.zig\").startup();";
    try t.expect(std.mem.indexOf(u8, @embedFile("env_validate.zig"), refuse) != null);
}
