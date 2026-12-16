//! TF_FLASHNEXT_HEAD_MXFP8's CUDA load: shape models, routing, shard parity, the MXFP8 projection's own planes.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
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

/// BF16 rows [rows, cols] whose 32-input groups span 2^-20 to 2^4, signed, with zeros.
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

test "Flash Next MXFP8 head: of the CUDA shapes only qwen4_moe re-codes, as the 248320 x 2048 contract model" {
    const q = recode.model(geom.qwen4_moe);
    try t.expect(q.qwen4_35b);
    try t.expectEqual(@as(u64, memory.qwen4_35b.vocab), q.vocab);
    try t.expectEqual(@as(u64, memory.qwen4_35b.hidden), q.hidden);
    try t.expectEqual(@as(u64, 248320), q.vocab);
    try t.expectEqual(@as(u64, 2048), q.hidden);
    try t.expectEqual(head.Plan.mxfp8, try head.plan(true, q, .bf16, q.vocab, q.hidden));
    const big = recode.model(geom.flashnext);
    try t.expect(!big.qwen4_35b);
    try t.expectError(error.HeadMxfp8Shape, head.plan(true, big, .bf16, big.vocab, big.hidden));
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

test "Flash Next MXFP8 head: on routes only the admitted BF16 head to MXFP8, refusing the rest before any rows" {
    defer _ = env.unsetenv(shard_name);
    _ = env.unsetenv(shard_name);
    const w = try weights(512, 64, 5);
    defer a.free(w);
    const whole = bf16(w, 512, 64);
    const small: head.Model = .{ .qwen4_35b = true, .vocab = 512, .hidden = 64 };
    const r = try recode.route(true, small, whole, 1, 0);
    try t.expectEqual(head.Plan.mxfp8, r.plan);
    try same(whole, r.part);
    var other = small;
    other.qwen4_35b = false;
    try t.expectError(error.HeadMxfp8Shape, recode.route(true, other, whole, 1, 0));
    var short = small;
    short.vocab = 511;
    try t.expectError(error.HeadMxfp8Geometry, recode.route(true, short, whole, 1, 0));
    var narrow = small;
    narrow.vocab = 1024;
    narrow.hidden = 32;
    try t.expectError(error.HeadMxfp8Geometry, recode.route(true, narrow, bf16(w, 1024, 32), 1, 0));
    var flat = whole;
    flat.rank = 1;
    try t.expectError(error.HeadMxfp8Geometry, recode.route(true, small, flat, 1, 0));
    // the plan refuses first: a junk shard setting is never read for a head the flag cannot take
    _ = env.setenv(shard_name, "on", 1);
    try t.expectError(error.HeadMxfp8Shape, recode.route(true, other, whole, 2, 0));
    _ = env.setenv(shard_name, "1", 1);
    const half = try recode.route(true, small, whole, 2, 1);
    try t.expectEqual(head.Plan.mxfp8, half.plan);
    try same(try shards.shard(whole, 2, 1), half.part);
    try t.expectEqual(@as(usize, 256), half.part.dim(0));
}

test "Flash Next MXFP8 head: each rank's re-code is exactly its rows of the whole head's re-code" {
    const rows = 1024;
    const cols = 128;
    const w = try weights(rows, cols, 7);
    defer a.free(w);
    const whole = try recode.encode(a, w, rows, cols);
    defer whole.deinit(a);
    for ([_]usize{ 2, 4 }) |world| for (0..world) |rank| {
        const part = try shards.shard(bf16(w, rows, cols), world, rank);
        const c = try recode.encode(a, part.bytes, part.dim(0), cols);
        defer c.deinit(a);
        try t.expectEqualSlices(u8, whole.codes[rank * c.codes.len ..][0..c.codes.len], c.codes);
        try t.expectEqualSlices(u8, whole.scales[rank * c.scales.len ..][0..c.scales.len], c.scales);
        // each part's device bytes are the projection's own allocation for its rows
        const want = cuda.mxfp8.padded(part.dim(0)) * (cols + cols / cuda.mxfp8.group);
        try t.expectEqual(@as(u64, want), try head.mxfp8Bytes(part.dim(0), cols));
    };
}

/// A checkpoint that stores `planes` as an MXFP8 lm_head, the way the projection loader reads one.
const Stored = struct {
    w: Tensor,
    s: Tensor,

    pub fn tensor(self: *Stored, name: []const u8) !Tensor {
        if (std.mem.eql(u8, name, "language_model.lm_head.weight")) return self.w;
        if (std.mem.eql(u8, name, "language_model.lm_head.weight_scale")) return self.s;
        return error.MissingTensor;
    }
};

test "Flash Next MXFP8 head: the re-code enters projection.mxfp8 as a checkpoint MXFP8 head's planes do" {
    const rows = 130;
    const cols = 256;
    const w = try weights(rows, cols, 11);
    defer a.free(w);
    const c = try recode.encode(a, w, rows, cols);
    defer c.deinit(a);
    const p = recode.planes(c, rows, cols);
    try t.expect(p.w.is(.f8_e4m3, &.{ rows, cols }));
    try t.expect(p.s.is(.u8, &.{ rows, cols / head.group }));
    var store: Stored = .{ .w = p.w, .s = p.s };
    const loader = @import("cuda_projection_load.zig").NS(geom.qwen4_moe);
    var m = try loader.readMicro(a, &store, "language_model.lm_head");
    defer m.deinit(a);
    try t.expectEqual(@as(usize, rows), m.n);
    try t.expectEqual(@as(usize, cols), m.k);
    try t.expectEqualSlices(u8, c.codes, m.codes);
    try t.expectEqualSlices(u8, c.scales, m.scales);
    // the MTP draft head reads a stored MXFP8 head through this reader: the same BF16 rows as the re-code's
    const rows_bf16 = try loader.dequantRowsBf16(a, &store, "language_model.lm_head", rows, cols, null);
    defer a.free(rows_bf16);
    const direct = try @import("cuda_projection.zig").dequantMicroBf16(a, c.codes, c.scales, rows, cols, null);
    defer a.free(direct);
    try t.expectEqualSlices(u16, direct, rows_bf16);
    // lane prices are keyed by the head weight's mode, so a re-coded head never reuses the BF16 head's timings
    const cost = @import("cuda_lane_cost_cache.zig").NS(geom.qwen4_moe);
    const mx = cuda.mxfp8.weight(1, 2, rows, cols);
    const dense = cuda.modelopt.bf16Weight(1, rows, cols);
    try t.expect(cost.modeBit(mx) != cost.modeBit(dense));
    try t.expectEqual(@as(u32, @intCast(cuda.mxfp8.padded(rows))), mx.npad);
}

test "Flash Next MXFP8 head: the default load stays the pinned dense call, and the CUDA call site is not wired" {
    // the loader compiles in full: its upload and dense branches as the engine would call them
    _ = &recode.loadBf16;
    _ = &recode.project;
    const src = @embedFile("cuda_head_mxfp8.zig");
    const off = "if (r.plan != .mxfp8) return projection.dense(gpa, driver, r.part);";
    try t.expect(std.mem.count(u8, src, off) == 1);
    const rows = ".part = if (try shards.enabled()) try shards.shard(t, world, rank) else t";
    try t.expect(std.mem.count(u8, src, rows) == 1);
    // the pinned engine's BF16 head: the same shard expression, then the dense load route keeps when off
    const engine = @embedFile("cuda_prompt.zig");
    const sharded = "@import(\"cuda_head.zig\")";
    const dense = "@import(\"cuda_projection.zig\").dense(gpa, driver, ";
    const pinned = dense ++ "if (try " ++ sharded ++ ".enabled()) try " ++ sharded ++
        ".shard(head_tensor, world, rank) else head_tensor);";
    try t.expect(std.mem.count(u8, engine, pinned) == 1);
    // until that call site takes loadBf16, every start refuses 1 (env_validate), so 1 never loads BF16 silently
    try t.expect(std.mem.indexOf(u8, engine, "head_mxfp8") == null);
    const refuse = "try @import(\"head_mxfp8.zig\").startup();";
    try t.expect(std.mem.indexOf(u8, @embedFile("env_validate.zig"), refuse) != null);
}
