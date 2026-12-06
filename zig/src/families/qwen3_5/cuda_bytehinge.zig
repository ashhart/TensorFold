//! ByteHinge stores Qwen's BF16 embedding by row, preserving sign, exponent, mantissa and exceptional bit patterns.

// Copyright 2026 Maharajahu. SPDX-License-Identifier: Apache-2.0
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const geometry = @import("cuda_geometry.zig");
const modelopt = @import("cuda_modelopt.zig");

const width = 5120;
pub const vocab = 248320;
const groups = width / 8;
const row_bytes = width * 2;
pub const raw_bytes = vocab * row_bytes;
const Descriptor = extern struct { offset16: u32, info: u32 };
pub const directory_bytes = vocab * @sizeOf(Descriptor);
const Choice = struct { tag: u2, exceptions: u32, bytes: usize };

fn staging(stage_bytes: usize) !struct { rows: usize, restore_offset: usize } {
    const rows: usize = @min(4096, stage_bytes / (2 * row_bytes));
    if (rows == 0) return error.RowShape;
    return .{ .rows = rows, .restore_offset = rows * row_bytes };
}

pub fn supported(g: geometry.Geometry) bool {
    return g.whole == 0 and g.arith == .qwen and g.loop == null and g.embeds and !g.tied and geometry.dense27(g) and
        g.vocab == vocab and g.bits.embed == 16 and g.kinds.modelopt and !g.kinds.ct and modelopt.hasNvfp4(g);
}

fn choose(bad3: u32, bad4: u32) Choice {
    var best: Choice = .{ .tag = 0, .exceptions = 0, .bytes = row_bytes };
    for ([_]u32{ bad3, bad4 }, 3..) |exceptions, bits| {
        const bytes = std.mem.alignForward(usize, width + groups * bits + 4 * exceptions, 16);
        if (bytes < best.bytes) best = .{ .tag = @intCast(bits - 2), .exceptions = exceptions, .bytes = bytes };
    }
    return best;
}

fn rowChoice(words: []align(1) const u16) Choice {
    const V = @Vector(32, u16);
    var bad3: u32 = 0;
    var bad4: u32 = 0;
    var i: usize = 0;
    while (i < width) : (i += 32) {
        const values: V = words[i..][0..32].*;
        const exponents = (values >> @splat(7)) & @as(V, @splat(255));
        const outside3: u32 = @bitCast(exponents -% @as(V, @splat(115)) >= @as(V, @splat(8)));
        const outside4: u32 = @bitCast(exponents -% @as(V, @splat(108)) >= @as(V, @splat(16)));
        bad3 += @popCount(outside3);
        bad4 += @popCount(outside4);
    }
    return choose(bad3, bad4);
}

pub const Plan = struct {
    directory: []Descriptor,
    heap_bytes: usize,

    pub fn bytes(p: Plan) usize {
        return p.heap_bytes + directory_bytes;
    }

    pub fn release(gpa: std.mem.Allocator, plan: *?Plan) void {
        if (plan.*) |p| gpa.free(p.directory);
        plan.* = null;
    }

    pub fn init(gpa: std.mem.Allocator, g: geometry.Geometry, ck: *core.Checkpoint, host: bool, enabled: bool) !?Plan {
        if (!enabled) return null;
        if (!supported(g)) return error.ByteHingeNeedsUntiedQwen27ModelOptNvfp4;
        if (host) return error.ByteHingeNeedsDeviceEmbedding;
        const table = try ck.expect(modelopt.prefix ++ "embed_tokens.weight", .bf16, &.{ vocab, width });
        const words = std.mem.bytesAsSlice(u16, table.bytes);
        const directory = try gpa.alloc(Descriptor, vocab);
        errdefer gpa.free(directory);
        var offset: usize = 0;
        for (directory, 0..) |*desc, i| {
            const row = rowChoice(words[i * width ..][0..width]);
            desc.* = .{ .offset16 = @intCast(offset / 16), .info = (@as(u32, row.tag) << 30) | row.exceptions };
            offset += row.bytes;
        }
        const p: Plan = .{ .directory = directory, .heap_bytes = std.mem.alignForward(usize, offset, 256) };
        if (p.bytes() >= raw_bytes) {
            gpa.free(directory);
            return null;
        }
        return p;
    }

    /// Pack and check every row on the GPU before the first lookup; use the loader's existing device staging buffer.
    pub fn upload(p: Plan, e: anytype, raw: []const u8, stage: cuda.DeviceBuffer) !Storage {
        const scratch = try staging(stage.len);
        if (raw.len != raw_bytes) return error.RowShape;
        const heap = try e.alloc(p.bytes());
        const index = heap + p.heap_bytes;
        try e.arena.upload(index - e.arena.ptr, std.mem.sliceAsBytes(p.directory));
        const module = e.mo.?.embed.mod;
        const pack = try module.function("bh_embed_pack");
        const restore = try module.function("bh_embed_restore");
        const equal = try module.function("bh_embed_equal");
        var mismatches = try cuda.DeviceBuffer.alloc(e.d, @sizeOf(u32));
        defer mismatches.free();
        try mismatches.fill32(0, e.stream.handle);
        var first: usize = 0;
        while (first < vocab) {
            const n: usize = @min(scratch.rows, vocab - first);
            const size = n * row_bytes;
            const restored = stage.ptr + scratch.restore_offset;
            const start: u32 = @intCast(first);
            try stage.upload(0, raw[first * row_bytes ..][0..size]);
            try e.run(pack, .{ n, 1, 1 }, .{ 256, 1, 1 }, .{ stage.ptr, heap, index, start, mismatches.ptr });
            try e.run(restore, .{ n, 5, 1 }, .{ 128, 1, 1 }, .{ heap, index, start, restored });
            const vectors: u32 = @intCast(size / 16);
            try e.run(equal, .{ (vectors + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, .{ stage.ptr, restored, vectors, mismatches.ptr });
            try e.stream.synchronize();
            first += n;
        }
        var errors: u32 = 0;
        try mismatches.download(0, std.mem.asBytes(&errors));
        if (errors != 0) return error.ByteHingeEmbeddingMismatch;
        return .{ .heap = heap, .directory = index, .short = try module.function("bh_embed_lookup_short"), .long = try module.function("bh_embed_lookup") };
    }
};

pub const Storage = struct {
    heap: u64,
    directory: u64,
    short: cuda.Function,
    long: cuda.Function,

    pub fn gather(s: Storage, e: anytype, ids: u64, out: u64, rows: usize) !void {
        if (rows > std.math.maxInt(u32) or out % 16 != 0) return error.RowShape;
        if (rows == 0) return;
        const args = .{ s.heap, s.directory, ids, out };
        if (rows <= 16) return e.run(s.short, .{ rows, 5, 1 }, .{ 128, 1, 1 }, args);
        return e.run(s.long, .{ rows, 1, 1 }, .{ 256, 1, 1 }, args);
    }
};

test "format coexistence: ByteHinge chooses raw, four-bit or three-bit exponent rows without losing exceptions" {
    try std.testing.expectEqual(@as(u2, 0), choose(width, width).tag);
    try std.testing.expectEqual(@as(u2, 2), choose(width, 0).tag);
    var words: [width]u16 = @splat(0x3c83);
    words[5] = 0xffff;
    words[343] = 0x8000;
    words[2151] = 0x0080;
    const row = rowChoice(&words);
    try std.testing.expectEqual(Choice{ .tag = 1, .exceptions = 3, .bytes = 7056 }, row);
}

test "format coexistence: ByteHinge releases a pending directory once across load and arena cleanup" {
    const gpa = std.testing.allocator;
    var pending: ?Plan = .{ .directory = try gpa.alloc(Descriptor, 2), .heap_bytes = 256 };
    Plan.release(gpa, &pending);
    try std.testing.expect(pending == null);
    Plan.release(gpa, &pending);
}

test "format coexistence: ByteHinge staging fits disjoint raw and restored halves down to one row each" {
    const t = std.testing;
    for ([_]usize{ 0, row_bytes, 2 * row_bytes - 1 }) |capacity|
        try t.expectError(error.RowShape, staging(capacity));
    const cases = [_][2]usize{
        .{ 2 * row_bytes, 1 },           .{ 4 * row_bytes - 1, 1 },         .{ 4 * row_bytes, 2 },
        .{ 4096 * 2 * row_bytes, 4096 }, .{ std.math.maxInt(usize), 4096 },
    };
    for (cases) |c| {
        const scratch = try staging(c[0]);
        try t.expectEqual(c[1], scratch.rows);
        for ([_]usize{ scratch.rows, 1 }) |n| {
            try t.expect(n * row_bytes <= scratch.restore_offset);
            try t.expect(scratch.restore_offset + n * row_bytes <= c[0]);
        }
    }
}

test "format coexistence: an invalid ByteHinge upload stops before allocating table bytes" {
    const plan: Plan = .{ .directory = &.{}, .heap_bytes = 0 };
    var e: @import("cuda_engine.zig").Engine = undefined;
    e.arena_at = 0;
    e.arena.len = 0;
    var stage: cuda.DeviceBuffer = undefined;
    for ([_]usize{ row_bytes, 2 * row_bytes }) |capacity| {
        stage.len = capacity;
        try std.testing.expectError(error.RowShape, plan.upload(&e, &.{}, stage));
        try std.testing.expectEqual(@as(usize, 0), e.arena_at);
    }
}

test "format coexistence: ByteHinge refuses a tied head, a staged model and a different stored format" {
    var g: geometry.Geometry = .{
        .hidden = width,
        .intermediate = 17408,
        .layers = 64,
        .vocab = vocab,
        .k_heads = 16,
        .v_heads = 48,
        .q_heads = 24,
        .kv_heads = 4,
        .eps = 1e-6,
        .tied = false,
        .context = 131072,
        .linear = @splat(false),
        .bits = .{ .embed = 16 },
        .kinds = .{ .modelopt = true, .head = .nvfp4 },
    };
    try std.testing.expect(supported(g));
    const t = std.testing;
    var ck: core.Checkpoint = .{ .gpa = t.allocator, .io = t.io };
    try t.expectError(error.ByteHingeNeedsDeviceEmbedding, Plan.init(t.allocator, g, &ck, true, true));
    g.tied = true;
    try std.testing.expect(!supported(g));
    try t.expectError(error.ByteHingeNeedsUntiedQwen27ModelOptNvfp4, Plan.init(t.allocator, g, &ck, false, true));
    try t.expect((try Plan.init(t.allocator, g, &ck, true, false)) == null);
    g.tied = false;
    g.whole = 64;
    try std.testing.expect(!supported(g));
    g.whole = 0;
    g.kinds.ct = true;
    try std.testing.expect(!supported(g));
    g.kinds.ct = false;
    g.kinds.head = .bf16;
    try std.testing.expect(!supported(g));
}
