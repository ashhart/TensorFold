//! Host unit tests for Qwen4 Metal 4 NAX FITQ 2.0 packing, sizing, bounds refusal, and zero-dispatch guards.
const std = @import("std");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const cfg = @import("config.zig");
const pk = @import("metal_fitq2_nax_pack.zig");
const nax_mod = @import("metal_fitq2_nax.zig");
const t = std.testing;

const FakeMetal = struct {
    pub const ResourceOptions = struct {
        pub const shared: u32 = 0;
        pub const private: u32 = 1;
    };
    pub const ResourceUsage = struct {
        pub const read: u32 = 1;
    };
    pub const Size = struct { width: usize, height: usize, depth: usize };
    pub const Pipeline = struct {
        id: usize = 0,
        pub fn deinit(_: Pipeline) void {}
    };
    pub const Buffer = struct {
        addr: u64 = 0x1000,
        pub fn deinit(_: Buffer) void {}
        pub fn gpuAddress(b: Buffer) u64 {
            return b.addr;
        }
        pub fn contents(_: Buffer) [*]u8 {
            unreachable;
        }
    };
    pub const Device = struct {
        pub fn buffer(_: Device, _: usize, _: u32) !Buffer {
            return .{};
        }
    };
    pub const ComputeEncoder = struct {
        dispatches: *usize,
        barriers: *usize,
        pub fn useResource(_: ComputeEncoder, _: Buffer, _: u32) void {}
        pub fn setPipeline(_: ComputeEncoder, _: Pipeline) void {}
        pub fn setBuffer(_: ComputeEncoder, _: Buffer, _: usize, _: usize) void {}
        pub fn setBytes(_: ComputeEncoder, _: []const u8, _: usize) void {}
        pub fn dispatchGroups(e: ComputeEncoder, _: Size, _: Size) void {
            e.dispatches.* += 1;
        }
        pub fn dispatchThreads(e: ComputeEncoder, _: Size, _: Size) void {
            e.dispatches.* += 1;
        }
        pub fn barrier(e: ComputeEncoder) void {
            e.barriers.* += 1;
        }
    };
};

test "Qwen4 Metal FITQ NAX: ABI sizes, geometry guards, denseKs, and inline Split-K gates" {
    try t.expectEqual(@as(usize, 24), @sizeOf(pk.NaxArgs));
    try t.expectEqual(@as(usize, 64), @sizeOf(pk.ExpertDesc));
    try t.expectEqual(@as(usize, 88), @sizeOf(pk.DenseArgs));
    try t.expectEqual(@as(usize, 192), @sizeOf(pk.SharedGuArgs));

    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(arena.allocator(), @embedFile("fixtures/tfq-ultra-config.json"), &p);
    defer c.deinit();
    c.hidden = 2048;
    c.intermediate = 512;
    c.experts = 256;
    c.top_k = 8;
    try t.expect(pk.canUseNaxGeometry(&c));

    var bad = c;
    bad.hidden = 192;
    try t.expect(!pk.canUseNaxGeometry(&bad));
    bad = c;
    bad.experts = 513;
    try t.expect(!pk.canUseNaxGeometry(&bad));
    bad = c;
    bad.top_k = 0;
    try t.expect(!pk.canUseNaxGeometry(&bad));
    bad = c;
    bad.top_k = 17;
    try t.expect(!pk.canUseNaxGeometry(&bad));
    bad = c;
    bad.intermediate = 96;
    try t.expect(!pk.canUseNaxGeometry(&bad));

    try t.expectEqual(@as(u32, 1), pk.denseKs(2048, 64));
    try t.expectEqual(@as(u32, 8), pk.denseKs(512, 2048));
    try t.expectEqual(@as(u32, 8), pk.denseKs(2048, 4096));
    try t.expectEqual(@as(u32, 4), pk.denseKs(2048, 512));
    try t.expectEqual(@as(u32, 2), pk.denseKs(8192, 2048));
    try t.expectEqual(@as(u32, 1), pk.denseKs(248320, 2048));

    try t.expect(pk.canInlineSplit(8192, 2048));
    try t.expect(pk.canInlineSplit(2048, 4096));
    try t.expect(!pk.canInlineSplit(248320, 2048));
    try t.expect(!pk.canInlineSplit(1024, 64));
    try t.expect(!pk.canInlineSplit(1024, 512));
}

test "Qwen4 Metal FITQ NAX: repackNPair packed and plain8 exactness plus shape refusals" {
    const a = t.allocator;
    // Packed input-major [K/16=2, N/16=4, W=4] -> N-pair [N/32=2, K/16=2, 2, W=4].
    const words: u32 = 4;
    const tile_b: usize = words * 4;
    const src = try a.alloc(u8, 2 * 4 * tile_b);
    defer a.free(src);
    for (src, 0..) |*b, i| b.* = @truncate(i *% 37 +% 11);

    var rec: fq.Record = .{
        .name = "test.weight",
        .kind = .@"packed",
        .layer = 0,
        .role = "core",
        .rank = 2,
        .shape = .{ 64, 32, 1, 1, 1 },
        .code2 = .fq4,
        .parts = .{ .streams = src },
    };
    const dst = try a.alloc(u8, src.len);
    defer a.free(dst);
    const stride = try pk.repackNPair(dst, &rec, words);
    try t.expectEqual(@as(u64, 2 * 2 * words), stride);
    // Check pair 0 (N tiles 0..1) and pair 1 (N tiles 2..3) for K=0 and K=1.
    const pair_b = 2 * tile_b;
    try t.expectEqualSlices(u8, src[0..pair_b], dst[0..pair_b]);
    try t.expectEqualSlices(u8, src[4 * tile_b ..][0..pair_b], dst[pair_b..][0..pair_b]);
    try t.expectEqualSlices(u8, src[pair_b..][0..pair_b], dst[2 * pair_b ..][0..pair_b]);
    try t.expectEqualSlices(u8, src[4 * tile_b + pair_b ..][0..pair_b], dst[3 * pair_b ..][0..pair_b]);

    // Refusals: N not divisible by 32, K not divisible by 16, destination too short.
    var bad_n = rec;
    bad_n.shape[0] = 48;
    try t.expectError(error.FitqShape, pk.repackNPair(dst, &bad_n, words));
    var bad_k = rec;
    bad_k.shape[1] = 24;
    try t.expectError(error.FitqShape, pk.repackNPair(dst, &bad_k, words));
    try t.expectError(error.FitqShape, pk.repackNPair(dst[0 .. dst.len - 1], &rec, words));

    // Plain8 row-major [N=32, K=16] -> [N/32=1, K/16=1, 2, 16, 16].
    const p_src = try a.alloc(u8, 32 * 16);
    defer a.free(p_src);
    for (p_src, 0..) |*b, i| b.* = @truncate(i);
    const p_dst = try a.alloc(u8, 32 * 16);
    defer a.free(p_dst);
    const p_rec: fq.Record = .{
        .name = "test.plain8",
        .kind = .plain8,
        .layer = 0,
        .role = "core",
        .rank = 2,
        .shape = .{ 32, 16, 1, 1, 1 },
        .parts = .{ .u8 = p_src },
    };
    try t.expectEqual(@as(u64, 128), try pk.repackNPair(p_dst, &p_rec, 64));
    try t.expectEqualSlices(u8, p_src, p_dst);
}

test "Qwen4 Metal FITQ NAX: tryProject and canSharedR1 fail closed with zero GPU dispatches" {
    const E = nax_mod.Engine(FakeMetal);
    const FakeTensor = struct { buffer: FakeMetal.Buffer = .{}, offset: usize = 0, rows: usize, width: usize };

    var dense_map: std.StringHashMapUnmanaged(pk.DenseEntry) = .empty;
    defer dense_map.deinit(t.allocator);
    try dense_map.put(t.allocator, "qkv", .{
        .payload_off = 0,
        .s_row_off = 64,
        .sign_in_off = 128,
        .sign_out_off = 192,
        .tile_n_stride = 64,
        .n = 256,
        .k = 256,
        .code = 14,
        .words = 48,
        .rot_in = 128,
        .rot_out = 128,
        .unit = 1.0,
    });

    var eng: E = .{
        .a = t.allocator,
        .pipes = @splat(.{}),
        .dense_slab = .{},
        .dense_map = dense_map,
        .layers = &.{},
        .scratch = .{},
        .cnt = .{},
        .cnt_down_off = 0,
        .cnt_shared_off = 0,
        .cnt_dense_off = 0,
        .dense_xrot_off = 0,
        .dense_sums_off = 1024,
        .shared_sg_off = 2048,
        .shared_su_off = 3072,
        .shared_act_off = 4096,
        .max_rows = 16,
        .max_dense_n = 256,
    };

    var dispatches: usize = 0;
    var barriers: usize = 0;
    const enc: FakeMetal.ComputeEncoder = .{ .dispatches = &dispatches, .barriers = &barriers };

    // Malformed shapes, unknown names, and zero/excess rows must refuse with 0 dispatches.
    const bad_cases = [_]struct { name: []const u8, x: FakeTensor, y: FakeTensor }{
        .{ .name = "missing", .x = .{ .rows = 1, .width = 256 }, .y = .{ .rows = 1, .width = 256 } },
        .{ .name = "qkv", .x = .{ .rows = 0, .width = 256 }, .y = .{ .rows = 0, .width = 256 } },
        .{ .name = "qkv", .x = .{ .rows = 17, .width = 256 }, .y = .{ .rows = 17, .width = 256 } },
        .{ .name = "qkv", .x = .{ .rows = 1, .width = 128 }, .y = .{ .rows = 1, .width = 256 } },
        .{ .name = "qkv", .x = .{ .rows = 2, .width = 256 }, .y = .{ .rows = 1, .width = 256 } },
        .{ .name = "qkv", .x = .{ .rows = 1, .width = 256 }, .y = .{ .rows = 1, .width = 128 } },
    };
    for (bad_cases) |bc| {
        try t.expect(!eng.tryProject(enc, bc.name, bc.x, bc.y));
        try t.expectEqual(@as(usize, 0), dispatches);
        try t.expectEqual(@as(usize, 0), barriers);
    }

    // Absent dense_slab refuses even a valid shape with 0 dispatches.
    const ok_t: FakeTensor = .{ .rows = 1, .width = 256 };
    eng.dense_slab = null;
    try t.expect(!eng.tryProject(enc, "qkv", ok_t, ok_t));
    try t.expect(!eng.canSharedR1("qkv", "qkv", "qkv", 256));
    try t.expect(!eng.canForward(0, 1));
    try t.expectEqual(@as(usize, 0), dispatches);

    // Valid call dispatches cleanly once dense_slab is present.
    eng.dense_slab = .{};
    try t.expect(eng.tryProject(enc, "qkv", ok_t, ok_t));
    try t.expect(dispatches > 0);
}
