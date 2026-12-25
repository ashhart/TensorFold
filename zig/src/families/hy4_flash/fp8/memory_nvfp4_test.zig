//! The NVFP4 build's memory estimate: as stored it is the export's headers, packed it is what the rank packers hold.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const config = @import("config.zig");
const part = @import("partition.zig");
const memory = @import("memory.zig");
const w4 = @import("weights_nvfp4.zig");

const testing = std.testing;
const fx = cuda.experts.Nvfp4Experts;
const GiB = 1 << 30;

fn release() !config.Config {
    var why: config.Why = .{};
    return config.parse(testing.allocator, @embedFile("fixtures/config.json"), &why);
}

test "as stored, an NVFP4 layer is atakans/Hy4-flash-NVFP4@30f201acf0's header bytes (Engram table excluded)" {
    const c = try release();
    try testing.expectEqual(@as(usize, 219_641_576), try memory.layerBytes(c, 0, 0, 1, .stored, .nvfp4)); // dense
    try testing.expectEqual(@as(usize, 225_745_584 + 512 * 3_981_336), try memory.layerBytes(c, 1, 0, 1, .stored, .nvfp4));
    try testing.expectEqual(@as(usize, 304_870_760 + 512 * 3_981_336), try memory.layerBytes(c, 2, 0, 1, .stored, .nvfp4));
}

fn tensor(dtype: core.safetensors.DType, shape: []const usize, bytes: []const u8) core.checkpoint.Tensor {
    var t: core.checkpoint.Tensor = .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = undefined, .bytes = bytes };
    @memcpy(t.shape[0..shape.len], shape);
    return t;
}

const one: [4]u8 = @bitCast(@as(f32, 1));

/// An [n, k] NVFP4 projection over zeroed codes and unit e4m3 scales: the packers' sizes are all these tests read.
const Src = struct {
    codes: []u8,
    scales: []u8,

    fn init(a: std.mem.Allocator, n: usize, k: usize) !Src {
        const codes = try a.alloc(u8, n * k / 2);
        @memset(codes, 0);
        const scales = try a.alloc(u8, n * k / 16);
        @memset(scales, 0x38);
        return .{ .codes = codes, .scales = scales };
    }

    fn deinit(x: Src, a: std.mem.Allocator) void {
        a.free(x.codes);
        a.free(x.scales);
    }

    fn proj(x: Src, n: usize, k: usize) core.nvfp4_slice.Source {
        return .{
            .weight = tensor(.u8, &.{ n, k / 2 }, x.codes),
            .scales = .{ .plain = tensor(.f8_e4m3, &.{ n, k / 16 }, x.scales) },
            .global = tensor(.f32, &.{}, &one),
            .input = tensor(.f32, &.{}, &one),
        };
    }
};

test "packed, the estimate's lane and expert bytes are what the rank packers allocate, at worlds 1, 2 and 4" {
    const a = testing.allocator;
    // the release's shapes scaled down on the same blocks: dense 13,824 -> 1,536, hidden 3,072 -> 384, experts at 1,536
    const d = 384;
    const width = 1_536;
    const gate = try Src.init(a, width, d);
    defer gate.deinit(a);
    const up = try Src.init(a, width, d);
    defer up.deinit(a);
    const down = try Src.init(a, d, width);
    defer down.deinit(a);
    const p = [3]core.nvfp4_slice.Source{ gate.proj(width, d), up.proj(width, d), down.proj(d, width) };
    for ([_]usize{ 1, 2, 4 }) |world| for (0..world) |rank| {
        const s = try part.ffn(width, rank, world);
        var lg = try w4.Lane4.pack(a, p[0], s, .{ .lo = 0, .len = d });
        defer lg.deinit(a);
        try testing.expectEqual(memory.lane4Bytes(s.len, d, .packed_), lg.words.len * 4 + lg.tiles.len);
        var ld = try w4.Lane4.pack(a, p[2], .{ .lo = 0, .len = d }, s);
        defer ld.deinit(a);
        try testing.expectEqual(memory.lane4Bytes(d, s.len, .packed_), ld.words.len * 4 + ld.tiles.len);
        // a routed expert: hostExperts allocates these words and three fp32 scales an expert
        const up_w = try a.alloc(u32, fx.bytes(1, s.len, d, 2) / 4);
        defer a.free(up_w);
        const down_w = try a.alloc(u32, fx.bytes(1, d, s.len, 1) / 4);
        defer a.free(down_w);
        _ = try w4.packExpert(a, p, s, up_w, down_w);
        try testing.expectEqual(memory.expert4Bytes(s.len, d, .packed_), (up_w.len + down_w.len) * 4 + 3 * 4);
    };
}

test "packed, the NVFP4 build holds about 46 GiB a rank at TP=2 and 23-25 GiB at TP=4, below the release's 75 GiB" {
    const c = try release();
    const two = try memory.weightBytes(c, 0, 2, .packed_, .nvfp4);
    try testing.expectEqual(two, try memory.weightBytes(c, 1, 2, .packed_, .nvfp4));
    try testing.expectEqual(@as(usize, 49_366_592_084), two); // 45.98 GiB
    try testing.expect(try memory.weightBytes(c, 0, 2, .packed_, .fp8) > 74 * GiB);
    const four = try memory.weightBytes(c, 0, 4, .packed_, .nvfp4);
    try testing.expect(four > 23 * GiB and four < 25 * GiB);
    for (1..4) |r| try testing.expectEqual(four, try memory.weightBytes(c, r, 4, .packed_, .nvfp4));
}

test "Hy4.1 experts-only NVFP4 decoder payload without Engram lookup embeddings" {
    const c = try release();
    const sizes = [_]usize{ 402_782_160, 2_284_538_776, 2_363_663_696 };
    for (sizes, 0..) |size, i| try testing.expectEqual(size, try memory.layerBytes(c, i, 0, 1, .stored, .radix41));
    const total = try memory.weightBytes(c, 0, 1, .stored, .radix41);
    try testing.expectEqual(@as(usize, 96_108_139_584), total - try memory.topBytes(c, 0, 1));
}
