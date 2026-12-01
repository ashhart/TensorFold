//! The NVFP4 build's rank packing: lane shares are the whole projection's tiles, expert shares its blocks.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const w4 = @import("weights_nvfp4.zig");
const partition = @import("partition.zig");

const testing = std.testing;
const Tensor = core.checkpoint.Tensor;
const fx = cuda.experts.Nvfp4Experts;

fn tensor(dtype: core.safetensors.DType, shape: []const usize, bytes: []const u8) Tensor {
    var t: Tensor = .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = undefined, .bytes = bytes };
    @memcpy(t.shape[0..shape.len], shape);
    return t;
}

fn fill(bytes: []u8, seed: u8) void {
    for (bytes, 0..) |*b, i| b.* = @truncate(i *% 131 +% seed);
}

/// A ModelOpt NVFP4 projection [n, k] over `codes` and `scales` (e4m3 bytes), global `g`.
const Made = struct {
    codes: []u8,
    scales: []u8,
    global: [4]u8,
    input: [4]u8 = @bitCast(@as(f32, 1)),

    fn init(a: std.mem.Allocator, n: usize, k: usize, seed: u8, g: f32) !Made {
        const m: Made = .{ .codes = try a.alloc(u8, n * k / 2), .scales = try a.alloc(u8, n * k / 16), .global = @bitCast(g) };
        fill(m.codes, seed);
        for (m.scales, 0..) |*s, i| s.* = @truncate(0x30 + (i *% 7 +% seed) % 0x20); // positive, finite e4m3
        return m;
    }

    fn deinit(m: *Made, a: std.mem.Allocator) void {
        a.free(m.codes);
        a.free(m.scales);
    }

    fn proj(m: *const Made, n: usize, k: usize) core.nvfp4_slice.Source {
        return .{
            .weight = tensor(.u8, &.{ n, k / 2 }, m.codes),
            .scales = .{ .plain = tensor(.f8_e4m3, &.{ n, k / 16 }, m.scales) },
            .global = tensor(.f32, &.{}, &m.global),
            .input = tensor(.f32, &.{}, &m.input),
        };
    }
};

test "a lane share by rows is the whole projection's tiles for those rows; inputs cut only on 64-value groups" {
    const a = testing.allocator;
    const n = 256;
    const k = 192;
    var m = try Made.init(a, n, k, 9, 0.25);
    defer m.deinit(a);
    const p = m.proj(n, k);
    const cols: partition.Share = .{ .lo = 0, .len = k };
    var whole = try w4.Lane4.pack(a, p, .{ .lo = 0, .len = n }, cols);
    defer whole.deinit(a);
    var half = try w4.Lane4.pack(a, p, .{ .lo = 128, .len = 128 }, cols);
    defer half.deinit(a);
    try testing.expectEqual(@as(f32, 0.25), half.global);
    try testing.expectEqualSlices(u32, whole.words[whole.words.len / 2 ..], half.words);
    try testing.expectEqualSlices(u8, whole.tiles[whole.tiles.len / 2 ..], half.tiles);
    try testing.expectError(error.SplitNotOnBlocks, w4.Lane4.pack(a, p, .{ .lo = 0, .len = n }, .{ .lo = 32, .len = 128 }));
}

test "an expert's rank shares are the whole expert's gate/up blocks, and down's inputs cut by the share" {
    const a = testing.allocator;
    const width = 128; // moe_intermediate_size
    const latent = 64;
    var gate = try Made.init(a, width, latent, 1, 0.5);
    defer gate.deinit(a);
    var up = try Made.init(a, width, latent, 2, 0.75);
    defer up.deinit(a);
    var down = try Made.init(a, latent, width, 3, 1.5);
    defer down.deinit(a);
    const p = [3]core.nvfp4_slice.Source{ gate.proj(width, latent), up.proj(width, latent), down.proj(latent, width) };

    const up_all = try a.alloc(u32, fx.bytes(1, width, latent, 2) / 4);
    defer a.free(up_all);
    const down_all = try a.alloc(u32, fx.bytes(1, latent, width, 1) / 4);
    defer a.free(down_all);
    const g = try w4.packExpert(a, p, .{ .lo = 0, .len = width }, up_all, down_all);
    try testing.expectEqual([3]f32{ 0.5, 0.75, 1.5 }, g);

    for ([_]usize{ 2, 4 }) |world| {
        const w = width / world;
        const up_r = try a.alloc(u32, fx.bytes(1, w, latent, 2) / 4);
        defer a.free(up_r);
        const down_r = try a.alloc(u32, fx.bytes(1, latent, w, 1) / 4);
        defer a.free(down_r);
        const want_down = try a.alloc(u32, down_r.len);
        defer a.free(want_down);
        const codes = try a.alloc(u8, latent * w / 2);
        defer a.free(codes);
        const scales = try a.alloc(u8, latent * w / 16);
        defer a.free(scales);
        for (0..world) |r| {
            const share: partition.Share = .{ .lo = r * w, .len = w };
            _ = try w4.packExpert(a, p, share, up_r, down_r);
            // gate/up: [n/32][k/32][2][144], so a block of rows is a run of the whole expert's words
            try testing.expectEqualSlices(u32, up_all[share.lo / 32 * up_r.len / (w / 32) ..][0..up_r.len], up_r);
            for (0..latent) |row| {
                @memcpy(codes[row * w / 2 ..][0 .. w / 2], down.codes[row * width / 2 + share.lo / 2 ..][0 .. w / 2]);
                @memcpy(scales[row * w / 16 ..][0 .. w / 16], down.scales[row * width / 16 + share.lo / 16 ..][0 .. w / 16]);
            }
            fx.packOne(want_down, codes, scales, latent, w);
            try testing.expectEqualSlices(u32, want_down, down_r);
        }
    }
}
