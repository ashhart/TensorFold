//! Host tests of the opt-in MXFP8 wrappers: sizes, scale and operand mirrors, resolution, launch ABI, refusals.
const std = @import("std");
const abi = @import("abi.zig");
const driver = @import("driver.zig");
const module = @import("module.zig");
const stream_ = @import("stream.zig");
const ck = @import("ck.zig");
const mx = @import("ck_mxf8.zig");
const grouped = @import("grouped.zig");
const t = std.testing;

test "MXFP8 sizes, column groups and the lane's shared bytes" {
    try t.expectEqual(@as(usize, 4 * 1024 + 4 * 32), mx.rowsBytes(4, 1024));
    try t.expectEqual([2]usize{ 2 * 64 * 1024 / 2, 2 * 64 * 32 }, mx.mxf4PackedBytes(2, 64, 1024));
    try t.expectEqual([2]usize{ 256 * 1024, 256 * 32 }, mx.mxf8PackedBytes(256, 1024));
    try t.expectEqual(@as(u32, 33792), mx.lane_smem);
    try t.expectEqual(@as(usize, 8), mx.colGroupCount(4096, 512));
    try t.expectEqual(@as(usize, 32), mx.colGroupTiles(4096, 512));
    try t.expectEqual(@as(usize, 3), mx.colGroupCount(320, 128));
    try t.expectEqual(@as(usize, 3), mx.colGroupTiles(320, 128));
    try t.expectEqual(@as(usize, 3 * 16 * 128 * 4), mx.colGroupDoutBytes(16, 320, 128));
    try t.expectEqual(@as(usize, 2), mx.colGroupCount(576, 512));
    try t.expectEqual(@as(usize, 5), mx.colGroupTiles(576, 512));
}

test "MXFP8 scale byte: floor, exact powers, rounding up, the largest finite input and non-finite inputs" {
    try t.expectEqual(@as(u8, 127), mx.scaleByte(448.0));
    try t.expectEqual(@as(u8, 128), mx.scaleByte(449.0));
    try t.expectEqual(@as(u8, 126), mx.scaleByte(224.0));
    try t.expectEqual(@as(u8, 105), mx.scaleByte(0.0));
    try t.expectEqual(mx.scaleByte(0.0), mx.scaleByte(1e-4));
    try t.expectEqual(mx.scaleByte(0.0), mx.scaleByte(-0.0));
    try t.expectEqual(@as(u8, 247), mx.scaleByte(std.math.floatMax(f32)));
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), -1.0 }) |v| try t.expectEqual(@as(u8, 255), mx.scaleByte(v));
}

test "MXFP8 scale byte is the least power of two keeping every block value within E4M3's 448" {
    var prng = std.Random.DefaultPrng.init(0x6d78_6638);
    const r = prng.random();
    var n: usize = 0;
    while (n < 200_000) : (n += 1) {
        const amax: f32 = @bitCast(r.int(u32) & 0x7F7F_FFFF);
        const sf = mx.scaleByte(amax);
        try t.expect(sf <= 254);
        const v: f64 = @max(amax, 1e-4);
        const scale: f64 = std.math.ldexp(@as(f64, 1.0), @as(i32, sf) - 127);
        if (sf < 254) try t.expect(v / scale <= 448.0);
        if (sf < 254) try t.expect(v / (scale / 2.0) > 448.0);
    }
}

test "UE8M0 reciprocal is exact, 2^-127 at 254 and NaN at 255" {
    var sf: u16 = 0;
    while (sf < 254) : (sf += 1) {
        const b: u8 = @intCast(sf);
        try t.expectEqual(@as(f32, 1.0), mx.invScale(b) * mx.scaleValue(b));
    }
    try t.expectEqual(@as(u32, 0x0040_0000), @as(u32, @bitCast(mx.invScale(254))));
    try t.expect(std.math.isNan(mx.invScale(255)));
    try t.expect(std.math.isNan(mx.scaleValue(255)));
}

test "E2M1 operand expansion puts nibble i in bits 5..2 of byte i, for every packed word" {
    var v: u32 = 0;
    while (v <= 0xFFFF) : (v += 1) {
        var want: u32 = 0;
        for (0..4) |i| want |= ((v >> @intCast(4 * i)) & 0xF) << @intCast(8 * i + 2);
        try t.expectEqual(want, mx.e2m1x4ToBreg(@intCast(v)));
    }
}

const Fake = struct {
    var present: bool = true;
    var attr_ok: bool = true;
    var launches: usize = 0;
    var grid: u32 = 0;
    var block: u32 = 0;
    var shared: u32 = 0;
    var pdl: bool = false;
    var args: [32]u64 = undefined;
    var sizes: []const u8 = &.{};

    fn getFunc(out: *abi.Function, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
        if (!present) return abi.error_not_found;
        for (mx.entries, 1..) |e, i| if (std.mem.eql(u8, std.mem.span(name), e.name)) {
            out.* = @ptrFromInt(i);
            return abi.success;
        };
        return abi.error_not_found;
    }
    fn setAttr(_: abi.Function, _: abi.FunctionAttribute, _: c_int) callconv(.c) abi.Result {
        return if (attr_ok) abi.success else abi.error_not_found;
    }
    fn occ(out: *c_int, _: abi.Function, _: c_int, _: usize) callconv(.c) abi.Result {
        out.* = 2;
        return abi.success;
    }
    fn record(g: c_uint, b: c_uint, sh: c_uint, raw: ?[*]?*anyopaque) void {
        launches += 1;
        grid = g;
        block = b;
        shared = sh;
        for (sizes, 0..) |size, i| {
            const p = raw.?[i].?;
            args[i] = if (size == 8) @as(*const u64, @ptrCast(@alignCast(p))).* else @as(*const u32, @ptrCast(@alignCast(p))).*;
        }
    }
    fn launch(_: abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, sh: c_uint, _: abi.Stream, raw: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        pdl = false;
        record(gx, bx, sh, raw);
        return abi.success;
    }
    fn launchEx(cfg: *const abi.LaunchConfig, _: abi.Function, raw: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        pdl = true;
        record(cfg.grid_x, cfg.block_x, cfg.shared_bytes, raw);
        return abi.success;
    }
    fn driverWith(d: *driver.Driver) void {
        d.api.cuModuleGetFunction = getFunc;
        d.api.cuFuncSetAttribute = setAttr;
        d.api.cuOccupancyMaxActiveBlocksPerMultiprocessor = occ;
        d.api.cuLaunchKernel = launch;
        d.api.cuLaunchKernelEx = launchEx;
    }
};

fn f32At(i: usize) f32 {
    return @bitCast(@as(u32, @intCast(Fake.args[i])));
}

const layer: ck.Layer = .{ .up = 0x10, .up_s = 0x20, .down = 0x30, .down_s = 0x40, .up_alpha = 0x50, .down_alpha = 0x60, .up_act = 1.0, .down_act = 0.25, .experts = 4, .width = 256, .dims = 512 };
const plan: grouped.Plan = .{ .members = 0x70, .items = 0x80, .counts = 0x90, .rank = 0, .hist = 0 };

test "MXFP8 kernels resolve only on sm_12x, and a missing symbol leaves them null" {
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    Fake.driverWith(&d);
    const m: module.Module = .{ .d = &d, .handle = null };
    Fake.present = true;
    Fake.attr_ok = true;
    const k12 = mx.Kernels.resolve(m, 12, 48);
    try t.expect(k12.swiglu_nvfp4 != null and k12.quant != null and k12.lane != null);
    try t.expect(k12.up != null and k12.down != null and k12.down_fused != null);
    try t.expectEqual(@as(usize, 96), k12.up_resident);
    try t.expect(!k12.pdl);
    for ([_]u32{ 8, 9, 10, 11, 13 }) |major| {
        const k = mx.Kernels.resolve(m, major, 48);
        try t.expect(k.swiglu_nvfp4 != null);
        try t.expect(k.quant == null and k.lane == null and k.up == null and k.down == null and k.down_fused == null);
    }
    Fake.present = false;
    const none = mx.Kernels.resolve(m, 12, 48);
    const s: stream_.Stream = .{ .d = &d, .handle = null };
    try t.expectError(error.MissingSymbol, none.promptUpSwiglu(s, layer, 1, 1, 1, plan, 1, 1, 1, 0));
    try t.expectError(error.MissingSymbol, none.quantize(s, 0x100, 64, 1, 64, 0x200));
    try t.expectError(error.MissingSymbol, none.lane128(s, 0x100, 1, 64, &.{.{ .n = 64 }}, false));
    try t.expectError(error.MissingSymbol, none.promptUp(s, layer, 1, 1, 1, 0, plan, 1, 1, 1, 0));
    try t.expectError(error.MissingSymbol, none.promptDown(s, layer, 1, 1, plan, 0, 128, 128, false, 1, 1));
    try t.expectError(error.MissingSymbol, none.promptDownFused(s, layer, 1, 1, 128, 1, 2, 1, 2, plan, 3, 4, false, 5, 1));
    Fake.present = true;
}

test "MXFP8 launch ABI: argument order, derived offsets, grids, threads, shared bytes and PDL" {
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    Fake.driverWith(&d);
    const m: module.Module = .{ .d = &d, .handle = null };
    var k = mx.Kernels.resolve(m, 12, 48);
    const s: stream_.Stream = .{ .d = &d, .handle = null };

    Fake.sizes = &.{ 8, 8, 4, 8, 8, 8, 4, 4, 8, 8, 8, 8, 8, 4, 4 };
    try k.promptUpSwiglu(s, layer, 0x1000, 10, 2, plan, 7, 0x9000, 3, 4.5);
    try t.expectEqual(@as(u64, 0x1000 + 10 * 512 / 2), Fake.args[1]);
    try t.expectEqual(@as(u64, 2), Fake.args[2]);
    try t.expectEqual([3]u64{ 0x10, 0x20, 0x50 }, Fake.args[3..6].*);
    try t.expectEqual([2]u64{ 512, 256 }, Fake.args[6..8].*);
    try t.expectEqual([5]u64{ 0x80, 0x90, 0x70, 0x9000, 0x9000 + 7 * 256 / 2 }, Fake.args[8..13].*);
    try t.expectEqual(@as(f32, 4.0), f32At(13));
    try t.expectEqual(@as(f32, 4.5), f32At(14));
    try t.expectEqual(@as(u32, 3 * 4), Fake.grid);
    try t.expectEqual(@as(u32, 256), Fake.block);
    try t.expect(!Fake.pdl);

    Fake.sizes = &.{ 8, 4, 4, 4, 8, 8 };
    try k.quantize(s, 0x1000, 1024, 3, 512, 0x4000);
    try t.expectEqual([4]u64{ 1024, 3, 512, 0x4000 }, Fake.args[1..5].*);
    try t.expectEqual(@as(u64, 0x4000 + 3 * 512), Fake.args[5]);
    try t.expectEqual(@as(u32, (3 * 64 + 127) / 128), Fake.grid);
    try t.expectEqual(@as(u32, 128), Fake.block);

    Fake.sizes = &.{ 8, 8, 8, 8, 8, 4, 4, 4, 8, 8, 8, 4, 4, 4, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4 };
    try k.lane128(s, 0x1000, 200, 256, &.{ .{ .w = 1, .ws = 2, .out = 3, .n = 300, .alpha = 0.5 }, .{ .w = 4, .ws = 5, .out = 6, .n = 64, .ld = 128 } }, true);
    try t.expectEqual(@as(u64, 0x1000 + 200 * 256), Fake.args[1]);
    try t.expectEqual([5]u64{ 1, 2, 3, 300, 300 }, Fake.args[2..7].*);
    try t.expectEqual(@as(f32, 0.5), f32At(7));
    try t.expectEqual([5]u64{ 4, 5, 6, 64, 128 }, Fake.args[8..13].*);
    try t.expectEqual([5]u64{ 0, 0, 0, 0, 0 }, Fake.args[14..19].*);
    try t.expectEqual([4]u64{ 200, 256, 2, 1 }, Fake.args[20..24].*);
    try t.expectEqual(@as(u32, 2 * (3 + 1)), Fake.grid);
    try t.expectEqual(mx.lane_smem, Fake.shared);

    k.pdl = true;
    Fake.sizes = &.{ 8, 8, 4, 8, 8, 8, 8, 4, 4, 8, 8, 8, 8, 8, 4 };
    try k.promptUp(s, layer, 0x1000, 10, 0, 0xA000, plan, 7, 0x9000, 2, 0);
    try t.expectEqual(@as(u64, 0x1000 + 10 * 512), Fake.args[1]);
    try t.expectEqual(@as(u64, 0xA000), Fake.args[6]);
    try t.expectEqual(@as(u64, 0x9000 + 7 * 256), Fake.args[13]);
    try t.expect(Fake.pdl);

    Fake.sizes = &.{ 8, 8, 4, 8, 8, 8, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8 };
    try k.promptDown(s, layer, 0x1000, 10, plan, 128, 256, 1024, true, 0xB000, 5);
    try t.expectEqual(@as(u64, 0x1000 + 10 * 256), Fake.args[1]);
    try t.expectEqual([6]u64{ 256, 512, 128, 256, 1024, 1 }, Fake.args[6..12].*);
    try t.expectEqual(@as(u64, 0xB000), Fake.args[15]);
    try t.expectEqual(@as(u32, 5 * 2), Fake.grid);

    Fake.sizes = &.{ 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 4 };
    try k.promptDownFused(s, layer, 0x1000, 10, 256, 6, 8, 0xC0, 0xD0, plan, 0xE0, 0xF0, false, 0xB000, 3);
    try t.expectEqual([5]u64{ 256, 512, 256, 6, 8 }, Fake.args[5..10].*);
    try t.expectEqual([8]u64{ 0xC0, 0xD0, 0x80, 0x90, 0x70, 0xE0, 0xF0, 0xB000 }, Fake.args[10..18].*);
    try t.expectEqual(@as(u64, 0), Fake.args[18]);
    try t.expectEqual(@as(u32, @intCast(3 * mx.colGroupTiles(512, 256))), Fake.grid);
}

test "MXFP8 wrappers refuse bad shapes, misalignment, bad limits and overflowing offsets before any launch" {
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    Fake.driverWith(&d);
    const m: module.Module = .{ .d = &d, .handle = null };
    const k = mx.Kernels.resolve(m, 12, 48);
    const s: stream_.Stream = .{ .d = &d, .handle = null };
    Fake.launches = 0;
    Fake.sizes = &.{};
    const E = error.UnexpectedTensor;
    try t.expectError(E, k.quantize(s, 0x1000, 48, 1, 48, 0x4000));
    try t.expectError(E, k.quantize(s, 0x1000, 68, 1, 64, 0x4000));
    try t.expectError(E, k.quantize(s, 0x1000, 32, 1, 64, 0x4000));
    try t.expectError(E, k.quantize(s, 0x1008, 64, 1, 64, 0x4000));
    try t.expectError(E, k.quantize(s, 0x1000, 64, 0, 64, 0x4000));
    try t.expectError(E, k.quantize(s, 0x1000, 1 << 40, 1, 64, 0x4000));
    try t.expectError(E, k.lane128(s, 0x1000, 1, 64, &.{}, false));
    try t.expectError(E, k.lane128(s, 0x1000, 1, 64, &.{ .{ .n = 64 }, .{ .n = 64 }, .{ .n = 64 }, .{ .n = 64 } }, false));
    try t.expectError(E, k.lane128(s, 0x1000, 1, 96, &.{.{ .n = 64 }}, false));
    try t.expectError(E, k.lane128(s, 0x1000, 1, 64, &.{.{ .n = 0 }}, false));
    try t.expectError(E, k.lane128(s, 0x1000, 1, 64, &.{.{ .n = 64, .ld = 32 }}, false));
    try t.expectError(E, k.lane128(s, std.math.maxInt(u64) - 8, 4, 64, &.{.{ .n = 64 }}, false));
    var odd = layer;
    odd.width = 200;
    try t.expectError(E, k.promptUpSwiglu(s, odd, 1, 1, 1, plan, 1, 1, 1, 0));
    try t.expectError(E, k.promptUp(s, odd, 1, 1, 1, 0, plan, 1, 1, 1, 0));
    try t.expectError(E, k.promptUpSwiglu(s, layer, 1, 1, 1, plan, 1, 1, 1, std.math.nan(f32)));
    try t.expectError(E, k.promptUp(s, layer, 1, 1, 1, 0, plan, 1, 1, 1, -1.0));
    try t.expectError(E, k.promptUpSwiglu(s, layer, 1, 1, std.math.maxInt(usize), plan, 1, 1, 1, 0));
    try t.expectError(E, k.promptUp(s, layer, std.math.maxInt(u64) - 4, 1, 1, 0, plan, 1, 1, 1, 0));
    try t.expectError(E, k.promptDown(s, layer, 1, 1, plan, 32, 128, 128, false, 1, 1));
    try t.expectError(E, k.promptDown(s, layer, 1, 1, plan, 0, 96, 128, false, 1, 1));
    try t.expectError(E, k.promptDown(s, layer, 1, 1, plan, 448, 128, 128, false, 1, 1));
    try t.expectError(E, k.promptDown(s, layer, 1, 1, plan, 0, 128, 64, false, 1, 1));
    try t.expectError(E, k.promptDownFused(s, layer, 1, 1, 192, 1, 2, 1, 2, plan, 3, 4, false, 5, 1));
    try t.expectError(E, k.promptDownFused(s, layer, 1, 1, 128, 1, 0, 1, 2, plan, 3, 4, false, 5, 1));
    try t.expectError(E, k.promptDownFused(s, layer, 1, std.math.maxInt(usize), 128, 1, 2, 1, 2, plan, 3, 4, false, 5, 1));
    try t.expectEqual(@as(usize, 0), Fake.launches);
    try k.promptDown(s, layer, 1, 1, plan, 0, 128, 128, false, 1, 0);
    try t.expectEqual(@as(usize, 0), Fake.launches);
}
