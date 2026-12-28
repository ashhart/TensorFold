//! Test-only bindings for the packed Engram projection.
const std = @import("std");
const cuda = @import("cuda");

const log = std.log.scoped(.dsv41);

pub const rows_min = 2;
pub const rows_max = 16;
const block = 32; // both sides of the blocks that share a scale

pub const Functions = struct {
    pack: cuda.Function,
    linear: cuda.Function,

    pub fn resolve(m_rg: cuda.Module) !Functions {
        return .{ .pack = try m_rg.function("tf_dsv41_engram_x8_pack"), .linear = try m_rg.function("tf_dsv41_engram_x8") };
    }
};

const PackArgs = extern struct { src: u64, codes: u64, fac: u64, bad: u64, n: i32, k: i32 };
const LinearArgs = extern struct { codes: u64, fac: u64, x: u64, xs: i64, y: u64, ys: i64, m: i32, n: i32, k: i32 };
comptime {
    std.debug.assert(@sizeOf(PackArgs) == 40 and @sizeOf(LinearArgs) == 64);
}

/// A matrix's 8-bit form beside the BF16 one at `w`: codes [n, k], then a scale a 32 x 32 block.
pub const Twin = struct {
    n: u64,
    k: u64,
    codes: u64,
    linear: cuda.Function,

    pub fn bytes(n: u64, k: u64) u64 {
        return n * k + n / block * (k / block) * @sizeOf(f32);
    }

    /// Row-major out[m, n] = x[m, k] . W^T, BF16 in and out.
    pub fn run(t: *const Twin, s: cuda.Stream, x: u64, out: u64, m: u64, x_rs: u64, y_rs: u64) !void {
        var args: cuda.Args = .{};
        args.add(LinearArgs{ .codes = t.codes, .fac = t.codes + t.n * t.k, .x = x, .xs = @intCast(x_rs), .y = out, .ys = @intCast(y_rs), .m = @intCast(m), .n = @intCast(t.n), .k = @intCast(t.k) });
        try cuda.launch.launch(t.linear, .{ .grid = .{ .x = @intCast((t.n / 16 + 3) / 4) }, .block = .{ .x = 128 } }, s, &args);
    }
};

/// Packs the BF16 matrix at `w` into `codes` (Twin.bytes); a value that does not come back bit for bit is an error.
pub fn pack(d: *const cuda.Driver, f: Functions, s: cuda.Stream, w: u64, n: u64, k: u64, codes: u64) !Twin {
    if (n == 0 or k == 0 or n % block != 0 or k % block != 0) return error.Shape;
    var bad = try cuda.DeviceBuffer.allocVia(d, 256, null);
    defer bad.free();
    try bad.fill8(0, null);
    var args: cuda.Args = .{};
    args.add(PackArgs{ .src = w, .codes = codes, .fac = codes + n * k, .bad = bad.ptr, .n = @intCast(n), .k = @intCast(k) });
    try cuda.launch.launch(f.pack, .{ .grid = .{ .x = @intCast(k / block), .y = @intCast(n / block) }, .block = .{ .x = 256 } }, s, &args);
    try s.synchronize();
    var lost: i32 = undefined;
    try bad.download(0, std.mem.asBytes(&lost));
    if (lost != 0) {
        log.err("TF_DSV41_ENGRAM_X8: {d} values of a {d} x {d} matrix are not 8-bit codes times a power of two", .{ lost, n, k });
        return error.EngramX8NotExact;
    }
    return .{ .n = n, .k = k, .codes = codes, .linear = f.linear };
}

/// A deterministic BF16 input for the output comparison: either sign, any mantissa, a size from 2^-8 to under 2^4.
pub fn probe(r: *u64) u16 {
    r.* ^= r.* << 13;
    r.* ^= r.* >> 7;
    r.* ^= r.* << 17;
    const sign = (r.* >> 63) << 15;
    const exponent = (119 + (r.* >> 40) % 12) << 7;
    const mantissa = (r.* >> 20) & 0x7f;
    return @intCast(sign | exponent | mantissa);
}

test "the inputs of the output comparison are ordinary numbers, of either sign and every size" {
    const t = std.testing;
    var r: u64 = 0x9e3779b97f4a7c15;
    var negative: usize = 0;
    var small: usize = 0; // under 2^-7, one size in twelve
    var large: usize = 0; // 8 and more, one size in twelve
    for (0..12000) |_| {
        const v: f32 = @bitCast(@as(u32, probe(&r)) << 16);
        try t.expect(@abs(v) >= 1.0 / 256.0 and @abs(v) < 16.0);
        negative += @intFromBool(v < 0);
        small += @intFromBool(@abs(v) < 1.0 / 128.0);
        large += @intFromBool(@abs(v) >= 8.0);
    }
    try t.expect(negative > 5500 and negative < 6500);
    try t.expect(small > 800 and small < 1200);
    try t.expect(large > 800 and large < 1200);
}
