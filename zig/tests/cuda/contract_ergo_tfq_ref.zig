//! Repeated synthetic TFQ tiles permit full intended geometry with a small independent float64 reference.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const rows = core.contract.rows;
const fmt = cuda.tfq3_format.tfq5;

pub const Matrix = struct {
    raw: [128 * 128]f64,
    scale: f64,
    diagonal: bool = false,

    pub fn init(words: []const u32, rate: u32, lut: []const u16, scale: f16) !Matrix {
        var m: Matrix = .{ .raw = undefined, .scale = scale };
        const rp = try fmt.rateParams(rate);
        var tile: [256]u16 = undefined;
        for (0..8) |tc| for (0..8) |tr| {
            const at = (8 * tc + tr) * rp.tile_words;
            try fmt.decodeTileFp16Bits(words[at..][0..rp.tile_words], rate, lut, &tile);
            for (0..16) |r| for (0..16) |col| {
                const v: f64 = @as(f16, @bitCast(tile[r * 16 + col]));
                m.raw[(tr * 16 + r) * 128 + tc * 16 + col] = v;
            };
        };
        return m;
    }

    pub fn project(self: *const Matrix, input: *const [128]f32, columns: usize, acc: c.Accum, order: rows.Order, out: *[128]f64, error_bound: *[128]f64) void {
        var x: [128]f64 = undefined;
        var l1: f64 = 0;
        for (&x, input, 0..) |*v, f, i| {
            v.* = if (self.diagonal and i % 2 == 1) -f else f;
            l1 += @abs(f);
        }
        fmt.fwht128(&x);
        const blocks: f64 = @floatFromInt(columns / 128);
        var terms: [128]f64 = undefined;
        const inv_h = 1 / @sqrt(@as(f64, 128));
        const input_error = c.gamma(8, c.unit(.f32)) * l1 * inv_h;
        var errors: f64 = 0;
        var magnitudes: f64 = 0;
        for (out, 0..) |*v, r| {
            var term_mag: f64 = 0;
            var weight_mag: f64 = 0;
            for (&terms, x, 0..) |*t, value, j| {
                const w = self.raw[r * 128 + j];
                t.* = value * w;
                term_mag += @abs(t.*);
                weight_mag += @abs(w);
            }
            v.* = rows.sumIn(acc, order, &terms) * self.scale * blocks;
            // Each lane has 32 FMAs; two lane merges and the block chain preserve this termwise bound.
            const incoming = weight_mag * input_error;
            const reduction = c.gamma(@floatFromInt(32 + 2 + columns / 128 + 1), c.unit(.f32));
            errors += (incoming + reduction * (term_mag + incoming)) * @abs(self.scale) * blocks;
            magnitudes += @abs(v.*);
        }
        fmt.fwht128(out);
        const propagated = errors * inv_h + c.gamma(8, c.unit(.f32)) * (magnitudes + errors) * inv_h;
        for (out, error_bound, 0..) |*v, *err, i| {
            if (self.diagonal and i % 2 == 1) v.* = -v.*;
            err.* = propagated + 0x1p-126;
        }
    }
};

test "Ergo TFQ reference: repeated tiles equal the existing full-matrix float64 reference" {
    const a = std.testing.allocator;
    const rate = 4;
    const n = 256;
    const k = 256;
    const block_words = 256 * rate;
    const words = try a.alloc(u32, 4 * block_words);
    defer a.free(words);
    var rng = std.Random.DefaultPrng.init(1703);
    for (words[0..block_words]) |*w| w.* = rng.random().int(u32);
    for (1..4) |i| @memcpy(words[i * block_words ..][0..block_words], words[0..block_words]);
    const tables = fmt.buildCanonicalPwV5();
    const scales: [4]u16 = @splat(@bitCast(@as(f16, 0.0625)));
    var x: [k]f32 = undefined;
    for (x[0..128]) |*v| v.* = @floatFromInt(rng.random().intRangeAtMost(i8, -4, 4));
    @memcpy(x[128..], x[0..128]);
    var want: [n]f64 = undefined;
    try fmt.matvecRef(words, &scales, n, k, rate, &tables.lut_fp16, null, null, &x, &want);
    const matrix = try Matrix.init(words[0..block_words], rate, &tables.lut_fp16, 0.0625);
    var got: [128]f64 = undefined;
    var bound: [128]f64 = undefined;
    matrix.project(x[0..128], k, .none, .sequential, &got, &bound);
    for (want, 0..) |v, i| try std.testing.expectApproxEqAbs(v, got[i % 128], 1e-10);
}
