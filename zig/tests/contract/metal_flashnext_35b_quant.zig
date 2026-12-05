//! 8b/g64 affine quantized table and its dot product with a bf16 row.
const std = @import("std");
const contract = @import("contract");
const er = @import("metal_flashnext_35b_err.zig");
const c = contract.spec;
const E = er.E;

pub const GROUP = 64;

pub const Table = struct {
    k: usize = 0,
    codes: []u8 = &.{},
    scales: []u16 = &.{},
    biases: []u16 = &.{},

    /// `rows` rows of `k` codes whose weights s (q - 127.5) are about +-0.4: each scale and bias a bf16.
    pub fn make(a: std.mem.Allocator, rng: std.Random, rows: usize, k: usize) !Table {
        const t: Table = .{ .k = k, .codes = try a.alloc(u8, rows * k), .scales = try a.alloc(u16, rows * k / GROUP), .biases = try a.alloc(u16, rows * k / GROUP) };
        rng.bytes(t.codes);
        for (t.scales, t.biases) |*s, *b| {
            s.* = c.toBf16(0.002 + 0.002 * rng.float(f32));
            b.* = c.toBf16(-c.fromBf16(s.*) * (127.5 + 4 * (rng.float(f32) - 0.5)));
        }
        return t;
    }

    pub fn free(t: *Table, a: std.mem.Allocator) void {
        a.free(t.codes);
        a.free(t.scales);
        a.free(t.biases);
        t.* = .{};
    }

    /// Dot of row `o` with bf16 `x` per group of 64: s*sum(q*x) + b*sum(x), bounded in exact mode.
    pub fn dot(t: Table, m: er.Mode, o: usize, x: []const u16, scratch: []f64) E {
        const groups = t.k / GROUP;
        if (m.acc != .none) {
            for (0..groups) |gi| {
                const s = c.fromBf16(t.scales[o * groups + gi]);
                const b = c.fromBf16(t.biases[o * groups + gi]);
                for (0..GROUP) |i| {
                    const at = gi * GROUP + i;
                    const xv: f64 = c.fromBf16(x[at]);
                    scratch[2 * at] = s * @as(f64, @floatFromInt(t.codes[o * t.k + at])) * xv;
                    scratch[2 * at + 1] = b * xv;
                }
            }
            return .{ .v = m.sum(scratch[0 .. 2 * t.k]) };
        }
        var sum: f64 = 0;
        var mag: f64 = 0;
        for (0..groups) |gi| {
            const s = c.fromBf16(t.scales[o * groups + gi]);
            const b = c.fromBf16(t.biases[o * groups + gi]);
            var dq: f64 = 0;
            var dx: f64 = 0;
            var aq: f64 = 0;
            var ax: f64 = 0;
            for (0..GROUP) |i| {
                const at = gi * GROUP + i;
                const xv: f64 = c.fromBf16(x[at]);
                const q: f64 = @floatFromInt(t.codes[o * t.k + at]);
                dq += q * xv;
                dx += xv;
                aq += q * @abs(xv);
                ax += @abs(xv);
            }
            sum += s * dq + b * dx;
            mag += @abs(s) * aq + @abs(b) * ax;
        }
        return .{ .v = sum, .e = c.gamma(64, er.uf) * mag };
    }
};
