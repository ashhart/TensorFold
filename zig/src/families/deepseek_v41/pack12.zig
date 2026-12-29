//! TF_DSV41_PACK12: router gates and mHC mixers held a second time in 12 bits, exact, for decode windows to read.

const std = @import("std");
const cuda = @import("cuda");
const shapes = @import("kernels_shapes.zig");
const rg = shapes.rg;
const mhc = shapes.mhc;

pub const name: [:0]const u8 = "TF_DSV41_PACK12";

/// The switch's two bits: 1 the gates, 2 the mixers.
pub const Parts = packed struct(u2) { gates: bool = false, mixers: bool = false };

/// Eight codes (sign at bit 15, four exponent bits at 10..7, mantissa at 6..0) as pack12.cuh's three words.
fn words(c: *const [8]u16) [3]u32 {
    var w: [3]u32 = undefined;
    for (&w, 0..) |*x, i| x.* = c[2 * i] | @as(u32, c[2 * i + 1]) << 16;
    const last = c[6] | @as(u32, c[7]) << 16;
    w[0] |= (last & 0x000f000f) << 11;
    w[1] |= (last >> 4 & 0x000f000f) << 11;
    w[2] |= ((last >> 8 & 0x00070007) | (last >> 12 & 0x00080008)) << 11;
    return w;
}

fn put(out: []u8, at: usize, w: []const u32) void {
    @memcpy(out[at..][0 .. 4 * w.len], std.mem.sliceAsBytes(w));
}

/// A router gate [E, 5120] for router_pack12.cuh: a power of two for each lane of a row, 160 values.
pub const gate = struct {
    const lanes = 32;
    pub const groups = 5; // a row's groups of 4 x 8 values a lane, 1,024 columns
    const head = 64;
    const codes = groups * 3 * 512;
    pub const kept_bytes = 2048;
    /// With more than one group in this many kept in BF16 a twin saves too little: the gate stays as it is.
    const kept_share = 20;

    pub const Packed = struct { bytes: []align(16) u8, kept: usize };

    /// Bytes a twin of `E` rows takes at most.
    pub fn most(E: usize) usize {
        return E * (head + codes) + E * groups / kept_share * kept_bytes;
    }

    /// Null: too many groups hold a value no code gives.
    pub fn pack(a: std.mem.Allocator, w: []const u16) !?Packed {
        const E = w.len / rg.D;
        if (E == 0 or w.len % rg.D != 0) return error.Shape;
        var out: std.array_list.Aligned(u8, .@"16") = .empty;
        errdefer out.deinit(a);
        try out.appendNTimes(a, 0, E * (head + codes));
        var kept: u32 = 0;
        for (0..E) |e| {
            const row = w[e * rg.D ..][0..rg.D];
            var wide: u32 = 0;
            for (0..lanes) |l| {
                const t = top(row, l);
                out.items[e * head + l] = @intCast(t + 112);
                const inverse = std.math.scalbn(@as(f64, 1), 15 - t);
                for (0..groups) |g| {
                    var q: [12]u32 = undefined;
                    for (0..4) |v| {
                        var c: [8]u16 = undefined;
                        for (row[((g * 4 + v) * lanes + l) * 8 ..][0..8], &c) |x, *y| {
                            const fits = code(x, inverse);
                            if (fits == null) wide |= @as(u32, 1) << @intCast(g);
                            y.* = fits orelse 0;
                        }
                        q[3 * v ..][0..3].* = words(&c);
                    }
                    for (0..3) |i| put(out.items, E * head + e * codes + (3 * g + i) * 512 + l * 16, q[4 * i ..][0..4]);
                }
            }
            put(out.items, e * head + 32, &.{ wide, kept });
            for (0..groups) |g| if (wide >> @intCast(g) & 1 != 0) {
                try out.appendSlice(a, std.mem.sliceAsBytes(row[g * 1024 ..][0..1024]));
                kept += 1;
            };
        }
        if (kept > E * groups / kept_share) {
            out.deinit(a);
            return null;
        }
        return .{ .bytes = try out.toOwnedSlice(a), .kept = kept };
    }

    /// The largest exponent among a lane's values that its scale, a normal fp32, can stand for.
    fn top(row: *const [rg.D]u16, l: usize) i32 {
        var t: u16 = 0;
        for (0..groups * 4) |j| for (row[(j * lanes + l) * 8 ..][0..8]) |x| {
            const e = x >> 7 & 0xff;
            if (e <= 142) t = @max(t, e);
        };
        return t;
    }

    /// The code that times the lane's power of two is `x`: the upper half of an fp32 below 2^-111; null: there is none.
    fn code(x: u16, inverse: f64) ?u16 {
        const v = @as(f64, @as(f32, @bitCast(@as(u32, x) << 16))) * inverse;
        const c: u32 = @bitCast(@as(f32, @floatCast(v)));
        if (c & 0x7800ffff != 0 or @as(f64, @as(f32, @bitCast(c))) != v) return null;
        return @intCast(c >> 16);
    }
};

/// A site's mixer [24, 4 x 5120] for mhc_pack12.cuh: a tile a CTA, sixteen binades for each kind's 128 columns.
pub const mixer = struct {
    pub const kinds = 24;
    pub const columns = 4 * rg.D;
    const tiles = 4 * mhc.NB;
    const body = 36 * mhc.NT;
    pub const lines_max = 4;

    pub const Packed = struct { bytes: []align(16) u8, lines: u8, odd: usize };

    fn tileBytes(lines: usize) usize {
        return 128 * lines + body;
    }

    /// Bytes a twin takes with `lines` lines of 128 bytes at each tile's head.
    pub fn bytes(lines: usize) usize {
        return tiles * tileBytes(lines);
    }

    const Window = struct { low: u8, in: usize };

    /// The sixteen binades that hold the most of the values.
    fn window(v: *const [128]u16) Window {
        var n: [256]usize = @splat(0);
        for (v) |x| n[x >> 7 & 0xff] += 1;
        var in: usize = 0;
        for (n[0..16]) |c| in += c;
        var best: Window = .{ .low = 0, .in = in };
        for (1..241) |b| {
            in = in + n[b + 15] - n[b - 1];
            if (in > best.in) best = .{ .low = @intCast(b), .in = in };
        }
        return best;
    }

    /// Null: a tile has more values outside its windows than four lines hold.
    pub fn pack(a: std.mem.Allocator, w: []const u16) !?Packed {
        if (w.len != kinds * columns) return error.Shape;
        var low: [tiles][kinds]u8 = undefined;
        var worst: usize = 0;
        var odd: usize = 0;
        for (&low, 0..) |*tile, i| {
            var out: usize = 0;
            for (tile, 0..) |*b, m| {
                const best = window(w[m * columns + i * 128 ..][0..128]);
                b.* = best.low;
                out += 128 - best.in;
            }
            worst = @max(worst, out);
            odd += out;
        }
        const lines: usize = @max(1, std.math.divCeil(usize, worst + 8, 32) catch unreachable);
        if (lines > lines_max) return null;
        const out = try a.alignedAlloc(u8, .@"16", bytes(lines));
        for (&low, 0..) |*tile, i| {
            const at = out[i * tileBytes(lines) ..][0..tileBytes(lines)];
            var head: [32 * lines_max]u32 = @splat(0xffff);
            for (0..8) |s| head[s] = tile[s] | @as(u32, tile[s + 8]) << 8 | @as(u32, tile[s + 16]) << 16;
            var n: usize = 8;
            for (0..mhc.NT) |t| {
                var q: [9]u32 = undefined;
                for (0..3) |v| {
                    const m = (t >> 4) + 8 * v;
                    const col = (t & 15) * 8;
                    var c: [8]u16 = undefined;
                    for (w[m * columns + i * 128 + col ..][0..8], &c, col..) |x, *y, k| {
                        const e = (x >> 7 & 0xff) -% tile[m];
                        y.* = if (e < 16) (x & 0x807f) | e << 7 else 0;
                        if (e < 16) continue;
                        head[n] = @as(u32, x) << 16 | @as(u32, @intCast(128 * m + k));
                        n += 1;
                    }
                    q[3 * v ..][0..3].* = words(&c);
                }
                put(at, 128 * lines + t * 16, q[0..4]);
                put(at, 128 * lines + (mhc.NT + t) * 16, q[4..8]);
                put(at, 128 * lines + 2 * mhc.NT * 16 + t * 4, q[8..9]);
            }
            put(at, 0, head[0 .. 32 * lines]);
        }
        return .{ .bytes = out, .lines = @intCast(lines), .odd = odd };
    }
};

/// packed_kernel's instances (rows a tile, warps), one for every row tile of the narrow kernel.
pub const row_tiles = [_][2]u32{ .{ 1, 4 }, .{ 2, 4 }, .{ 3, 4 }, .{ 4, 8 }, .{ 5, 8 }, .{ 6, 8 }, .{ 8, 8 }, .{ 9, 2 }, .{ 10, 2 }, .{ 12, 2 }, .{ 16, 2 } };

pub const Functions = struct {
    gate: [row_tiles.len]cuda.Function,
    /// a boundary, a site from stream 0, a site with a carried pre-mix: mhc.instances 0, 2 and 4
    mixer: [3]cuda.Function,
    gate_check: cuda.Function,
    mixer_check: cuda.Function,

    /// `m_rg`: router_gemv's module, `m_mhc`: mhc_cuda's.
    pub fn resolve(m_rg: cuda.Module, m_mhc: cuda.Module) !Functions {
        var f: Functions = undefined;
        inline for (row_tiles, 0..) |t, i| f.gate[i] = try m_rg.function(std.fmt.comptimePrint("_ZN8dsv41_rg13packed_kernelILi{d}ELi{d}EEEvNS_4ArgsE", .{ t[0], t[1] }));
        inline for (.{ "1ELi6", "0ELi5", "0ELi6" }, 0..) |s, i| f.mixer[i] = try m_mhc.function("_ZN9dsv41_mhc15boundary_kernelILb" ++ s ++ "ELb1ELb0ELb0ELb1EEEvNS_4ArgsE");
        f.gate_check = try m_rg.function("tf_dsv41_router_pack12_check");
        f.mixer_check = try m_mhc.function("tf_dsv41_mhc_pack12_check");
        return f;
    }

    /// Adds to `bad` how many values of `t`, read as the kernels above read them, are not those of the matrix at `w`.
    pub fn check(f: *const Functions, s: cuda.Stream, w: u64, t: Twin, bad: u64) !void {
        const is_gate = t.lines == 0;
        var args: cuda.Args = .{};
        args.add(w);
        args.add(t.at);
        args.add(bad);
        args.add(@as(c_int, @intCast(if (is_gate) t.plain / (2 * rg.D) else t.lines)));
        try cuda.launch.launch(if (is_gate) f.gate_check else f.mixer_check, .{
            .grid = if (is_gate) .{ .x = @intCast(t.plain / (2 * rg.D)) } else .{ .x = mhc.NB, .y = 4 },
            .block = .{ .x = if (is_gate) 32 else mhc.NT },
        }, s, &args);
    }
};

/// A matrix in 12 bits at `at`, for the one of `plain` bytes whose address the programs carry.
pub const Twin = struct {
    at: u64,
    bytes: u64,
    plain: u64,
    /// a mixer's lines at each tile's head; 0: a gate
    lines: u8 = 0,
};

/// kernels_ops.zig swaps a twin in at its launch: the programs, the options and the kept sessions' identity stay.
pub const Set = struct {
    f: Functions,
    /// by the BF16 matrix's address
    twins: std.AutoHashMapUnmanaged(u64, Twin) = .empty,
    /// the names of the matrices that have a twin in one number, for the ranks to compare
    digest: u64 = 0,

    pub const Router = struct { f: cuda.Function, warps: u32 };

    /// All of the narrow kernel's launches: every window the L2 prefetch runs for (up to 16 rows) reads its gate.
    pub fn router(s: *const Set, a: *rg.Args, rt: u32) ?Router {
        const t = s.twins.get(a.w) orelse return null;
        for (row_tiles, s.f.gate) |tile, f| if (tile[0] == rt) {
            a.w = t.at;
            return .{ .f = f, .warps = tile[1] };
        };
        return null;
    }

    /// R1's boundaries that also project the next site's coefficients (`i`: mhc.instances).
    pub fn boundary(s: *const Set, a: *mhc.Args, i: usize) ?cuda.Function {
        if (a.spin < 0 or (i != 0 and i != 2 and i != 4)) return null;
        const t = s.twins.get(a.@"fn") orelse return null;
        a.@"fn" = t.at;
        a.lines = t.lines;
        return s.f.mixer[i / 2];
    }
};

test {
    _ = @import("pack12_test.zig");
}
