//! Host oracle of the decode FP8 sums: one row at a time (main), and a funnel window from staged, joined buffers.
const std = @import("std");
const funnel = @import("shared_nax_funnel.zig");

/// A bug the window oracle can plant; every one must change some output's bits.
pub const Fault = enum { none, scales_unmoved, rows_shifted, chain_carried, nax_blocked };

/// One launch's buffers: x [rows][k] bf16, w [n][k] E4M3, s [n/32][k/32] E8M0, y [rows][n] fp32.
pub const Data = struct { x: []const u16, w: []const u8, s: []const u8, y: []u32 };

/// An E4M3 code: 4 exponent bits (bias 7), 3 mantissa bits, 0x7F and 0xFF NaN, no infinities.
pub fn e4m3(code: u8) f32 {
    const sign: f32 = if (code & 0x80 != 0) -1 else 1;
    const e: u8 = (code >> 3) & 0xF;
    const m: f32 = @floatFromInt(code & 7);
    if (code & 0x7F == 0x7F) return std.math.nan(f32);
    if (e == 0) return sign * m * 0x1p-9;
    return sign * (1 + m / 8) * std.math.ldexp(@as(f32, 1), @as(i32, e) - 7);
}

/// An E8M0 scale: 2^(code - 127), 255 NaN, code 0 the kernel's 2^-127 (0x00400000).
pub fn e8m0(code: u8) f32 {
    if (code == 255) return std.math.nan(f32);
    const bits: u32 = if (code == 0) 0x00400000 else @as(u32, code) << 23;
    return @bitCast(bits);
}

pub fn bf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// K groups a simdgroup tile sums in one butterfly: 8 (split 4) while 32 tiles cover K, else 32 (`fp8_rows.splitOf`).
pub fn perTile(k: u32) u32 {
    return if ((k / 32 + 7) / 8 <= 32) 8 else 32;
}

fn weight(w: []const u8, s: []const u8, k: u32, col: usize, i: usize) f32 {
    return e4m3(w[col * k + i]) * e8m0(s[(col / 32) * (k / 32) + i / 32]);
}

/// The adjacent-pair tree of a power-of-two run: the butterfly's lane 0.
fn tree(v: []f32) f32 {
    var s: usize = 1;
    while (s < v.len) : (s *= 2) {
        var i: usize = 0;
        while (i < v.len) : (i += 2 * s) v[i] += v[i + s];
    }
    return v[0];
}

/// Group g's FMA chain over its 32 K, from `start`.
fn chain(x: []const u16, w: []const u8, s: []const u8, k: u32, col: usize, g: usize, start: f32) f32 {
    var acc = start;
    for (g * 32..g * 32 + 32) |i| acc = @mulAdd(f32, bf16(x[i]), weight(w, s, k, col, i), acc);
    return acc;
}

/// Main's output (row x, column col): each group's chain, tile roots in pair trees, the roots zero-padded to 32.
pub fn one(x: []const u16, w: []const u8, s: []const u8, k: u32, col: usize) f32 {
    const groups = k / 32;
    const per = perTile(k);
    var roots: [32]f32 = @splat(0);
    var t: usize = 0;
    while (t * per < groups) : (t += 1) {
        var v: [32]f32 = @splat(0);
        for (0..per) |j| v[j] = if (t * per + j < groups) chain(x, w, s, k, col, t * per + j, 0) else 0;
        roots[t] = tree(v[0..per]);
    }
    return tree(&roots);
}

/// Main's decode: each launch alone, its rows one at a time.
pub fn serial(ls: []const funnel.Launch, data: []const Data) void {
    for (ls, data) |l, d| {
        const k = l.proj.k;
        for (0..l.rows) |r| for (0..l.proj.n) |c| {
            d.y[r * l.proj.n + c] = @bitCast(one(d.x[r * k ..][0..k], d.w, d.s, k, c));
        };
    }
}

/// Every window of `p`: rows staged, weights and scales joined at their columns, then scattered to each launch's y.
pub fn windows(a: std.mem.Allocator, p: funnel.Plan, ls: []const funnel.Launch, data: []const Data, f: Fault) !void {
    for (p.windows) |win| try window(a, win, p.members[win.first..][0..win.count], ls, data, f);
}

fn window(a: std.mem.Allocator, win: funnel.Window, ms: []const funnel.Member, ls: []const funnel.Launch, data: []const Data, f: Fault) !void {
    // usize: an admitted window's cols * k can pass u32 (k up to max_k, cols the members' summed widths)
    const k: usize = win.k;
    const x = try a.alloc(u16, try count(win.rows, k));
    defer a.free(x);
    const w = try a.alloc(u8, try count(win.cols, k));
    defer a.free(w);
    const s = try a.alloc(u8, try count(win.cols / 32, k / 32));
    defer a.free(s);
    const y = try a.alloc(u32, try count(win.rows, win.cols));
    defer a.free(y);
    @memset(x, 0);
    @memset(w, 0);
    @memset(s, 0);
    for (ms) |m| {
        const l = ls[m.launch];
        const d = data[m.launch];
        const row = if (f == .rows_shifted and m.row > 0) m.row - 1 else m.row;
        @memcpy(x[row * k ..][0 .. l.rows * k], d.x[0 .. l.rows * k]);
        @memcpy(w[m.col * k ..][0 .. l.proj.n * k], d.w);
        const at = if (f == .scales_unmoved) 0 else m.col / 32 * (k / 32);
        @memcpy(s[at..][0..d.s.len], d.s);
    }
    sums(x, w, s, win.k, win.rows, win.cols, y, f);
    for (ms) |m| {
        const l = ls[m.launch];
        for (0..l.rows) |r| @memcpy(data[m.launch].y[r * l.proj.n ..][0..l.proj.n], y[(m.row + r) * win.cols + m.col ..][0..l.proj.n]);
    }
}

/// Elements in an x by y buffer, checked in u64 before any allocation.
fn count(x: u64, y: u64) error{Overflow}!usize {
    return std.math.cast(usize, std.math.mul(u64, x, y) catch return error.Overflow) orelse error.Overflow;
}

/// The window's sums the way its kernel runs them: tile by tile, every row and column, then one tree each output.
fn sums(x: []const u16, w: []const u8, s: []const u8, k: u32, rows: u32, cols: u32, y: []u32, f: Fault) void {
    const groups = k / 32;
    const per = perTile(k);
    const tiles = (groups + per - 1) / per;
    var carry: f32 = 0;
    for (0..cols) |c| for (0..rows) |r| {
        const xr = x[r * k ..][0..k];
        if (f == .nax_blocked) {
            y[r * cols + c] = @bitCast(blocked(xr, w, s, k, c));
            continue;
        }
        var roots: [32]f32 = @splat(0);
        for (0..tiles) |t| {
            var v: [32]f32 = @splat(0);
            for (0..per) |j| {
                const g = t * per + j;
                if (g >= groups) continue;
                v[j] = chain(xr, w, s, k, c, g, if (f == .chain_carried) carry else 0);
                carry = v[j];
            }
            roots[t] = tree(v[0..per]);
        }
        y[r * cols + c] = @bitCast(tree(&roots));
    };
}

/// The prompt NAX path's order at its exactest: one chain through 8 groups a block, the blocks summed in turn.
fn blocked(x: []const u16, w: []const u8, s: []const u8, k: u32, c: usize) f32 {
    var total: f32 = 0;
    var blk: f32 = 0;
    for (0..k / 32) |g| {
        blk = chain(x, w, s, k, c, g, if (g % 8 == 0) 0 else blk);
        if (g % 8 == 7 or g + 1 == k / 32) total += blk;
    }
    return total;
}
