//! Host oracle for the layer-major prompt plan: a toy encoder with DeepSeek V4.1's layer roles, run in either order.
const std = @import("std");
const host = @import("dsv41");
const macro = @import("ssd_macro.zig");

const Config = host.config.Config;

/// The toy row: `hc` streams of `h` fp32 values (the release's streams are [4][hidden] bf16).
pub const hc = 4;
pub const h = 4;
pub const width = hc * h;

/// A planted control: what a run gets wrong on purpose, so the oracle is shown to catch it.
pub const Fault = enum {
    none,
    /// compressed reads take every block the source has emitted, not only those ending at or before the row
    unmasked,
    /// layer-major keeps one chunk of streams, as main's chunk buffers do, instead of the whole prompt's
    chunk_carry,
    /// layer-major runs a layer's chunks last to first
    reversed,
};

/// Everything a run leaves: the streams entering the decoder, then every layer's keys and compressed blocks.
pub const State = struct {
    rows: u32,
    layers: u32,
    x: []f32,
    kv: []f32,
    comp: []f32,
    filled: []u32,
    partial: []f32,

    pub fn init(a: std.mem.Allocator, rows: u32, layers: u32) !State {
        const x = try a.alloc(f32, @as(usize, rows) * width);
        errdefer a.free(x);
        const kv = try a.alloc(f32, @as(usize, rows) * layers);
        errdefer a.free(kv);
        const comp = try a.alloc(f32, @as(usize, rows) * layers);
        errdefer a.free(comp);
        const filled = try a.alloc(u32, layers);
        errdefer a.free(filled);
        const partial = try a.alloc(f32, layers);
        for ([_][]f32{ x, kv, comp, partial }) |s| @memset(s, 0);
        @memset(filled, 0);
        return .{ .rows = rows, .layers = layers, .x = x, .kv = kv, .comp = comp, .filled = filled, .partial = partial };
    }

    pub fn deinit(s: *State, a: std.mem.Allocator) void {
        a.free(s.x);
        a.free(s.kv);
        a.free(s.comp);
        a.free(s.filled);
        a.free(s.partial);
        s.* = undefined;
    }

    /// Whether two runs left the same bytes everywhere: streams, keys, blocks, fill counts and open block sums.
    pub fn same(s: *const State, o: *const State) bool {
        const eq = std.mem.eql;
        return eq(u8, std.mem.sliceAsBytes(s.x), std.mem.sliceAsBytes(o.x)) and
            eq(u8, std.mem.sliceAsBytes(s.kv), std.mem.sliceAsBytes(o.kv)) and
            eq(u8, std.mem.sliceAsBytes(s.comp), std.mem.sliceAsBytes(o.comp)) and
            eq(u32, s.filled, o.filled) and
            eq(u8, std.mem.sliceAsBytes(s.partial), std.mem.sliceAsBytes(o.partial));
    }
};

/// Positions a compressed block covers, by compress ratio (the toy's own odd widths, so blocks straddle chunks).
pub fn blockOf(ratio: u32) u32 {
    return 2 * ratio + 1;
}

/// A deterministic fp32 constant for (layer, lane, salt), exactly representable and in [-1, 1).
fn coef(layer: u32, lane: u32, salt: u32) f32 {
    var z: u32 = (layer *% 0x9e3779b1) ^ (lane *% 0x85ebca77) ^ (salt *% 0xc2b2ae3d);
    z ^= z >> 15;
    z *%= 0x2c1b3c6d;
    z ^= z >> 12;
    const m: i32 = @as(i32, @intCast(z >> 20)) - 2048;
    return @as(f32, @floatFromInt(m)) / 2048.0;
}

/// Runs every encoder pass of `c` over the prompt `ids` in `mode`, with chunks ending at `ends`.
pub fn run(a: std.mem.Allocator, c: *const Config, ids: []const u32, ends: []const u32, mode: macro.Mode, fault: Fault) !State {
    const d = try macro.encoderLayers(c);
    const rows = try macro.checkEnds(ends, std.math.maxInt(u32));
    if (rows != ids.len) return error.BadRows;
    var s = try State.init(a, rows, d);
    errdefer s.deinit(a);
    const span = try a.alloc(f32, @as(usize, rows) * width);
    defer a.free(span);
    var order: macro.Order = .{ .mode = mode, .ends = ends, .layers = d };
    const steps = try a.alloc(macro.Step, order.len());
    defer a.free(steps);
    var n: usize = 0;
    while (order.next()) |st| : (n += 1) steps[n] = st;
    if (fault == .reversed and mode == .layer_major) {
        for (0..d) |l| std.mem.reverse(macro.Step, steps[l * ends.len ..][0..ends.len]);
    }
    for (steps) |st| {
        const local = fault == .chunk_carry and mode == .layer_major;
        const base: usize = if (local) 0 else st.a;
        const xs = s.x[base * width ..][0 .. (st.b - st.a) * width];
        if (st.first) embed(xs, ids[st.a..st.b]);
        try pass(c, &s, st, xs, ids[st.a..st.b], span, fault);
    }
    return s;
}

fn embed(xs: []f32, ids: []const u32) void {
    for (ids, 0..) |id, r| for (0..width) |i| {
        xs[r * width + i] = coef(id, @intCast(i), 7);
    };
}

/// One layer over one chunk: Engram input, keys, the source's blocks, then window and compressed reads per row.
fn pass(c: *const Config, s: *State, st: macro.Step, xs: []f32, ids: []const u32, span: []f32, fault: Fault) !void {
    const L = st.layer;
    const R = s.rows;
    const ratio = c.compressRatio(L);
    if (c.isEngram(L)) for (ids, 0..) |id, r| for (0..width) |i| {
        xs[r * width + i] += coef(L, @intCast(i), id);
    };
    const keys = s.kv[@as(usize, L) * R ..][0..R];
    for (st.a..st.b) |p| {
        var k: f32 = 0;
        for (0..width) |i| k += xs[(p - st.a) * width + i] * coef(L, @intCast(i), 1);
        keys[p] = k;
    }
    if (ratio != 0 and c.kvSource(L) == L) {
        const blk = blockOf(ratio);
        for (st.a..st.b) |p| {
            s.partial[L] += keys[p];
            if ((p + 1) % blk != 0) continue;
            s.comp[@as(usize, L) * R + s.filled[L]] = s.partial[L];
            s.filled[L] += 1;
            s.partial[L] = 0;
        }
    }
    const out = span[0..xs.len];
    for (st.a..st.b) |p| {
        var win: f32 = 0;
        const lo = (p + 1) -| c.window;
        for (lo..p + 1) |t| win += keys[t] * coef(L, @intCast(p - t), 2);
        var cmp: f32 = 0;
        if (ratio != 0) {
            const src = c.kvSource(L) orelse return error.NoSource;
            const blk = blockOf(c.compressRatio(src));
            const seen: usize = if (fault == .unmasked) s.filled[src] else (p + 1) / blk;
            if (seen > s.filled[src]) return error.BlockNotReady;
            for (0..seen) |j| cmp += s.comp[@as(usize, src) * R + j] * coef(L, @intCast(j), 3);
        }
        const r = p - st.a;
        for (0..width) |i| {
            const lane: u32 = @intCast(i);
            out[r * width + i] = xs[r * width + i] + win * coef(L, lane, 4) - cmp * coef(L, lane, 5);
        }
    }
    @memcpy(xs, out);
}
