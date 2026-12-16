//! SealKV Phase 2 host reference: a sealed block's residuals coded jointly through a tail-biting bitshift trellis.
const std = @import("std");
const round = @import("bf16_round");

pub const Config = struct {
    /// Channels a token holds.
    dim: u32,
    /// Tokens a sealed block holds.
    block: u32,
    /// Code bits a value costs (the trellis shift).
    bits: u4,
    /// Bits a table index reads (the trellis window).
    window: u5 = 10,
};

pub const Error = error{ InvalidConfig, BadLength, NonFinite, OutOfMemory };

const max_bf16: u16 = 0x7f7f;

/// Refuses a geometry the stream cannot hold: each window must fit the circle once, and codes fill whole bytes.
pub fn check(c: Config) Error!void {
    if (c.dim == 0 or c.block == 0 or c.bits == 0 or c.bits > 8 or c.window < c.bits or c.window > 16)
        return error.InvalidConfig;
    const n = std.math.mul(usize, c.dim, c.bits) catch return error.InvalidConfig;
    if (n < c.window or n % 8 != 0) return error.InvalidConfig;
    _ = recordBytes(c) catch return error.InvalidConfig;
}

fn recordBytes(c: Config) error{Overflow}!usize {
    const token = try std.math.add(usize, 2, @as(usize, c.dim) * c.bits / 8);
    return std.math.add(usize, try std.math.mul(usize, 2, c.dim), try std.math.mul(usize, c.block, token));
}

/// Code bytes of one token: `bits` bits a value, `dim` values.
pub fn codeBytes(c: Config) usize {
    return @as(usize, c.dim) * c.bits / 8;
}

/// One token's record: a bf16 scale, then its codes.
pub fn tokenBytes(c: Config) usize {
    return 2 + codeBytes(c);
}

/// A block's record: `dim` bf16 means, then `block` token records.
pub fn blockBytes(c: Config) Error!usize {
    try check(c);
    return recordBytes(c) catch error.InvalidConfig;
}

fn bf16Bits(v: f64) u16 {
    return round.bits(@floatCast(round.bf16(v))); // already a bf16 value: bits() only truncates
}

fn finite(h: u16) bool {
    return h & 0x7f80 != 0x7f80;
}

/// Each channel's mean over the block's tokens `x` [block][dim], to bf16; a non-finite input refuses.
pub fn blockMeans(c: Config, x: []const u16, means: []u16) Error!void {
    try check(c);
    if (x.len != @as(usize, c.block) * c.dim or means.len != c.dim) return error.BadLength;
    for (x) |h| if (!finite(h)) return error.NonFinite;
    for (means, 0..) |*m, ch| {
        var sum: f64 = 0;
        for (0..c.block) |t| sum += round.value(x[t * c.dim + ch]);
        m.* = bf16Bits(sum / @as(f64, @floatFromInt(c.block)));
    }
}

/// Writes the means record; readMeans is its inverse.
pub fn writeMeans(means: []const u16, out: []u8) void {
    for (means, 0..) |m, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], m, .little);
}

pub fn readMeans(record: []const u8, means: []u16) void {
    for (means, 0..) |*m, i| m.* = std.mem.readInt(u16, record[i * 2 ..][0..2], .little);
}

/// The `window`-bit index of value `i`: bits i * bits onward of the circular stream, least significant first.
pub fn windowAt(c: Config, stream: []const u8, i: usize) u32 {
    const n = stream.len * 8;
    var w: u32 = 0;
    for (0..c.window) |b| {
        const p = (i * c.bits + b) % n;
        w |= @as(u32, stream[p / 8] >> @intCast(p % 8) & 1) << @intCast(b);
    }
    return w;
}

/// Packs windows `w` [dim] into the stream: each window's new top `bits` bits land at their circular position.
pub fn packWindows(c: Config, w: []const u32, stream: []u8) void {
    @memset(stream, 0);
    const n = stream.len * 8;
    const keep: u5 = c.window - c.bits;
    for (w, 0..) |win, i| for (0..c.bits) |b| {
        const p = (i * c.bits + keep + b) % n;
        if ((win >> @intCast(keep + b)) & 1 != 0) stream[p / 8] |= @as(u8, 1) << @intCast(p % 8);
    };
}

/// Trellis search scratch: path costs over the 2^(window-bits) states and each step's chosen new bits.
const Search = struct {
    cost: []f64,
    next: []f64,
    back: []u8,
    path: []u32,

    fn init(a: std.mem.Allocator, states: usize, steps: usize) Error!Search {
        const cost = try a.alloc(f64, states);
        errdefer a.free(cost);
        const next = try a.alloc(f64, states);
        errdefer a.free(next);
        const back = try a.alloc(u8, try mulLen(states, steps));
        errdefer a.free(back);
        const path = try a.alloc(u32, steps);
        return .{ .cost = cost, .next = next, .back = back, .path = path };
    }

    fn deinit(s: Search, a: std.mem.Allocator) void {
        a.free(s.path);
        a.free(s.back);
        a.free(s.next);
        a.free(s.cost);
    }

    /// One pass over targets `y`; `start` pins the first state (null: free) and the cost ending in `end` (null: least).
    fn run(s: Search, c: Config, table: []const f32, y: []const f64, start: ?u32, end: ?u32) f64 {
        const states = s.cost.len;
        const branch = @as(usize, 1) << c.bits;
        for (s.cost, 0..) |*v, q| v.* = if (start == null or start.? == q) 0 else std.math.inf(f64);
        for (y, 0..) |target, i| {
            for (s.next, 0..) |*best, q| {
                best.* = std.math.inf(f64);
                for (0..branch) |j| {
                    const w = q << c.bits | j;
                    const d = target - table[w];
                    const total = s.cost[w & (states - 1)] + d * d;
                    if (total < best.*) {
                        best.* = total;
                        s.back[i * states + q] = @intCast(j);
                    }
                }
            }
            @memcpy(s.cost, s.next);
        }
        var q: usize = end orelse 0;
        if (end == null) for (s.cost, 0..) |v, at| if (v < s.cost[q]) {
            q = at;
        };
        const total = s.cost[q];
        var i = y.len;
        while (i > 0) {
            i -= 1;
            const w = q << c.bits | s.back[i * states + q];
            s.path[i] = @intCast(w);
            q = w & (states - 1);
        }
        return total;
    }
};

fn mulLen(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch error.OutOfMemory;
}

/// The least-error circular stream for targets `y` [dim], every start state searched; ties keep the lowest.
pub fn encode(a: std.mem.Allocator, c: Config, table: []const f32, y: []const f64, stream: []u8) Error!f64 {
    try check(c);
    if (y.len != c.dim or stream.len != codeBytes(c) or table.len != @as(usize, 1) << c.window) return error.BadLength;
    const states = @as(usize, 1) << (c.window - c.bits);
    const s = try Search.init(a, states, y.len);
    defer s.deinit(a);
    const best = try a.alloc(u32, y.len);
    defer a.free(best);
    var least = std.math.inf(f64);
    for (0..states) |start| {
        const cost = s.run(c, table, y, @intCast(start), @intCast(start));
        if (cost < least) {
            least = cost;
            @memcpy(best, s.path);
        }
    }
    packWindows(c, best, stream);
    return least;
}

/// The fit's Gaussian sample: SplitMix64 then Box-Muller, the same values on every host.
fn gaussian(a: std.mem.Allocator, n: usize) Error![]f64 {
    const out = try a.alloc(f64, n);
    var g = std.Random.SplitMix64.init(0x5ea1_7c0d_e5ea_1ed0);
    var i: usize = 0;
    while (i < n) : (i += 2) {
        const u1v = (@as(f64, @floatFromInt(g.next() >> 11)) + 0.5) / 0x1p53;
        const u2v = @as(f64, @floatFromInt(g.next() >> 11)) / 0x1p53;
        const r = @sqrt(-2.0 * @log(u1v));
        out[i] = r * @cos(2.0 * std.math.pi * u2v);
        if (i + 1 < n) out[i + 1] = r * @sin(2.0 * std.math.pi * u2v);
    }
    return out;
}

/// Lloyd refits after the quantile start; each refit encodes the sample in runs of this many values.
pub const fit_rounds = 6;
pub const fit_run = 256;

/// The reconstruction table for `window`/`bits`: sample quantiles spread over the states, then Lloyd refits.
pub fn fitTable(a: std.mem.Allocator, window: u5, bits: u4) Error![]f32 {
    const c: Config = .{ .dim = fit_run, .block = 1, .bits = bits, .window = window };
    try check(c);
    const size = @as(usize, 1) << window;
    // 32 values a state, and never less than one whole run: windows 1 and 2 would hold only 64 and 128
    const sample = try gaussian(a, @max(size * 32, fit_run));
    defer a.free(sample);
    const sorted = try a.dupe(f64, sample);
    defer a.free(sorted);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    const table = try a.alloc(f32, size);
    errdefer a.free(table);
    // an odd multiplier is a bijection on the indices, so a state's branches start far apart in value
    const spread: usize = @intCast((@as(u64, 0x9e37_79b9_7f4a_7c15) >> @intCast(64 - @as(u7, window))) | 1);
    for (table, 0..) |*t, w| t.* = @floatCast(sorted[((w * spread) % size * sorted.len + sorted.len / 2) / size]);
    const sum = try a.alloc(f64, size);
    defer a.free(sum);
    const count = try a.alloc(u32, size);
    defer a.free(count);
    const s = try Search.init(a, @as(usize, 1) << (window - bits), fit_run);
    defer s.deinit(a);
    for (0..fit_rounds) |_| {
        @memset(sum, 0);
        @memset(count, 0);
        var at: usize = 0;
        while (at < sample.len) : (at += fit_run) {
            const run = sample[at..][0..fit_run];
            _ = s.run(c, table, run, null, null);
            for (s.path, run) |w, v| {
                sum[w] += v;
                count[w] += 1;
            }
        }
        for (table, sum, count) |*t, total, k| if (k > 0) {
            t.* = @floatCast(total / @as(f64, @floatFromInt(k)));
        };
    }
    return table;
}

/// Seals bf16 block `x` [block][dim] into `record`: the means, then each token's residual RMS scale and codes.
pub fn sealBlock(a: std.mem.Allocator, c: Config, table: []const f32, x: []const u16, record: []u8) Error!void {
    if (record.len != try blockBytes(c) or table.len != @as(usize, 1) << c.window) return error.BadLength;
    const means = try a.alloc(u16, c.dim);
    defer a.free(means);
    try blockMeans(c, x, means);
    const y = try a.alloc(f64, c.dim);
    defer a.free(y);
    writeMeans(means, record);
    for (0..c.block) |t| {
        const row = x[t * c.dim ..][0..c.dim];
        const out = record[2 * @as(usize, c.dim) + t * tokenBytes(c) ..][0..tokenBytes(c)];
        var power: f64 = 0;
        for (y, row, means) |*v, h, m| {
            v.* = @as(f64, round.value(h)) - round.value(m);
            power += v.* * v.*;
        }
        // the RMS normalizes a residual whatever its own mean; a zero residual decodes to the means exactly
        var scale = bf16Bits(@sqrt(power / @as(f64, @floatFromInt(c.dim))));
        if (!finite(scale)) scale = max_bf16; // residuals past bf16's range keep the largest finite scale
        std.mem.writeInt(u16, out[0..2], scale, .little);
        const s: f64 = round.value(scale);
        if (s == 0) {
            @memset(out[2..], 0);
            continue;
        }
        for (y) |*v| v.* /= s;
        _ = try encode(a, c, table, y, out[2..]);
    }
}

/// Decodes `record` into bf16 `out` [block][dim]: mean plus scale times each window's entry, saturating to finite.
pub fn unsealBlock(c: Config, table: []const f32, record: []const u8, out: []u16) Error!void {
    if (record.len != try blockBytes(c) or out.len != @as(usize, c.block) * c.dim or table.len != @as(usize, 1) << c.window)
        return error.BadLength;
    for (0..c.block) |t| {
        const token = record[2 * @as(usize, c.dim) + t * tokenBytes(c) ..][0..tokenBytes(c)];
        const s: f64 = round.value(std.mem.readInt(u16, token[0..2], .little));
        for (0..c.dim) |ch| {
            const m: f64 = round.value(std.mem.readInt(u16, record[ch * 2 ..][0..2], .little));
            const v = round.bf16(m + s * table[windowAt(c, token[2..], ch)]);
            const limit: f64 = round.value(max_bf16);
            out[t * c.dim + ch] = bf16Bits(std.math.clamp(v, -limit, limit));
        }
    }
}

test {
    _ = @import("seal_kv_tcq_test.zig");
}
