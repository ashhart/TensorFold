//! SealKV Phase 2 trellis-coded residuals (arXiv:2612.02036): circular `bits*dim`-bit stream; windows index a table.
const std = @import("std");
const bf16_round = @import("bf16_round.zig");
const seal_kv = @import("seal_kv.zig");
const Config = seal_kv.Config;
const Error = seal_kv.Error;

pub const Table = [1024]f32; // up to 2^10 window entries; the first 2^trellis_window are used
pub const code_std: f64 = 2; // the codebook targets N(0, code_std^2)

const fit_rows = 96;
const fit_t = 128;
const fit_iters = 10;
const fit_seed = 0x5ea12b9c;
const cptc_a0: u16 = 0x39C0; // the paper's L=10 constants (a0=231, a1=312, shifted left 16-L)
const cptc_a1: u16 = 0x4E00;

/// The window's table cell: `x0+x1` in [0,126]; h<64 reads the cell, h>=64 negates cell 126-h.
fn hIndex(w: u32) u8 {
    const x0: u32 = (@as(u32, cptc_a0) * w % 0x10000) >> 10;
    const x1: u32 = (@as(u32, cptc_a1) * w % 0x10000) >> 10;
    return @intCast(x0 + x1);
}

/// Deterministic table fit: cell-quantile means from the index histogram, then Viterbi-assigned Lloyd refits on E2M5.
pub fn fitTable(cfg: Config, alloc: std.mem.Allocator) (Error || std.mem.Allocator.Error)!Table {
    try seal_kv.validateTrellis(cfg);
    const l = cfg.trellis_window;
    const entries = @as(usize, 1) << l;
    var cells: [64]f32 = undefined;
    var table: Table = undefined;
    var counts: [127]u32 = undefined;
    @memset(&counts, 0);
    for (0..entries) |w| counts[hIndex(@intCast(w))] += 1;
    initCells(&counts, &cells);
    expand(&table, &cells, entries);
    var rng = std.Random.DefaultPrng.init(fit_seed);
    const r = rng.random();
    var sample: [fit_rows * fit_t]f32 = undefined;
    for (&sample) |*x| x.* = r.floatNorm(f32) * @as(f32, @floatCast(code_std));
    var vit = try Viterbi.init(alloc, cfg, fit_t);
    defer vit.deinit(alloc);
    var sums: [64]f64 = undefined;
    var ncell: [64]u32 = undefined;
    for (0..fit_iters) |_| {
        @memset(&sums, 0);
        @memset(&ncell, 0);
        for (0..fit_rows) |row| {
            const seg = sample[row * fit_t ..][0..fit_t];
            vit.assign(&table, seg);
            for (vit.path, 0..) |w, d| {
                const h = hIndex(w);
                const neg = h >= 64;
                const c = if (neg) 126 - h else h;
                sums[c] += if (neg) -seg[d] else seg[d];
                ncell[c] += 1;
            }
        }
        for (0..64) |c| {
            if (ncell[c] > 0) cells[c] = e2m5(sums[c] / @as(f64, @floatFromInt(ncell[c])));
        }
        expand(&table, &cells, entries);
    }
    return table;
}

/// Cell quantile init: each h-bucket's standard-normal cell gets its conditional mean, doubled and E2M5-rounded.
fn initCells(counts: *const [127]u32, cells: *[64]f32) void {
    var cum: f64 = 0;
    var total: f64 = 0;
    for (counts) |n| total += @floatFromInt(n);
    for (0..64) |c| {
        const lo = cum / total;
        cum += @floatFromInt(counts[c]);
        const hi = cum / total;
        cells[c] = e2m5(code_std * condMean(lo, hi));
    }
}

/// Expand the mirrored cells into the full window-indexed lookup.
fn expand(table: *Table, cells: *const [64]f32, entries: usize) void {
    for (0..entries) |w| {
        const h = hIndex(@intCast(w));
        table[w] = if (h < 64) cells[h] else -cells[126 - h];
    }
}

/// E[Z | lo <= Phi(Z) <= hi] for standard-normal Z.
fn condMean(lo: f64, hi: f64) f64 {
    const a = if (lo <= 0) 0 else normPdf(invNorm(lo));
    const b = if (hi >= 1) 0 else normPdf(invNorm(hi));
    return (a - b) / (hi - lo);
}

fn normPdf(x: f64) f64 {
    return @exp(-0.5 * x * x) / 2.5066282746310005;
}

/// Nearest representable E2M5 value: 2 exp bits biased 1, 5 mantissa bits, denormals at exp 0; sign carries through.
fn e2m5(v: f64) f32 {
    if (!std.math.isFinite(v) or v == 0) return 0;
    const a = @abs(v);
    var best: f64 = 0;
    var best_d = std.math.inf(f64);
    for (0..4) |e| {
        for (0..32) |m| {
            const rep = if (e == 0) @as(f64, @floatFromInt(m)) / 32 else (1 + @as(f64, @floatFromInt(m)) / 32) * std.math.ldexp(@as(f64, 1), @intCast(e - 1));
            const d = @abs(rep - a);
            if (d < best_d) {
                best_d = d;
                best = rep;
            }
        }
    }
    return @floatCast(if (v < 0) -best else best);
}

/// Standard-normal inverse CDF (Acklam's rational approximation), for the quantile init.
fn invNorm(p: f64) f64 {
    const a = [_]f64{ -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00 };
    const b = [_]f64{ -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01 };
    const c = [_]f64{ -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00 };
    const d = [_]f64{ 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00 };
    const plow = 0.02425;
    const phigh = 1 - plow;
    var q: f64 = undefined;
    var x: f64 = undefined;
    if (p < plow) {
        q = @sqrt(-2 * @log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else if (p <= phigh) {
        q = p - 0.5;
        const r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    } else {
        q = @sqrt(-2 * @log(1 - p));
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    return x;
}

/// Joint-state Viterbi over the circular bitstream: (start, current) pairs keep the exact tail-biting constraint.
const Viterbi = struct {
    l: u5,
    b: u5,
    t_len: usize,
    states: usize, // 2^(l-b)
    join: usize, // states for free runs, states*states for tail-biting
    cost: []f64,
    next: []f64,
    parents: []u16, // [t][join] winning window per joint state
    path: []u16, // [t] windows of the chosen path

    fn init(alloc: std.mem.Allocator, cfg: Config, t_len: usize) (Error || std.mem.Allocator.Error)!Viterbi {
        const states = @as(usize, 1) << @intCast(cfg.trellis_window - cfg.bits);
        const join = states * states;
        const v: Viterbi = .{
            .l = cfg.trellis_window,
            .b = cfg.bits,
            .t_len = t_len,
            .states = states,
            .join = join,
            .cost = try alloc.alloc(f64, join),
            .next = try alloc.alloc(f64, join),
            .parents = try alloc.alloc(u16, t_len * join),
            .path = try alloc.alloc(u16, t_len),
        };
        return v;
    }

    fn deinit(self: *Viterbi, alloc: std.mem.Allocator) void {
        alloc.free(self.cost);
        alloc.free(self.next);
        alloc.free(self.parents);
        alloc.free(self.path);
    }

    /// Free-boundary pass used by the table fit: every state costs 0 at t=0.
    fn assign(self: *Viterbi, table: *const Table, z: []const f32) void {
        self.forward(table, z, false);
        var best: usize = 0;
        for (1..self.states) |j| {
            if (self.cost[j] < self.cost[best]) best = j;
        }
        self.trace(best);
    }

    /// Exact tail-biting pass: each start state costs 0 at (s0,s0); the winner must end at s0.
    fn encode(self: *Viterbi, table: *const Table, z: []const f32) void {
        self.forward(table, z, true);
        var best: usize = 0;
        var s0: usize = 0;
        while (s0 < self.states) : (s0 += 1) {
            const j = s0 * self.states + s0;
            if (self.cost[j] < self.cost[best]) best = j;
        }
        self.trace(best);
    }

    fn forward(self: *Viterbi, table: *const Table, z: []const f32, tail: bool) void {
        const b = self.b;
        const mask = self.states - 1;
        const branches = @as(usize, 1) << b;
        const starts = if (tail) self.states else 1;
        for (0..self.join) |j| self.cost[j] = std.math.inf(f64);
        if (tail) {
            for (0..self.states) |s0| self.cost[s0 * self.states + s0] = 0;
        } else {
            for (0..self.states) |s| self.cost[s] = 0;
        }
        for (0..self.t_len) |t| {
            const parents = self.parents[t * self.join ..][0..self.join];
            for (0..self.join) |j| self.next[j] = std.math.inf(f64);
            for (0..starts) |s0| {
                const base = s0 * self.states;
                for (0..self.states) |sp| {
                    for (0..branches) |g| {
                        const w: u16 = @intCast((sp << @intCast(b)) | g);
                        const pre = base + (w & mask);
                        const cand = self.cost[pre] + emit(table[w], z[t]);
                        const j = base + sp;
                        if (cand < self.next[j]) {
                            self.next[j] = cand;
                            parents[j] = w;
                        }
                    }
                }
            }
            const tmp = self.cost;
            self.cost = self.next;
            self.next = tmp;
        }
    }

    fn trace(self: *Viterbi, best: usize) void {
        const mask = self.states - 1;
        const s0part = best / self.states;
        var idx = best;
        var t = self.t_len;
        while (t > 0) {
            t -= 1;
            const w = self.parents[t * self.join + idx];
            self.path[t] = w;
            idx = s0part * self.states + (w & mask);
        }
    }
};

fn emit(code: f32, z: f32) f64 {
    const d = @as(f64, z) - @as(f64, code);
    return d * d;
}

/// `count` low bits of `val` into the circular stream at `off`, LSB-first, wrapping mod `total`.
fn putBits(stream: []u8, off: usize, total: usize, count: u5, val: u32) void {
    var i: usize = 0;
    while (i < count) : (i += 1) {
        const bit = (off + i) % total;
        stream[bit / 8] |= @as(u8, @intCast((val >> @intCast(i)) & 1)) << @intCast(bit % 8);
    }
}

/// The l-bit circular window at code position d: bit i comes from stream bit (b*d+i) mod bT.
fn readWindow(stream: []const u8, l: u5, off: usize, total: usize) u16 {
    var w: u16 = 0;
    for (0..l) |i| {
        const bit = (off + i) % total;
        w |= @as(u16, stream[bit / 8] >> @intCast(bit % 8) & 1) << @intCast(i);
    }
    return w;
}

/// Phase-1 mean record, then per token a bf16 residual scale and the stream from the exact tail-biting Viterbi.
pub fn sealBlockTrellis(cfg: Config, table: *const Table, rows: []const u16, out: []u8, alloc: std.mem.Allocator) (Error || std.mem.Allocator.Error)!usize {
    try seal_kv.validateTrellis(cfg);
    const cells = @as(usize, cfg.block) * cfg.dim;
    if (rows.len != cells) return error.RowsLength;
    if (out.len < seal_kv.blockBytes(cfg)) return error.OutputTooShort;
    var mu: [seal_kv.max_dim]f32 = undefined;
    var at = try seal_kv.putMeanRecord(cfg, rows, out, &mu);
    var vit = try Viterbi.init(alloc, cfg, cfg.dim);
    defer vit.deinit(alloc);
    const dim = cfg.dim;
    const code_bytes = (dim * cfg.bits + 7) / 8;
    const total = dim * cfg.bits;
    var z: [seal_kv.max_dim]f32 = undefined;
    var t: usize = 0;
    while (t < cfg.block) : (t += 1) {
        var m: f64 = 0;
        var m2: f64 = 0;
        for (0..dim) |d| {
            const e = @as(f64, bf16_round.value(rows[t * dim + d])) - mu[d];
            z[d] = @floatCast(e);
            m += e;
            m2 += e * e;
        }
        m /= @floatFromInt(dim);
        const rho = @max(@sqrt(@max(m2 / @as(f64, @floatFromInt(dim)) - m * m, 0)), 1e-6);
        const a_bits = seal_kv.scaleBits(rho / code_std);
        std.mem.writeInt(u16, out[at..][0..2], a_bits, .little);
        const a = bf16_round.value(a_bits);
        const rec = out[at + 2 ..][0..code_bytes];
        @memset(rec, 0);
        if (a == 0) {
            at += 2 + code_bytes;
            continue;
        }
        for (0..dim) |d| z[d] = @floatCast(@as(f16, @floatCast(std.math.clamp(z[d] / a, -6e4, 6e4))));
        vit.encode(table, z[0..dim]);
        for (0..dim) |d| {
            putBits(rec, (cfg.bits * d + cfg.trellis_window - cfg.bits) % total, total, cfg.bits, vit.path[d] >> @intCast(cfg.trellis_window - cfg.bits));
        }
        at += 2 + code_bytes;
    }
    return at;
}

/// Inverse of `sealBlockTrellis`: each window looks up its reconstruction scaled by its bf16 scale, plus the mean.
pub fn unsealBlockTrellis(cfg: Config, table: *const Table, rec: []const u8, out_rows: []u16) Error!void {
    try seal_kv.validateTrellis(cfg);
    const cells = @as(usize, cfg.block) * cfg.dim;
    if (rec.len < seal_kv.blockBytes(cfg)) return error.RecordTooShort;
    if (out_rows.len != cells) return error.RowsLength;
    var mu: [seal_kv.max_dim]f32 = undefined;
    var at = try seal_kv.getMeanRecord(cfg, rec, &mu);
    const dim = cfg.dim;
    const code_bytes = (dim * cfg.bits + 7) / 8;
    const total = dim * cfg.bits;
    var t: usize = 0;
    while (t < cfg.block) : (t += 1) {
        const a = bf16_round.value(std.mem.readInt(u16, rec[at..][0..2], .little));
        if (!std.math.isFinite(a)) return error.NonfiniteRecord;
        const stream = rec[at + 2 ..][0..code_bytes];
        for (0..dim) |d| {
            const w = readWindow(stream, cfg.trellis_window, cfg.bits * d, total);
            out_rows[t * dim + d] = bf16_round.bits(bf16_round.round32(a * table[w] + mu[d]));
        }
        at += 2 + code_bytes;
    }
}

test "trellis: deterministic table fit and bytes" {
    const cfg: Config = .{ .dim = 32, .block = 4, .bits = 4 };
    var t1 = try fitTable(cfg, std.testing.allocator);
    var t2 = try fitTable(cfg, std.testing.allocator);
    try std.testing.expectEqualSlices(f32, t1[0 .. @as(usize, 1) << cfg.trellis_window], t2[0 .. @as(usize, 1) << cfg.trellis_window]);
    var rng = std.Random.DefaultPrng.init(0x7e11);
    const r = rng.random();
    var rows: [4 * 32]u16 = undefined;
    for (&rows) |*x| x.* = bf16_round.bits(r.floatNorm(f32));
    var a: [256]u8 = undefined;
    var b: [256]u8 = undefined;
    _ = try sealBlockTrellis(cfg, &t1, &rows, &a, std.testing.allocator);
    _ = try sealBlockTrellis(cfg, &t1, &rows, &b, std.testing.allocator);
    try std.testing.expectEqualSlices(u8, a[0..seal_kv.blockBytes(cfg)], b[0..seal_kv.blockBytes(cfg)]);
}

test "trellis: 4-bit effective bits beat the scalar path on Gaussian and offset blocks" {
    const cfg: Config = .{ .dim = 64, .block = 8, .bits = 4 };
    var table = try fitTable(cfg, std.testing.allocator);
    var rng = std.Random.DefaultPrng.init(0xa55);
    const r = rng.random();
    var rows: [8 * 64]u16 = undefined;
    var rec: [8 * 64]u8 = undefined;
    var back: [8 * 64]u16 = undefined;
    var sback: [8 * 64]u16 = undefined;
    var offset: [64]f32 = undefined;
    for (0..2) |kind| {
        for (&offset) |*o| o.* = if (kind == 0) 0 else r.floatNorm(f32) * 1.5;
        for (0..8) |t| for (0..64) |d| {
            rows[t * 64 + d] = bf16_round.bits(offset[d] + r.floatNorm(f32));
        };
        _ = try sealBlockTrellis(cfg, &table, &rows, &rec, std.testing.allocator);
        try unsealBlockTrellis(cfg, &table, rec[0..seal_kv.blockBytes(cfg)], &back);
        _ = try seal_kv.sealBlock(cfg, &rows, &rec);
        try seal_kv.unsealBlock(cfg, rec[0..seal_kv.blockBytes(cfg)], &sback);
        var dt: f64 = 0;
        var ds: f64 = 0;
        for (rows, back, sback) |w, t_, s_| {
            const e1 = @as(f64, bf16_round.value(w)) - bf16_round.value(t_);
            const e2 = @as(f64, bf16_round.value(w)) - bf16_round.value(s_);
            dt += e1 * e1;
            ds += e2 * e2;
        }
        const n: f64 = 8 * 64;
        const beff_t = -0.5 * std.math.log2(dt / n);
        const beff_s = -0.5 * std.math.log2(ds / n);
        std.debug.print("trellis-4b kind={d}: eff={d:.2} scalar={d:.2}\n", .{ kind, beff_t, beff_s });
        try std.testing.expect(beff_t > beff_s);
    }
}

test "trellis: 2-bit payload still reconstructs through the mean record" {
    const cfg: Config = .{ .dim = 64, .block = 8, .bits = 2 };
    var table = try fitTable(cfg, std.testing.allocator);
    var rng = std.Random.DefaultPrng.init(0xb175);
    const r = rng.random();
    var offset: [64]f32 = undefined;
    for (&offset) |*o| o.* = r.floatNorm(f32) * 1.5;
    var rows: [8 * 64]u16 = undefined;
    for (0..8) |t| for (0..64) |d| {
        rows[t * 64 + d] = bf16_round.bits(offset[d] + r.floatNorm(f32));
    };
    try std.testing.expectEqual(@as(usize, 2 + 64 + 8 * (2 + 16)), seal_kv.blockBytes(cfg));
    var rec: [8 * 64]u8 = undefined;
    const n = try sealBlockTrellis(cfg, &table, &rows, &rec, std.testing.allocator);
    try std.testing.expectEqual(seal_kv.blockBytes(cfg), n);
    var back: [8 * 64]u16 = undefined;
    try unsealBlockTrellis(cfg, &table, rec[0..n], &back);
    var dsum: f64 = 0;
    for (rows, back) |w, g| {
        const e = @as(f64, bf16_round.value(w)) - bf16_round.value(g);
        dsum += e * e;
    }
    const beff = -0.5 * std.math.log2(dsum / (8 * 64));
    std.debug.print("trellis-2b offset block: eff={d:.2}\n", .{beff});
    try std.testing.expect(beff > 1.6);
}

test "trellis: a corrupted code byte degrades but does not refuse" {
    const cfg: Config = .{ .dim = 64, .block = 4, .bits = 4 };
    var table = try fitTable(cfg, std.testing.allocator);
    var rng = std.Random.DefaultPrng.init(0xcc);
    const r = rng.random();
    var rows: [4 * 64]u16 = undefined;
    for (&rows) |*x| x.* = bf16_round.bits(r.floatNorm(f32));
    var rec: [4 * 64]u8 = undefined;
    const n = try sealBlockTrellis(cfg, &table, &rows, &rec, std.testing.allocator);
    var back: [4 * 64]u16 = undefined;
    try unsealBlockTrellis(cfg, &table, rec[0..n], &back);
    const clean = seal_kv.froErr(&rows, &back);
    rec[2 + 64 + 2] ^= 0xFF; // first token's first code byte
    try unsealBlockTrellis(cfg, &table, rec[0..n], &back);
    try std.testing.expect(seal_kv.froErr(&rows, &back) > clean);
}

test "trellis: named refusals on configs, lengths and records" {
    const cfg: Config = .{ .dim = 64, .block = 4, .bits = 4 };
    var table: Table = @splat(0);
    const rows: [4 * 64]u16 = @splat(0);
    var rec: [4 * 64]u8 = undefined;
    var back: [4 * 64]u16 = undefined;
    try std.testing.expectError(error.UnsupportedBits, sealBlockTrellis(.{ .dim = 64, .block = 4, .bits = 5 }, &table, &rows, &rec, std.testing.allocator));
    try std.testing.expectError(error.UnsupportedTrellisWindow, sealBlockTrellis(.{ .dim = 64, .block = 4, .bits = 4, .trellis_window = 4 }, &table, &rows, &rec, std.testing.allocator));
    try std.testing.expectError(error.TrellisTooShort, sealBlockTrellis(.{ .dim = 2, .block = 4, .bits = 2 }, &table, rows[0..8], &rec, std.testing.allocator));
    try std.testing.expectError(error.RowsLength, sealBlockTrellis(cfg, &table, rows[0..4], &rec, std.testing.allocator));
    var short: [8]u8 = undefined;
    try std.testing.expectError(error.OutputTooShort, sealBlockTrellis(cfg, &table, &rows, &short, std.testing.allocator));
    try std.testing.expectError(error.RecordTooShort, unsealBlockTrellis(cfg, &table, rec[0..3], &back));
    try std.testing.expectError(error.RowsLength, unsealBlockTrellis(cfg, &table, &rec, back[0..4]));
    var nonfinite = rows;
    nonfinite[0] = 0x7F80;
    try std.testing.expectError(error.NonfiniteInput, sealBlockTrellis(cfg, &table, &nonfinite, &rec, std.testing.allocator));
}
