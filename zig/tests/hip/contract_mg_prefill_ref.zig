//! Host side of the lossless Muse Glimmer NVFP4 prompt GEMMs' contract: inputs, records, float64 reference and bounds.
const std = @import("std");
const core = @import("core");

const c = core.contract.spec;
const g = core.contract.gates;
const quant = core.quant;

/// One projection: codes (n, k/2), e4m3 group scales (n, k/16), its global scale and dequantized values.
pub const Weight = struct { n: usize, codes: []u8, scales: []u8, s2: f32, value: []f64 };

/// A prepared call's host side; `x` bf16 (rows, k).
pub const Host = struct {
    pair: bool,
    fill: g.Fill,
    shape: c.Shape,
    x: []u16,
    xv: []f64,
    w: []Weight,
    /// SwiGLU: each output's scaled gate and up products and their sums' magnitudes, for `bounds`.
    gate: []f64 = &.{},
    up: []f64 = &.{},
    gate_mag: []f64 = &.{},
    up_mag: []f64 = &.{},

    /// Outputs of the call: rows by the launch's columns, or by its features for SwiGLU.
    pub fn count(h: *const Host) usize {
        return h.shape.rows * if (h.pair) h.shape.n / 2 else h.shape.n;
    }
};

/// A launch's projection widths: SwiGLU's gate and up, else 1 to 4 tiles of 128 (q|k|v|gate's 16:1:1:16 shape).
pub fn plan(n: usize, pair: bool, out: *[4]usize) []const usize {
    if (pair) {
        out[0], out[1] = .{ n / 2, n / 2 };
        return out[0..2];
    }
    if (n >= 1280 and n % 256 == 0) {
        out.* = .{ (n - 256) / 2, 128, 128, (n - 256) / 2 };
        return out[0..4];
    }
    if (n >= 384 and n % 256 != 0) {
        out[0], out[1], out[2] = .{ 128, 128, n - 256 };
        return out[0..3];
    }
    if (n >= 256) {
        out[0], out[1] = .{ n / 2, n / 2 };
        return out[0..2];
    }
    out[0] = n;
    return out[0..1];
}

const random_s2 = [_]f32{ 0.3, 0.7, 1.1, 0.05 };

/// Inputs for a gate's fill; stress: integer terms below 2^24, k's second half the first negated in reverse.
pub fn build(a: std.mem.Allocator, shape: c.Shape, pair: bool, fill: g.Fill, seed: u64) !Host {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const rows, const n, const k = .{ shape.rows, shape.n, shape.k };
    var widths: [4]usize = undefined;
    const segs = plan(n, pair, &widths);
    var h: Host = .{
        .pair = pair,
        .fill = fill,
        .shape = shape,
        .x = try a.alloc(u16, rows * k),
        .xv = try a.alloc(f64, rows * k),
        .w = try a.alloc(Weight, segs.len),
    };
    const stress = fill == .stress;
    for (0..rows) |r| for (0..k) |j| {
        const v: f32 = if (!stress) rng.float(f32) * 2 - 1 else @floatFromInt(1 + rng.uintLessThan(u8, 15));
        h.x[r * k + j] = c.toBf16(v);
    };
    if (stress) for (0..rows) |r| {
        const row = h.x[r * k ..][0..k];
        for (row[k / 2 ..], 0..) |*v, i| v.* = row[k / 2 - 1 - i];
        row[k / 2] = c.toBf16(c.fromBf16(row[k / 2]) + 1);
    };
    if (fill == .nonfinite) {
        h.x[1 * k + 3] = c.toBf16(std.math.nan(f32));
        h.x[3 * k + 5] = c.toBf16(std.math.inf(f32));
        h.x[4 * k + k / 2] = c.toBf16(std.math.inf(f32));
        h.x[4 * k + k / 2 + 1] = c.toBf16(-std.math.inf(f32));
    }
    for (h.w, segs, 0..) |*w, cols, si| {
        w.* = .{
            .n = cols,
            .codes = try a.alloc(u8, cols * k / 2),
            .scales = try a.alloc(u8, cols * k / 16),
            .s2 = random_s2[si],
            .value = try a.alloc(f64, cols * k),
        };
        for (w.codes, 0..) |*b, i| {
            const lo: u8 = @intCast(1 + rng.uintLessThan(u8, 7));
            const hi: u8 = @intCast(1 + rng.uintLessThan(u8, 7));
            b.* = if (stress) lo | hi << 4 else rng.int(u8);
            // the reversed second half: element k/2 + i is element k/2 - 1 - i, so each byte's nibbles swap
            const at = i % (k / 2);
            if (stress and at >= k / 4) b.* = std.math.rotl(u8, w.codes[i - at + k / 2 - 1 - at], 4) | 0x88;
        }
        // SwiGLU's gate falls first: a stalled bf16 sum then overshoots positive, where silu does not hide it
        if (stress and pair and si == 0) for (w.codes) |*b| {
            b.* ^= 0x88;
        };
        for (w.scales) |*b| b.* = if (!stress) rng.uintLessThan(u8, 0x7f) else 0x58;
        if (stress) w.s2 = if (pair) 0x1p-14 else 0.5;
        for (0..cols) |col| for (0..k) |j| {
            const byte = w.codes[col * k / 2 + j / 2];
            const code = quant.nvfp4.e2m1(if (j % 2 == 0) byte & 0xf else byte >> 4);
            const scale: f32 = @floatCast(quant.fp8.e4m3(w.scales[col * k / 16 + j / 16]));
            w.value[col * k + j] = code * scale;
        };
    }
    for (0..rows) |r| {
        const row = h.x[r * k ..][0..k];
        for (row, h.xv[r * k ..][0..k]) |b, *v| v.* = c.fromBf16(b);
    }
    return h;
}

/// De-interleaves one checkpoint word [k1:k0, k3:k2, k5:k4, k7:k6] to [k4:k0, k5:k1, k6:k2, k7:k3].
fn deinterleaveWord(w0: u32) u32 {
    var w = w0;
    const t1 = ((w >> 8) ^ w) & 0x0000ff00;
    w ^= t1 | (t1 << 8);
    const t2 = ((w >> 4) ^ w) & 0x00f000f0;
    return w ^ t2 ^ (t2 << 4);
}

/// Decode-lane records: (t, b) at (t * k/256 + b) * 2304, four 512-byte code pieces (64 K each) then 256 scale bytes.
pub fn records(a: std.mem.Allocator, w: Weight, k: usize) ![]u8 {
    const out = try a.alloc(u8, w.n / 16 * k / 256 * 2304);
    for (0..w.n / 16) |t| for (0..k / 256) |b| {
        const rec = out[(t * (k / 256) + b) * 2304 ..][0..2304];
        for (0..32) |l| {
            const col = 16 * t + l % 16;
            const h = l / 16;
            for (0..4) |q| {
                const dst = rec[512 * q + 16 * l ..][0..16];
                for (0..4) |j| {
                    const k0 = 256 * b + 64 * q + 16 * j + 8 * h;
                    const word = std.mem.readInt(u32, w.codes[col * k / 2 + k0 / 2 ..][0..4], .little);
                    std.mem.writeInt(u32, dst[4 * j ..][0..4], deinterleaveWord(word), .little);
                }
            }
            const g0 = 16 * b + 8 * h;
            @memcpy(rec[2048 + 8 * l ..][0..8], w.scales[col * k / 16 + g0 ..][0..8]);
        }
    };
    return out;
}

/// x . W^T of one projection's column `col` for row `r`, in float64, and its terms' magnitude.
fn dot(h: *const Host, w: Weight, r: usize, col: usize) [2]f64 {
    const k = h.shape.k;
    var acc: f64 = 0;
    var abs: f64 = 0;
    for (h.xv[r * k ..][0..k], w.value[col * k ..][0..k]) |x, v| {
        acc += x * v;
        abs += @abs(x * v);
    }
    return .{ acc, abs };
}

/// The same sums in an accumulator (gate 4): the kernel's k-long chain in k order.
fn chain(h: *const Host, w: Weight, r: usize, col: usize, acc: c.Accum) f64 {
    const k = h.shape.k;
    var exact: f64 = 0;
    var s: f32 = 0;
    for (h.xv[r * k ..][0..k], w.value[col * k ..][0..k]) |x, v| switch (acc) {
        .f32 => exact += x * v,
        .bf16 => s = @floatCast(core.bf16_round.bf16(@as(f64, s) + x * v)),
        .f16 => s = @floatCast(@as(f16, @floatCast(@as(f64, s) + x * v))),
        .none => unreachable,
    };
    return if (acc == .f32) exact else s;
}

/// silu(g) as the kernel and tf_silu_mul write it, g / (1 + e^-g).
pub fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

/// Float64 outputs: each projection's scaled sums, or SwiGLU of the gate and up sums; with `acc`, gate 4's replay.
pub fn outputs(h: *Host, a: std.mem.Allocator, want: []f64, mag: ?[]f64, acc: ?c.Accum) !void {
    const rows = h.shape.rows;
    if (h.pair) {
        const f = h.w[0].n;
        if (h.gate.len != rows * f) {
            h.gate = try a.alloc(f64, rows * f);
            h.up = try a.alloc(f64, rows * f);
            h.gate_mag = try a.alloc(f64, rows * f);
            h.up_mag = try a.alloc(f64, rows * f);
        }
        for (0..rows) |r| for (0..f) |col| {
            const o = r * f + col;
            const fg: f64 = h.w[0].s2;
            const fu: f64 = h.w[1].s2;
            const gs = if (acc) |x| [_]f64{ chain(h, h.w[0], r, col, x), 0 } else dot(h, h.w[0], r, col);
            const us = if (acc) |x| [_]f64{ chain(h, h.w[1], r, col, x), 0 } else dot(h, h.w[1], r, col);
            const gv = gs[0] * fg;
            const uv = us[0] * fu;
            want[o] = silu(gv) * uv;
            const m = mag orelse continue;
            h.gate[o], h.up[o] = .{ gv, uv };
            h.gate_mag[o], h.up_mag[o] = .{ gs[1] * @abs(fg), us[1] * @abs(fu) };
            const sig = 1 / (1 + @exp(-gv));
            m[o] = @abs(sig * (1 + gv * (1 - sig)) * uv) * h.gate_mag[o] + @abs(silu(gv)) * h.up_mag[o];
        };
        return;
    }
    var at: usize = 0;
    for (h.w) |w| {
        const fc: f64 = w.s2;
        for (0..rows) |r| for (0..w.n) |col| {
            const o = at + r * w.n + col;
            if (acc) |x| {
                want[o] = chain(h, w, r, col, x) * fc;
                continue;
            }
            const s = dot(h, w, r, col);
            want[o] = s[0] * fc;
            if (mag) |m| m[o] = s[1] * @abs(fc);
        };
        at += rows * w.n;
    }
}

/// [lo, hi] widened by a relative error `rel` and an absolute floor.
fn widen(x: [2]f64, rel: f64, floor: f64) [2]f64 {
    return .{ x[0] - rel * @abs(x[0]) - floor, x[1] + rel * @abs(x[1]) + floor };
}

/// silu over [lo, hi]: falling to its minimum at -1.2784645..., rising after, so the ends hold its maximum.
fn siluRange(x: [2]f64) [2]f64 {
    const turn = -1.2784645427610738;
    const ends = [_]f64{ silu(x[0]), silu(x[1]) };
    const low = if (x[0] <= turn and turn <= x[1]) silu(turn) else @min(ends[0], ends[1]);
    return .{ low, @max(ends[0], ends[1]) };
}

/// SwiGLU's allowance from its rounding points: fp32 sums and scales, bf16 g and u, silu, bf16 silu, product, out.
pub fn pairAllow(h: *const Host, o: usize, want: f64) f64 {
    const half = 0x1p-8;
    const ulp = 0x1p-24;
    const tiny = 0x1p-126;
    const sums = if (h.fill == .stress) 0 else c.gamma(@floatFromInt(h.shape.k + 2), ulp);
    var gi = widen(.{ h.gate[o], h.gate[o] }, 2 * ulp, sums * h.gate_mag[o]);
    var ui = widen(.{ h.up[o], h.up[o] }, 2 * ulp, sums * h.up_mag[o]);
    gi = widen(gi, half, tiny);
    ui = widen(ui, half, tiny);
    // fp32 silu is -0 once e^-g overflows (g < -88.7), where |silu| < 2^-120
    const s = widen(widen(siluRange(gi), 8 * ulp, 0x1p-118), half, tiny);
    const ends = [_]f64{ s[0] * ui[0], s[0] * ui[1], s[1] * ui[0], s[1] * ui[1] };
    var p = [_]f64{ @min(@min(ends[0], ends[1]), @min(ends[2], ends[3])), @max(@max(ends[0], ends[1]), @max(ends[2], ends[3])) };
    p = widen(widen(p, ulp, tiny), half, 0x1p-133);
    return @max(p[1] - want, want - p[0]);
}

test "records hold each lane's 16 code bytes and 8 scale bytes where the kernel reads them" {
    const a = std.testing.allocator;
    const k = 512;
    var w: Weight = .{ .n = 32, .codes = try a.alloc(u8, 32 * k / 2), .scales = try a.alloc(u8, 32 * k / 16), .s2 = 1, .value = &.{} };
    defer a.free(w.codes);
    defer a.free(w.scales);
    for (w.codes, 0..) |*b, i| b.* = @truncate(i * 7 + i / 256);
    for (w.scales, 0..) |*b, i| b.* = @truncate(i * 13);
    const rec = try records(a, w, k);
    defer a.free(rec);
    try std.testing.expectEqual(@as(usize, 2 * 2 * 2304), rec.len);
    // col 21, tile 1, block 1, lane 21 (h=1), piece 0 (groups 16..19): k = 264..271, 280..287, 296..303, 312..319
    const at = (1 * 2 + 1) * 2304 + 16 * 21;
    var want: [16]u8 = undefined;
    for (0..4) |j| {
        const k0 = 256 + 16 * j + 8;
        const word = std.mem.readInt(u32, w.codes[21 * k / 2 + k0 / 2 ..][0..4], .little);
        std.mem.writeInt(u32, want[4 * j ..][0..4], deinterleaveWord(word), .little);
    }
    try std.testing.expectEqualSlices(u8, &want, rec[at..][0..16]);
    // its scales: groups 16 + 8 on
    try std.testing.expectEqualSlices(u8, w.scales[21 * k / 16 + 24 ..][0..8], rec[(1 * 2 + 1) * 2304 + 2048 + 8 * 21 ..][0..8]);
}

test "plan splits a launch into 128-column projections, q|k|v|gate where wide enough" {
    var out: [4]usize = undefined;
    try std.testing.expectEqualSlices(usize, &.{ 512, 128, 128, 512 }, plan(1280, false, &out));
    try std.testing.expectEqualSlices(usize, &.{ 4224, 128, 128, 4224 }, plan(8704, false, &out));
    try std.testing.expectEqualSlices(usize, &.{ 128, 128, 128 }, plan(384, false, &out));
    try std.testing.expectEqualSlices(usize, &.{ 256, 256 }, plan(512, false, &out));
    try std.testing.expectEqualSlices(usize, &.{128}, plan(128, false, &out));
    try std.testing.expectEqualSlices(usize, &.{ 64, 64 }, plan(128, true, &out));
}

test "stress inputs keep every fp32 partial sum an integer below 2^24 and make bf16 sums miss" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var h = try build(a, .{ .rows = 2, .n = 128, .k = 19968 }, false, .stress, 7);
    const want = try a.alloc(f64, h.count());
    const lossy = try a.alloc(f64, h.count());
    try outputs(&h, a, want, null, .f32);
    try outputs(&h, a, lossy, null, .bf16);
    for (0..2) |r| for (0..128) |col| {
        var s: f64 = 0;
        for (0..19968) |j| {
            s += h.xv[r * 19968 + j] * h.w[0].value[col * 19968 + j];
            try std.testing.expect(@abs(s) < 0x1p24 and s == @round(s));
        }
    };
    var worst: f64 = 0;
    for (want, lossy) |x, y| worst = @max(worst, @abs(x - y));
    try std.testing.expect(worst > 1);
    for (want) |x| try std.testing.expect(x != 0);
}
