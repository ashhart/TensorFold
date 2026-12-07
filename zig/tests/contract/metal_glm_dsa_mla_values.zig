//! Independent MLA projection and attention values at the explicit BF16 staging points.
const std = @import("std");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const ar = contract.attention_range;
const m = @import("metal_glm_dsa_mla.zig");
const H = m.H;
fn bf(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}
fn weight(p: *m.Probe, row: usize, col: usize) f64 {
    const raw = p.rig.bytes(p.weights, (H + 2) * 448 * 512);
    const code = raw[row * 512 + col];
    const bits: u16 = (@as(u16, code & 128) << 8) | (@as(u16, code & 127) << 7);
    return @as(f16, @bitCast(bits));
}
fn rope(x: f64, y: f64, pos: u32, inv: f32) [2]f64 {
    const angle: f32 = @as(f32, @floatFromInt(pos)) * inv;
    const cosine: f32 = @cos(angle);
    const sine: f32 = @sin(angle);
    return .{ x * cosine - y * sine, y * cosine + x * sine };
}
fn values(p: *m.Probe, want: []f64, mag: []f64, spread: []f64) !void {
    @memset(want, std.math.nan(f64));
    @memset(mag, 0);
    @memset(spread, 0);
    const q = p.val(f32, p.q, @max(p.rows * H * 576, p.rows * 2784));
    const qb = p.val(u16, p.qb, p.rows * H * 576);
    const table = p.val(@import("tensorfold").glm_dsa.kernels.Row, p.table, p.rows);
    const inv = p.val(f32, p.inv, 32);
    const norm = p.val(u16, p.nw, 2560);
    switch (p.kind) {
        .prep => for (0..p.rows) |r| {
            var qa: f64 = 0;
            var kv: f64 = 0;
            for (0..2048) |i| qa += @as(f64, q[r * 2784 + i]) * q[r * 2784 + i];
            for (0..512) |i| kv += @as(f64, q[r * 2784 + 2048 + i]) * q[r * 2784 + 2048 + i];
            const rq = 1 / @sqrt(qa / 2048 + 1e-6);
            const rk = 1 / @sqrt(kv / 512 + 1e-6);
            for (0..2048) |i| {
                const at = r * 2048 + i;
                want[at] = c.fromBf16(norm[i]) * (@as(f64, q[r * 2784 + i]) * rq);
                mag[at] = @abs(want[at]);
            }
            const at = p.rows * 2048 + (@as(usize, table[r].slot) * m.C + table[r].pos) * 576;
            for (0..512) |i| {
                want[at + i] = c.fromBf16(norm[2048 + i]) * (@as(f64, q[r * 2784 + 2048 + i]) * rk);
                mag[at + i] = @abs(want[at + i]);
            }
            for (0..32) |i| {
                const rotated = rope(q[r * 2784 + 2560 + 2 * i], q[r * 2784 + 2560 + 2 * i + 1], table[r].pos, inv[i]);
                want[at + 512 + i] = rotated[0];
                want[at + 544 + i] = rotated[1];
                mag[at + 512 + i] = @abs(rotated[0]);
                mag[at + 544 + i] = @abs(rotated[1]);
            }
        },
        .absorb, .absorb_nax, .absorb_m4 => for (0..p.rows) |r| for (0..H) |head| {
            for (0..512) |column| {
                var sum: f64 = 0;
                var magnitude: f64 = 0;
                for (0..192) |i| {
                    var x: f64 = q[(r * H + head) * 256 + i];
                    var w = weight(p, (head + 1) * 448 + i, column);
                    if (p.kind == .absorb_nax) x = bf(x * 8) else if (p.kind == .absorb_m4) {
                        x = c.fromBf16(qb[(r * H + head) * 256 + i]);
                        w = bf(w * 8);
                    } else w *= 8;
                    const term = x * w;
                    sum += term;
                    magnitude += @abs(term);
                }
                const at = if (p.kind == .absorb) (r * H + head) * 512 + column else (r * H + head) * 576 + column;
                want[at] = sum;
                mag[at] = magnitude;
            }
            for (0..32) |i| {
                const x = if (p.kind == .absorb_m4) c.fromBf16(qb[(r * H + head) * 256 + 192 + 2 * i]) else q[(r * H + head) * 256 + 192 + 2 * i];
                const y = if (p.kind == .absorb_m4) c.fromBf16(qb[(r * H + head) * 256 + 193 + 2 * i]) else q[(r * H + head) * 256 + 193 + 2 * i];
                const rotated = rope(x, y, table[r].pos, inv[i]);
                const at = if (p.kind == .absorb) p.rows * H * 512 + (r * H + head) * 64 else (r * H + head) * 576 + 512;
                want[at + i] = rotated[0];
                want[at + 32 + i] = rotated[1];
                mag[at + i] = @abs(x) + @abs(y);
                mag[at + 32 + i] = mag[at + i];
            }
        },
        .uv => for (0..p.rows) |r| for (0..H) |head| for (0..256) |column| {
            var sum: f64 = 0;
            var magnitude: f64 = 0;
            for (0..512) |i| {
                const term = @as(f64, c.fromBf16(qb[(head * p.rows + r) * 512 + i])) * bf(weight(p, (head + 1) * 448 + 192 + column, i) * 8);
                sum += term;
                magnitude += @abs(term);
            }
            const at = (r * H + head) * 256 + column;
            want[at] = sum;
            mag[at] = magnitude;
        },
        .attention_nax, .attention_m4, .fast, .short => {
            const cache = p.val(u16, p.cache, 2 * m.C * 576);
            const indices = p.val(u32, p.keys, p.rows * 2048);
            const keys = try p.a.alloc(f64, 4096 * 576);
            defer p.a.free(keys);
            const v = try p.a.alloc(f64, 4096 * 576);
            defer p.a.free(v);
            const w = try p.a.alloc(f64, 4096);
            defer p.a.free(w);
            const tau = try p.a.alloc(f64, 4096);
            defer p.a.free(tau);
            for (0..p.rows) |r| {
                const all = table[r].pos < 2048;
                const count: usize = if (all) table[r].pos + 1 else table[r].nkeys;
                for (0..count) |j| for (0..576) |i| {
                    const position = if (all) j else indices[table[r].list + j];
                    const value = c.fromBf16(cache[(@as(usize, table[r].slot) * m.C + position) * 576 + i]);
                    keys[j * 576 + i] = value;
                    v[j * 576 + i] = if (i < 512) value else 0;
                };
                for (0..H) |head| {
                    var query: [576]f64 = undefined;
                    var point: [576]f64 = undefined;
                    var half: [576]f64 = undefined;
                    const tensor = p.kind == .attention_nax or p.kind == .attention_m4;
                    for (&query, 0..) |*value, i| value.* = if (tensor) c.fromBf16(qb[(r * H + head) * 576 + i]) else if (i < 512) q[(r * H + head) * 512 + i] else q[p.rows * H * 512 + (r * H + head) * 64 + i - 512];
                    ar.head(&query, keys[0 .. count * 576], v[0 .. count * 576], count, 576, 0.0625, .{ .score = if (tensor) ar.mma_step * 36 else 32, .fast_exp = false, .chunk_exp = false, .p_rel = if (tensor) c.unit(.bf16) else 0, .num = if (tensor) ar.mma_step * @as(f64, @floatFromInt((count + 15) / 16)) + 32 else @floatFromInt(count + 32), .den = @floatFromInt(count + 32), .exp_ulps = .{ 40, 2 } }, w, tau, &point, &half);
                    const at = if (tensor) (head * p.rows + r) * 512 else (r * H + head) * 512;
                    @memcpy(want[at..][0..512], point[0..512]);
                    @memcpy(spread[at..][0..512], half[0..512]);
                }
            }
        },
    }
}
fn depth(_: c.Shape) usize {
    return 4096;
}
pub fn check(p: *m.Probe, gate: g.Gate) !?[]const u8 {
    var elements: usize = 0;
    for (p.terminal[0..p.made]) |terminal| elements += terminal.n;
    const data = try p.a.alloc(f64, elements * 3);
    defer p.a.free(data);
    const want = data[0..elements];
    const mag = data[elements .. 2 * elements];
    const spread = data[2 * elements ..];
    try values(p, want, mag, spread);
    var offset: usize = 0;
    for (p.terminal[0..p.made]) |terminal| {
        const bytes = p.rig.bytes(terminal.ref, terminal.n * c.size(terminal.elem));
        const spec: c.Spec = .{ .name = p.name, .accum = .f32, .out = terminal.elem, .depth = depth, .ops = 32, .served = &.{.{ .rows = 1, .n = H, .k = 512 }} };
        for (0..terminal.n) |i| {
            const value = want[offset + i];
            const got = c.read(terminal.elem, bytes, i);
            if (c.classOf(got) != c.classOf(value)) return "MLA output class differs from its scalar formula";
            if (gate == .nonfinite or !std.math.isFinite(value)) continue;
            const allowance = if (p.attention()) (if (terminal.elem == .bf16) ar.allowBf16(value, spread[offset + i], 0, 0) else spread[offset + i] + c.unit(.f32) * @abs(value) + 0x1p-149) else c.bound(spec, .{ .rows = p.rows, .n = H, .k = 512 }, value, mag[offset + i]);
            if (@abs(got - value) > allowance) return "MLA output leaves the independent projection or attention bound";
        }
        offset += terminal.n;
    }
    return null;
}
