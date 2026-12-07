//! Independent per-stage values and raw selector/packing checks for the DSA drafter adapters.
const std = @import("std");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const ar = contract.attention_range;
const ref = @import("metal_glm_dsa_draft_ref.zig");
const d = @import("metal_glm_dsa_draft.zig");
const W = d.W;
const N = d.N;
pub fn reference(p: *d.Probe, want: []f64, mag: []f64) !void {
    @memset(want, std.math.nan(f64));
    @memset(mag, 0);
    const x = p.values(u16, p.x, p.rows * 1280);
    const xf = p.values(f32, p.xf, p.rows * 2 * W);
    const weight = p.values(u16, p.w, N * W);
    const extra = p.values(u16, p.extra, 1024 * 128);
    const base = p.values(u16, p.base, 4 * W);
    const nw = p.values(u16, p.nw, W);
    p.bounds_.clearRetainingCapacity();
    try p.bounds_.resize(p.a, want.len);
    @memset(p.bounds_.items, 0);
    switch (p.kind) {
        .tap, .ring => for (0..p.rows) |r| {
            const row = if (p.kind == .ring) (63 + r) % 64 else r;
            for (0..W) |i| want[(row * 3 + 1) * W + i] = ref.bf(xf[r * W + i]);
        },
        .embed, .native_embed => for (0..p.rows) |r| {
            const id = p.values(u32, p.ids, p.rows)[r];
            for (0..W) |i| want[r * W + i] = ref.h(extra[id * W + i]);
        },
        .gemm, .q4, .head => for (0..p.rows) |r| for (0..N) |n| {
            var sum: f64 = 0;
            var magnitude: f64 = 0;
            for (0..W) |i| {
                const xv = if (p.kind == .head) @as(f64, xf[r * W + i]) else ref.h(x[r * W + i]);
                var w = if (p.kind == .gemm) ref.h(weight[n * W + i]) else ref.q4(weight, W, n, i);
                if (p.kind == .q4) w = @as(f16, @floatCast(w));
                const term = xv * w;
                sum += term;
                magnitude += @abs(term);
            }
            want[r * N + n] = sum;
            mag[r * N + n] = magnitude;
        },
        .norm => for (0..p.rows) |r| {
            var input: [W]f64 = undefined;
            for (&input, 0..) |*v, i| v.* = ref.h(x[r * W + i]);
            ref.norm(&input, nw, want[r * W ..][0..W]);
        },
        .conv => for (0..p.rows) |r| for (0..W) |i| {
            want[r * W + i] = ref.conv(x, extra, base, r, i, W, 0);
        },
        .residual => for (0..p.rows) |r| {
            var residual: [W]f64 = undefined;
            for (&residual, 0..) |*v, i| {
                v.* = ref.bf(ref.h(x[r * W + i]) + ref.conv(x, extra, base, r, i, W, 1));
                want[r * W + i] = v.*;
            }
            ref.norm(&residual, nw, want[p.rows * W + r * W ..][0..W]);
        },
        .silu => for (0..p.rows) |r| for (0..W) |i| {
            const gate = ref.h(x[r * 2 * W + i]);
            const up = ref.h(x[r * 2 * W + W + i]);
            want[r * W + i] = ref.bf(ref.bf(gate / (1 + @exp(-gate))) * up);
        },
        .kv => for (0..p.rows) |r| for (0..2) |layer| {
            var input: [128]f64 = undefined;
            var norm: [128]f64 = undefined;
            var rotated: [128]f64 = undefined;
            for (&input, 0..) |*v, i| v.* = ref.h(x[r * 512 + layer * 256 + i]);
            ref.norm(&input, nw[layer * 128 ..][0..128], &norm);
            ref.rope(&norm, 63 + r, &rotated);
            const at = layer * 64 * 128 + (63 + r) % 64 * 128;
            for (0..128) |i| {
                want[at + i] = rotated[i];
                want[2 * 64 * 128 + at + i] = ref.h(x[r * 512 + layer * 256 + 128 + i]);
            }
        },
        .qkv => for (0..p.rows) |r| for (0..9) |unit| {
            var input: [128]f64 = undefined;
            var norm: [128]f64 = undefined;
            var rotated: [128]f64 = undefined;
            for (&input, 0..) |*v, i| v.* = ref.h(x[r * 1280 + unit * 128 + i]);
            ref.norm(&input, nw[0..128], &norm);
            ref.rope(&norm, 63 + r, &rotated);
            const at = if (unit < 8) (r * 8 + unit) * 128 else p.rows * 8 * 128 + (63 + r) % 64 * 128;
            for (0..128) |i| want[at + i] = rotated[i];
            if (unit == 8) for (0..128) |i| {
                want[p.rows * 8 * 128 + 64 * 128 + (63 + r) % 64 * 128 + i] = ref.h(x[r * 1280 + 9 * 128 + i]);
            };
        },
        .attention => {
            const maximum = 1022 + p.rows;
            const keys = try p.a.alloc(f64, maximum * 128);
            defer p.a.free(keys);
            const values = try p.a.alloc(f64, maximum * 128);
            defer p.a.free(values);
            const w = try p.a.alloc(f64, maximum);
            defer p.a.free(w);
            const tau = try p.a.alloc(f64, maximum);
            defer p.a.free(tau);
            for (0..p.rows) |r| {
                const start = 1022 + r + 1 - 512;
                const count = maximum - start;
                for (0..count) |key| for (0..128) |i| {
                    const v = ref.h(extra[((start + key) % 1024) * 128 + i]);
                    keys[key * 128 + i] = v;
                    values[key * 128 + i] = v;
                };
                for (0..8) |head| {
                    var q: [128]f64 = undefined;
                    for (&q, 0..) |*v, i| v.* = ref.h(x[(r * 8 + head) * 128 + i]);
                    const at = (r * 8 + head) * 128;
                    ar.head(&q, keys[0 .. count * 128], values[0 .. count * 128], count, 128, 0.08838834764831845, .{ .score = 128 + 8, .fast_exp = false, .chunk_exp = true, .p_rel = 0, .num = @floatFromInt(count + 32), .den = @floatFromInt(count + 32), .exp_ulps = .{ 40, 2 } }, w, tau, want[at..][0..128], p.bounds_.items[at..][0..128]);
                }
            }
        },
        .combine => for (0..p.rows) |r| for (0..W) |i| {
            want[r * W + i] = @as(f64, xf[r * 2]) * xf[(r * 2) * W + i] + @as(f64, xf[r * 2 + 1]) * xf[(r * 2 + 1) * W + i];
            mag[r * W + i] = @abs(@as(f64, xf[r * 2]) * xf[(r * 2) * W + i]) + @abs(@as(f64, xf[r * 2 + 1]) * xf[(r * 2 + 1) * W + i]);
        },
        .native_norm => for (0..p.rows) |r| {
            var square: f64 = 0;
            for (0..W) |i| {
                const value = @as(f64, xf[r * W + i]) * 2;
                want[r * W + i] = value;
                square += value * value;
            }
            const inverse = 1 / @sqrt(square / W + 1e-6);
            for (0..W) |i| want[p.rows * W + r * W + i] = want[r * W + i] * inverse * ref.h(nw[i]);
        },
        .native_silu => for (0..p.rows) |r| for (0..W) |i| {
            const gate: f64 = xf[r * 2 * W + i];
            want[r * W + i] = gate / (1 + @exp(-gate)) * xf[r * 2 * W + W + i];
        },
        .native_gather => for (0..p.rows) |r| {
            const id = p.values(u32, p.ids, p.rows)[r];
            for (0..W) |i| want[r * W + i] = xf[id * W + i];
        },
        .walk, .pick, .confidence => {},
    }
    if (p.kind == .norm or p.kind == .conv or p.kind == .residual or p.kind == .silu or p.kind == .kv or p.kind == .qkv) for (want, mag) |value, *m| {
        m.* = @abs(value);
    };
}

fn checkPack(p: *d.Probe) !?[]const u8 {
    const weight = p.values(u16, p.w, N * W);
    const words = p.values(u32, p.pack, N * (W / 32) * 4);
    const scales = p.values(u16, p.scales, N * (W / 32));
    for (0..N) |row| for (0..W / 32) |group| {
        var maximum: f64 = 0;
        for (weight[row * W + group * 32 ..][0..32]) |v| maximum = @max(maximum, @abs(ref.h(v)));
        const expected: f16 = @floatCast(maximum / 7);
        if (@as(u16, @bitCast(expected)) != scales[row * (W / 32) + group]) return "Q4 scale bytes differ from the independent group maximum";
        const inverse: f32 = if (expected > 0) 1 / @as(f32, expected) else 0;
        for (0..4) |word| {
            var packed_word: u32 = 0;
            for (0..8) |nibble| {
                const value: f32 = @floatCast(ref.h(weight[row * W + group * 32 + word * 8 + nibble]));
                const code: u32 = @intFromFloat(@min(7, @max(-7, ref.nearest(value * inverse))) + 8);
                packed_word |= code << @as(u5, @intCast(4 * nibble));
            }
            if (packed_word != words[(row * (W / 32) + group) * 4 + word]) return "Q4 packed words differ from the scalar group reference";
        }
    };
    return null;
}
fn checkSelector(p: *d.Probe) !?[]const u8 {
    const pick = p.values(u32, p.out[0], if (p.kind == .walk) p.rows + 1 else p.rows);
    if (p.kind == .pick or p.kind == .confidence) {
        const x = p.values(f32, p.xf, p.rows * 2 * W);
        for (0..p.rows) |r| {
            var best: f64 = -std.math.inf(f64);
            var id: u32 = 0xffffffff;
            for (x[r * 2 * W ..][0..W], 0..) |v, i| if (v > best) {
                best = v;
                id = @intCast(i + 7);
            };
            if (pick[r] != id) return "Solo argmax ID differs from the ordered scalar rule";
            if (p.kind == .confidence) {
                var mass: f64 = 0;
                for (x[r * 2 * W ..][0..W]) |v| if (!std.math.isNan(v)) {
                    mass += @exp(v - best);
                };
                const confidence = if (mass > 0) 1 / mass else 0;
                if (@abs(@as(f64, p.values(f32, p.out[1], p.rows)[r]) - confidence) > 0x1p-14) return "Solo confidence leaves the scalar softmax allowance";
            }
        }
        return null;
    }
    const table = p.values(d.TopRow, p.table, p.rows);
    const h = p.values(u16, p.x, p.rows * 1280);
    const a = p.values(u16, p.extra, 1024 * 128);
    const b = p.values(u16, p.w, N * W);
    var previous: usize = 0;
    if (pick[0] != previous) return "Walk changed its seed";
    for (0..p.rows) |row| {
        var scores: [2]f64 = undefined;
        var best: f64 = -std.math.inf(f64);
        var selected: usize = 0;
        for (&scores, 0..) |*score, candidate| {
            const token = table[row].entries[candidate].token;
            var pair: f64 = 0;
            for (0..W) |i| pair += ref.bf(ref.h(a[previous * W + i]) * ref.h(h[row * W + i])) * ref.h(b[token * W + i]);
            score.* = table[row].entries[candidate].score + 0.25 * ref.bf(pair);
            if (score.* > best) {
                best = score.*;
                selected = candidate;
            }
        }
        previous = table[row].entries[selected].token;
        if (pick[row + 1] != previous) return "Walk selected a different candidate";
        var mass: f64 = 0;
        for (scores) |score| mass += @exp(score - best);
        const confidence = if (mass > 0) 1 / mass else 0;
        if (@abs(@as(f64, p.values(f32, p.out[1], p.rows)[row]) - confidence) > 0x1p-10) return "Walk confidence leaves the scalar score allowance";
    }
    return null;
}
pub fn check(p: *d.Probe, gate: g.Gate) !?[]const u8 {
    if (d.raw(p.kind)) return checkSelector(p);
    if (p.kind == .q4 or p.kind == .head) if (try checkPack(p)) |why| return why;
    const count = p.count();
    const values = try p.a.alloc(f64, 2 * count);
    defer p.a.free(values);
    const want = values[0..count];
    const mag = values[count..];
    try reference(p, want, mag);
    const bytes = try p.rig.outputBytes();
    const spec = p.kernel().spec;
    for (want, mag, 0..) |value, magnitude, i| {
        const got = c.read(spec.out, bytes, i);
        if (c.classOf(got) != c.classOf(value)) return "Stage output class differs from the scalar formula";
        if (gate == .nonfinite or !std.math.isFinite(value)) continue;
        const allowance = if (p.kind == .attention) ar.allowBf16(value, p.bounds_.items[i], 0, 0) else c.bound(spec, .{ .rows = p.rows, .n = W, .k = W }, value, magnitude);
        if (@abs(got - value) > allowance) return "Stage output leaves its scalar rounding bound";
    }
    return null;
}
