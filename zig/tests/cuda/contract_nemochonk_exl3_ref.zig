//! FP64 references and trellis pair-repacking helpers for NemoChonk EXL3 CUDA kernel contracts.
const std = @import("std");
const core = @import("core");

const c = core.contract.spec;
const rows_ = core.contract.rows;
const fmt = core.exl3_format;

pub const moe_e: usize = 4;
pub const moe_topk: usize = 2;
pub const moe_act = [moe_e]u32{ 0, 65, 128, 193 };
pub const moe_pad = [moe_e]u32{ 128, 128, 128, 256 };
pub const moe_max_pad: u32 = 256;

pub const Kind = enum { rot_in, rot_out, relu2_rot, deq, small, moe_dec, moe_pre, rms_norm };
pub const Entry = struct { name: []const u8, kind: Kind, bits: u8 = 4, control: bool = false };

pub const entries = [_]Entry{
    .{ .name = "cuda nemochonk nc_exl3_rot_in", .kind = .rot_in },
    .{ .name = "cuda nemochonk nc_exl3_rot_out", .kind = .rot_out },
    .{ .name = "cuda nemochonk nc_exl3_rot_out_relu2_rot_in", .kind = .relu2_rot },
    .{ .name = "cuda nemochonk nc_exl3_k4_deq_f16", .kind = .deq, .bits = 4 },
    .{ .name = "cuda nemochonk nc_exl3_k3_deq_f16", .kind = .deq, .bits = 3 },
    .{ .name = "cuda nemochonk nc_exl3_k4_small (m4/m8/m16)", .kind = .small, .bits = 4 },
    .{ .name = "cuda nemochonk nc_exl3_k3_small (m4/m8/m16)", .kind = .small, .bits = 3 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE decode (4bpw)", .kind = .moe_dec, .bits = 4 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE decode (3bpw)", .kind = .moe_dec, .bits = 3 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE prefill (4bpw)", .kind = .moe_pre, .bits = 4 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE prefill (3bpw)", .kind = .moe_pre, .bits = 3 },
    .{ .name = "cuda nemochonk nc_rms_norm_f32_to_bf16", .kind = .rms_norm },
    .{ .name = "control: nemochonk nc_exl3_rot_in with flipped suh", .kind = .rot_in, .control = true },
    .{ .name = "control: nemochonk nc_xp_exl3 pruned MoE ignoring active_i mask", .kind = .moe_dec, .bits = 4, .control = true },
};

fn depthNone(_: c.Shape) usize {
    return 0;
}
fn depthRot(_: c.Shape) usize {
    return 15;
}
fn depthK(s: c.Shape) usize {
    return s.k + 16;
}
fn depthMoe(s: c.Shape) usize {
    return s.k + 256;
}

const s_rot = [_]c.Shape{ .{ .rows = 4, .n = 256, .k = 256 }, .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 17, .n = 256, .k = 256 } };
const s_deq = [_]c.Shape{ .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 1, .n = 256, .k = 128 } };
const s_small = [_]c.Shape{ .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 4, .n = 128, .k = 256 }, .{ .rows = 8, .n = 128, .k = 128 }, .{ .rows = 16, .n = 128, .k = 256 } };
const s_moe_dec = [_]c.Shape{ .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 4, .n = 128, .k = 128 }, .{ .rows = 8, .n = 128, .k = 128 }, .{ .rows = 16, .n = 128, .k = 128 } };
const s_moe_pre = [_]c.Shape{ .{ .rows = 17, .n = 128, .k = 128 }, .{ .rows = 33, .n = 128, .k = 128 } };
const s_rms = [_]c.Shape{ .{ .rows = 1, .n = 128, .k = 256 }, .{ .rows = 16, .n = 256, .k = 256 } };

pub fn specOf(e: Entry) c.Spec {
    const no: c.Tile = .{};
    const t128: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
    const f16_only: c.Sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "FP32 accumulation proven against FP16 overflow/drift on stress inputs" };
    const f16_bf16: c.Sums = .{ .f16 = 4, .bf16 = 4, .exact = false, .why = "FP32 accumulation proven against FP16 and BF16 drift on stress inputs" };
    return switch (e.kind) {
        .rot_in => .{ .name = e.name, .accum = .f32, .depth = depthRot, .ops = 4, .out = .f16, .tiles = .{ no, no, t128 }, .served = &s_rot, .sums = f16_only },
        .rot_out => .{ .name = e.name, .accum = .f32, .depth = depthRot, .ops = 4, .out = .bf16, .tiles = .{ no, t128, no }, .served = &s_rot, .sums = f16_bf16 },
        .relu2_rot => .{ .name = e.name, .accum = .f32, .depth = depthRot, .ops = 24, .mids = 2, .out = .f16, .nan = .{ .stated = "nc_clamped_relu2 maps x <= 0 and NaN to 0; post-activation suh_w2 propagates NaN" }, .tiles = .{ no, t128, no }, .served = &s_rot, .sums = f16_bf16 },
        .deq => .{ .name = e.name, .accum = .none, .depth = depthNone, .out = .f16, .nan = .{ .stated = "packed integer trellis states only, every decoded fp16 codebook value is finite" }, .tiles = .{ no, t128, t128 }, .served = &s_deq },
        .small => .{ .name = e.name, .accum = .f32, .depth = depthK, .ops = 4, .out = .f32, .tiles = .{ .{ .size = 16, .min = 1 }, t128, t128 }, .served = &s_small, .sums = f16_bf16 },
        .moe_dec => .{ .name = e.name, .accum = .f32, .depth = depthMoe, .ops = 48, .mids = 4, .out = .f32, .nan = .{ .stated = "nc_clamped_relu2 maps x <= 0 and NaN to 0; router weights propagate NaN and infinities" }, .tiles = .{ .{ .size = 16, .min = 1 }, t128, t128 }, .served = &s_moe_dec, .sums = f16_only },
        .moe_pre => .{ .name = e.name, .accum = .f32, .depth = depthMoe, .ops = 48, .mids = 4, .out = .f32, .nan = .{ .stated = "nc_clamped_relu2 maps x <= 0 and NaN to 0; router weights propagate NaN and infinities" }, .tiles = .{ .{ .size = 64, .min = 1 }, t128, t128 }, .served = &s_moe_pre, .sums = f16_only },
        .rms_norm => .{ .name = e.name, .accum = .f32, .depth = depthK, .ops = 8, .out = .bf16, .tiles = .{ no, t128, t128 }, .served = &s_rms, .sums = f16_only },
    };
}

pub fn fwht128(v: *[128]f64) void {
    var len: usize = 1;
    while (len < 128) : (len <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += len * 2) {
            for (0..len) |j| {
                const a = v[i + j];
                const b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const sc: f64 = 1.0 / @sqrt(128.0);
    for (v) |*x| x.* *= sc;
}

pub fn bfRound(x: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(x)));
}

pub fn clampedRelu2(x: f64, scale: f64) f64 {
    if (!(x > 0.0)) return 0.0;
    const t = bfRound(scale * std.math.tanh(x / scale));
    return bfRound(t * t);
}

pub fn widthOf(bits: u8) fmt.Width {
    return .{ .halves = if (bits == 3) 6 else 8 };
}

pub fn repackPairs(gpa: std.mem.Allocator, raw: []const u8, k_tiles: usize, n_tiles: usize, tile_b: usize) ![]u8 {
    const pair_b = tile_b * 2;
    const out = try gpa.alloc(u8, raw.len);
    const n_pairs = n_tiles / 2;
    const src_ks = n_tiles * tile_b;
    const dst_ns = k_tiles * pair_b;
    for (0..n_pairs) |np| for (0..k_tiles) |kt| {
        @memcpy(out[np * dst_ns + kt * pair_b ..][0..pair_b], raw[kt * src_ks + np * pair_b ..][0..pair_b]);
    };
    return out;
}

pub fn refRotIn(x_bf16: []const u16, suh: []const f16, rows: usize, k: usize, out: []f64, cond: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < k) : (b += 128) {
            var v: [128]f64 = undefined;
            var l1: f64 = 0;
            for (0..128) |j| {
                v[j] = c.fromBf16(x_bf16[r * k + b + j]) * @as(f64, @floatCast(suh[b + j]));
                l1 += @abs(v[j]);
            }
            fwht128(&v);
            for (0..128) |j| {
                out[r * k + b + j] = v[j];
                cond[r * k + b + j] = l1 / @sqrt(128.0);
            }
        }
    }
}

pub fn refRotOut(x_f32: []const f32, svh: []const f16, suh: []const f16, rows: usize, n: usize, splits: usize, relu2: bool, out: []f64, cond: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            var l1: f64 = 0;
            for (0..128) |j| {
                var acc: f64 = 0;
                for (0..splits) |sp| acc += x_f32[(sp * rows + r) * n + b + j];
                v[j] = acc;
                l1 += @abs(acc);
            }
            fwht128(&v);
            if (!relu2) {
                for (0..128) |j| {
                    const sv: f64 = @floatCast(svh[b + j]);
                    out[r * n + b + j] = v[j] * sv;
                    cond[r * n + b + j] = (l1 / @sqrt(128.0)) * @abs(sv);
                }
            } else {
                var u: [128]f64 = undefined;
                var l2: f64 = 0;
                for (0..128) |j| {
                    const x = bfRound(v[j] * @as(f64, @floatCast(svh[b + j])));
                    u[j] = clampedRelu2(x, 16.0) * @as(f64, @floatCast(suh[b + j]));
                    l2 += @abs(u[j]);
                }
                fwht128(&u);
                for (0..128) |j| {
                    out[r * n + b + j] = u[j];
                    cond[r * n + b + j] = @max(l2 / @sqrt(128.0), 1.0);
                }
            }
        }
    }
}

pub fn refDeq(a: std.mem.Allocator, bits: u8, trellis: []const i16, n: usize, k: usize, out: []f64, cond: []f64) !void {
    const wq = try a.alloc(f16, k * n);
    defer a.free(wq);
    fmt.unpack(widthOf(bits), .mcg, trellis, k / 16, n / 16, wq);
    for (0..n) |ni| for (0..k) |ki| {
        out[ni * k + ki] = @floatCast(wq[ki * n + ni]);
        cond[ni * k + ki] = @abs(out[ni * k + ki]);
    };
}

pub fn refSmall(a: std.mem.Allocator, bits: u8, x_f16: []const f16, trellis: []const i16, rows: usize, n: usize, k: usize, out: []f64, cond: []f64) !void {
    const wq = try a.alloc(f16, k * n);
    defer a.free(wq);
    fmt.unpack(widthOf(bits), .mcg, trellis, k / 16, n / 16, wq);
    for (0..rows) |r| for (0..n) |ni| {
        var acc: f64 = 0;
        var l1: f64 = 0;
        for (0..k) |ki| {
            const p = @as(f64, @floatCast(x_f16[r * k + ki])) * @as(f64, @floatCast(wq[ki * n + ni]));
            acc += p;
            l1 += @abs(p);
        }
        out[r * n + ni] = acc;
        cond[r * n + ni] = l1;
    };
}

pub fn refMoe(
    a: std.mem.Allocator,
    bits: u8,
    x_bf16: []const u16,
    suh: []const f16,
    tids: []const u32,
    tw: []const f32,
    w1_tr: [moe_e][]const i16,
    w2_tr: [moe_e][]const i16,
    w1_svh: [moe_e][]const f16,
    w2_suh: [moe_e][]const f16,
    w2_svh: [moe_e][]const f16,
    rows: usize,
    L: usize,
    out: []f64,
    cond: []f64,
) !void {
    const w = widthOf(bits);
    var w1_f: [moe_e][]f16 = undefined;
    var w2_f: [moe_e][]f16 = undefined;
    for (0..moe_e) |ei| {
        const pad: usize = moe_pad[ei];
        w1_f[ei] = try a.alloc(f16, L * pad);
        w2_f[ei] = try a.alloc(f16, pad * L);
        fmt.unpack(w, .mcg, w1_tr[ei], L / 16, pad / 16, w1_f[ei]);
        fmt.unpack(w, .mcg, w2_tr[ei], pad / 16, L / 16, w2_f[ei]);
    }
    defer for (0..moe_e) |ei| {
        a.free(w1_f[ei]);
        a.free(w2_f[ei]);
    };
    const x_rot = try a.alloc(f64, rows * L);
    defer a.free(x_rot);
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < L) : (b += 128) {
            var v: [128]f64 = undefined;
            for (0..128) |j| v[j] = c.fromBf16(x_bf16[r * L + b + j]) * @as(f64, @floatCast(suh[b + j]));
            fwht128(&v);
            for (0..128) |j| x_rot[r * L + b + j] = @as(f64, @floatCast(@as(f16, @floatCast(v[j]))));
        }
    }
    const s1 = try a.alloc(f64, moe_max_pad);
    defer a.free(s1);
    const act_rot = try a.alloc(f64, moe_max_pad);
    defer a.free(act_rot);
    const s2 = try a.alloc(f64, L);
    defer a.free(s2);
    @memset(out, 0);
    @memset(cond, 0);
    for (0..rows) |r| {
        for (0..moe_topk) |ki| {
            const ei = tids[r * moe_topk + ki];
            const wk: f64 = tw[r * moe_topk + ki];
            const pad: usize = moe_pad[ei];
            const act_i: usize = moe_act[ei];
            for (0..pad) |ni| {
                var acc: f64 = 0;
                for (0..L) |di| acc += x_rot[r * L + di] * @as(f64, @floatCast(w1_f[ei][di * pad + ni]));
                s1[ni] = acc;
            }
            var b: usize = 0;
            while (b < pad) : (b += 128) {
                var v: [128]f64 = undefined;
                for (0..128) |j| v[j] = s1[b + j];
                fwht128(&v);
                for (0..128) |j| {
                    var act: f64 = 0;
                    if (b + j < act_i) {
                        const xv = bfRound(v[j] * @as(f64, @floatCast(w1_svh[ei][b + j])));
                        act = clampedRelu2(xv, 16.0);
                    }
                    v[j] = act * @as(f64, @floatCast(w2_suh[ei][b + j]));
                }
                fwht128(&v);
                for (0..128) |j| act_rot[b + j] = @as(f64, @floatCast(@as(f16, @floatCast(v[j]))));
            }
            for (0..L) |ni| {
                var acc: f64 = 0;
                for (0..pad) |di| acc += act_rot[di] * @as(f64, @floatCast(w2_f[ei][di * L + ni]));
                s2[ni] = acc;
            }
            b = 0;
            while (b < L) : (b += 128) {
                var v: [128]f64 = undefined;
                var l2: f64 = 0;
                for (0..128) |j| {
                    v[j] = s2[b + j];
                    l2 += @abs(v[j]);
                }
                fwht128(&v);
                for (0..128) |j| {
                    const sv: f64 = @floatCast(w2_svh[ei][b + j]);
                    out[r * L + b + j] += wk * bfRound(v[j] * sv);
                    cond[r * L + b + j] += @max(@abs(wk) * (l2 / @sqrt(128.0)) * @abs(sv) * 4.0, 1.0);
                }
            }
        }
    }
}

pub fn refRmsNorm(x_f32: []const f32, w_bf16: []const u16, rows: usize, k: usize, n: usize, out: []f64, cond: []f64) void {
    for (0..rows) |r| {
        var ss: f64 = 0;
        for (0..k) |d| {
            const v: f64 = x_f32[r * k + d];
            ss += v * v;
        }
        const rstd = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(k)) + 1e-5);
        for (0..n) |d| {
            out[r * n + d] = x_f32[r * k + d] * rstd * c.fromBf16(w_bf16[d]);
            cond[r * n + d] = @abs(out[r * n + d]) + 1.0;
        }
    }
}

fn fwht128Sim(v: *const [128]f64, acc: c.Accum, order: rows_.Order, out: *[128]f64) void {
    const sc: f64 = 1.0 / @sqrt(128.0);
    var t: [128]f64 = undefined;
    for (0..128) |j| {
        for (0..128) |q| t[q] = (if (@popCount(q & j) & 1 == 1) -v[q] else v[q]) * sc;
        out[j] = rows_.sumIn(acc, order, &t);
    }
}

pub fn simRotIn(x_bf16: []const u16, suh: []const f16, rows: usize, k: usize, acc: c.Accum, order: rows_.Order, out: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < k) : (b += 128) {
            var v: [128]f64 = undefined;
            var o: [128]f64 = undefined;
            for (0..128) |j| v[j] = c.fromBf16(x_bf16[r * k + b + j]) * @as(f64, @floatCast(suh[b + j]));
            fwht128Sim(&v, acc, order, &o);
            for (0..128) |j| out[r * k + b + j] = o[j];
        }
    }
}

pub fn simRotOut(x_f32: []const f32, svh: []const f16, suh: []const f16, rows: usize, n: usize, splits: usize, relu2: bool, acc: c.Accum, order: rows_.Order, out: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            var h1: [128]f64 = undefined;
            var sp_t: [4]f64 = undefined;
            for (0..128) |j| {
                for (0..splits) |sp| sp_t[sp] = x_f32[(sp * rows + r) * n + b + j];
                v[j] = rows_.sumIn(acc, order, sp_t[0..splits]);
            }
            fwht128Sim(&v, acc, order, &h1);
            if (!relu2) {
                for (0..128) |j| out[r * n + b + j] = h1[j] * @as(f64, @floatCast(svh[b + j]));
            } else {
                var u: [128]f64 = undefined;
                var h2: [128]f64 = undefined;
                for (0..128) |j| {
                    const x = bfRound(h1[j] * @as(f64, @floatCast(svh[b + j])));
                    u[j] = clampedRelu2(x, 16.0) * @as(f64, @floatCast(suh[b + j]));
                }
                fwht128Sim(&u, acc, order, &h2);
                for (0..128) |j| out[r * n + b + j] = h2[j];
            }
        }
    }
}

pub fn simSmall(a: std.mem.Allocator, bits: u8, x_f16: []const f16, trellis: []const i16, rows: usize, n: usize, k: usize, acc: c.Accum, order: rows_.Order, out: []f64) !void {
    const wq = try a.alloc(f16, k * n);
    defer a.free(wq);
    const terms = try a.alloc(f64, k);
    defer a.free(terms);
    fmt.unpack(widthOf(bits), .mcg, trellis, k / 16, n / 16, wq);
    for (0..rows) |r| for (0..n) |ni| {
        for (0..k) |ki| terms[ki] = @as(f64, @floatCast(x_f16[r * k + ki])) * @as(f64, @floatCast(wq[ki * n + ni]));
        out[r * n + ni] = rows_.sumIn(acc, order, terms);
    };
}

pub fn simMoe(
    a: std.mem.Allocator,
    bits: u8,
    x_bf16: []const u16,
    suh: []const f16,
    tids: []const u32,
    tw: []const f32,
    w1_tr: [moe_e][]const i16,
    w2_tr: [moe_e][]const i16,
    w1_svh: [moe_e][]const f16,
    w2_suh: [moe_e][]const f16,
    w2_svh: [moe_e][]const f16,
    rows: usize,
    L: usize,
    acc: c.Accum,
    order: rows_.Order,
    out: []f64,
) !void {
    const w = widthOf(bits);
    var w1_f: [moe_e][]f16 = undefined;
    var w2_f: [moe_e][]f16 = undefined;
    for (0..moe_e) |ei| {
        const pad: usize = moe_pad[ei];
        w1_f[ei] = try a.alloc(f16, L * pad);
        w2_f[ei] = try a.alloc(f16, pad * L);
        fmt.unpack(w, .mcg, w1_tr[ei], L / 16, pad / 16, w1_f[ei]);
        fmt.unpack(w, .mcg, w2_tr[ei], pad / 16, L / 16, w2_f[ei]);
    }
    defer for (0..moe_e) |ei| {
        a.free(w1_f[ei]);
        a.free(w2_f[ei]);
    };
    const x_rot = try a.alloc(f64, rows * L);
    defer a.free(x_rot);
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < L) : (b += 128) {
            var v: [128]f64 = undefined;
            for (0..128) |j| v[j] = c.fromBf16(x_bf16[r * L + b + j]) * @as(f64, @floatCast(suh[b + j]));
            fwht128(&v);
            for (0..128) |j| x_rot[r * L + b + j] = @as(f64, @floatCast(@as(f16, @floatCast(v[j]))));
        }
    }
    const terms = try a.alloc(f64, @max(L, moe_max_pad));
    defer a.free(terms);
    const s1 = try a.alloc(f64, moe_max_pad);
    defer a.free(s1);
    const act_rot = try a.alloc(f64, moe_max_pad);
    defer a.free(act_rot);
    const s2 = try a.alloc(f64, L);
    defer a.free(s2);
    @memset(out, 0);
    for (0..rows) |r| {
        for (0..moe_topk) |ki| {
            const ei = tids[r * moe_topk + ki];
            const wk: f64 = tw[r * moe_topk + ki];
            const pad: usize = moe_pad[ei];
            const act_i: usize = moe_act[ei];
            for (0..pad) |ni| {
                for (0..L) |di| terms[di] = x_rot[r * L + di] * @as(f64, @floatCast(w1_f[ei][di * pad + ni]));
                s1[ni] = rows_.sumIn(acc, order, terms[0..L]);
            }
            var b: usize = 0;
            while (b < pad) : (b += 128) {
                var v: [128]f64 = undefined;
                for (0..128) |j| v[j] = s1[b + j];
                fwht128(&v);
                for (0..128) |j| {
                    var act: f64 = 0;
                    if (b + j < act_i) {
                        const xv = bfRound(v[j] * @as(f64, @floatCast(w1_svh[ei][b + j])));
                        act = clampedRelu2(xv, 16.0);
                    }
                    v[j] = act * @as(f64, @floatCast(w2_suh[ei][b + j]));
                }
                fwht128(&v);
                for (0..128) |j| act_rot[b + j] = @as(f64, @floatCast(@as(f16, @floatCast(v[j]))));
            }
            for (0..L) |ni| {
                for (0..pad) |di| terms[di] = act_rot[di] * @as(f64, @floatCast(w2_f[ei][di * L + ni]));
                s2[ni] = rows_.sumIn(acc, order, terms[0..pad]);
            }
            b = 0;
            while (b < L) : (b += 128) {
                var v: [128]f64 = undefined;
                for (0..128) |j| v[j] = s2[b + j];
                fwht128(&v);
                for (0..128) |j| out[r * L + b + j] += wk * bfRound(v[j] * @as(f64, @floatCast(w2_svh[ei][b + j])));
            }
        }
    }
}

pub fn simRmsNorm(a: std.mem.Allocator, x_f32: []const f32, w_bf16: []const u16, rows: usize, k: usize, n: usize, acc: c.Accum, order: rows_.Order, out: []f64) !void {
    const terms = try a.alloc(f64, k);
    defer a.free(terms);
    for (0..rows) |r| {
        for (0..k) |d| {
            const v: f64 = x_f32[r * k + d];
            terms[d] = v * v;
        }
        const ss = rows_.sumIn(acc, order, terms);
        const rstd = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(k)) + 1e-5);
        for (0..n) |d| out[r * n + d] = x_f32[r * k + d] * rstd * c.fromBf16(w_bf16[d]);
    }
}
