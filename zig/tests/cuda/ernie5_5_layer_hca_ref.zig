//! `ernie5_5-layer-hca`'s float64 side: the shapes, the weights on the host, the block and each stage in float64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5_hca_cuda");
const synth = @import("ernie5_5_synth");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const e4m3 = core.quant.fp8.e4m3;
const hh = ernie.hca;
const fp8 = cuda.fp8;

/// Tokens 0 .. 259: two compressed rows (blocks 0 and 1), every later row's full 128-token window.
pub const T = 260;
pub const hidden = 4096;
pub const q_lora = 1024;
pub const heads = 64;
pub const hd = hh.head_dim;
pub const groups = 8;
pub const o_lora = 1024;
pub const eps: f32 = 1e-6;
const pre = "model.layers.1.self_attn.";
pub const comp = T / hh.ratio;

pub fn bf(h: u16) f64 {
    return c.fromBf16(h);
}

/// v rounded to bf16 as the vendor stores it (through fp32: the difference is far below the report's scale).
pub fn bfr(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}

/// A block-FP8 matrix [rows, cols] as the checkpoint holds it: e4m3 codes and fp32 128 x 128 scales.
pub const Fp8 = struct {
    rows: usize,
    cols: usize,
    codes: []u8,
    inv: []f32,

    pub fn make(a: std.mem.Allocator, name: []const u8, scale: []const u8, rows: usize, cols: usize) !Fp8 {
        const codes = try a.alloc(u8, rows * cols);
        try synth.fill(name, .f8_e4m3, &.{ rows, cols }, 0, codes);
        const br = (rows + 127) / 128;
        const bc = (cols + 127) / 128;
        const inv = try a.alloc(f32, br * bc);
        var sname: [160]u8 = undefined;
        const s = try std.fmt.bufPrint(&sname, "{s}{s}", .{ name, scale });
        try synth.fill(s, .f32, &.{ br, bc }, 0, std.mem.sliceAsBytes(inv));
        return .{ .rows = rows, .cols = cols, .codes = codes, .inv = inv };
    }

    pub fn at(m: Fp8, r: usize, k: usize) f64 {
        return e4m3(m.codes[r * m.cols + k]) * m.inv[(r / 128) * ((m.cols + 127) / 128) + k / 128];
    }

    /// Rows [row0, row0 + n) and inputs [k0, k0 + k) packed for the lane, on the device.
    pub fn upload(m: Fp8, r: *rig_.Rig, a: std.mem.Allocator, row0: usize, n: usize, k0: usize, k: usize) !cuda.qmmf.Weight {
        const sub = try a.alloc(u8, n * k);
        for (0..n) |i| @memcpy(sub[i * k ..][0..k], m.codes[(row0 + i) * m.cols + k0 ..][0..k]);
        const codes = try a.alloc(u8, fp8.padded(n) * k);
        fp8.packCodes(codes, sub, n, k);
        const tiles = try a.alloc(f32, fp8.padded(n) * (k / fp8.group));
        fp8.packScalesAt(tiles, m.inv, m.rows, m.cols, row0, k0, n, k);
        return fp8.weight(try r.input(codes), try r.input(std.mem.sliceAsBytes(tiles)), n, k);
    }
};

/// A bf16 tensor of the map, filled from its name.
pub fn bf16Of(a: std.mem.Allocator, name: []const u8, dims: []const u64) ![]u16 {
    var n: usize = 1;
    for (dims) |d| n *= d;
    const out = try a.alloc(u16, n);
    try synth.fill(name, .bf16, dims, 0, std.mem.sliceAsBytes(out));
    return out;
}

pub fn f32Of(a: std.mem.Allocator, name: []const u8, dims: []const u64) ![]f32 {
    var n: usize = 1;
    for (dims) |d| n *= d;
    const out = try a.alloc(f32, n);
    try synth.fill(name, .f32, dims, 0, std.mem.sliceAsBytes(out));
    return out;
}

/// The layer's weights on the host, as the checkpoint would hold them.
pub const Weights = struct {
    q_down: Fp8,
    kv: Fp8,
    q_up: Fp8,
    wa: Fp8, // linear_o_group_proj [8 x 1024, 8 heads x 512]
    wb: Fp8, // o_proj [4096, 8 x 1024]
    gate: Fp8,
    q_norm: []u16,
    kv_norm: []u16,
    c_norm: []u16,
    c_kv: []u16, // the compressor's linear_wkv then linear_wgate, [2 x 512, 4096]
    ape: []f32,
    sinks: []f32,
    u: []u16,
    v: []u16,

    pub fn make(a: std.mem.Allocator) !Weights {
        const cmp = pre ++ "core_attention.compressor.";
        const wkv = try bf16Of(a, cmp ++ "linear_wkv.weight", &.{ hd, hidden });
        const wg = try bf16Of(a, cmp ++ "linear_wgate.weight", &.{ hd, hidden });
        const both = try a.alloc(u16, 2 * hd * hidden);
        @memcpy(both[0 .. hd * hidden], wkv);
        @memcpy(both[hd * hidden ..], wg);
        return .{
            .q_down = try Fp8.make(a, pre ++ "linear_q_down_proj.weight", "_scale_inv", q_lora, hidden),
            .kv = try Fp8.make(a, pre ++ "linear_kv_proj.weight", "_scale_inv", hd, hidden),
            .q_up = try Fp8.make(a, pre ++ "linear_q_up_proj.weight", "_scale_inv", heads * hd, q_lora),
            .wa = try Fp8.make(a, pre ++ "linear_o_group_proj", "_scale_inv", groups * o_lora, heads / groups * hd),
            .wb = try Fp8.make(a, pre ++ "o_proj.weight", "_scale_inv", hidden, groups * o_lora),
            .gate = try Fp8.make(a, pre ++ "gate_proj.weight", "_scale_inv", groups * o_lora, q_lora),
            .q_norm = try bf16Of(a, pre ++ "q_layernorm.weight", &.{q_lora}),
            .kv_norm = try bf16Of(a, pre ++ "kv_layernorm.weight", &.{hd}),
            .c_norm = try bf16Of(a, cmp ++ "norm.weight", &.{hd}),
            .c_kv = both,
            .ape = try f32Of(a, cmp ++ "ape", &.{ hh.ratio, hd }),
            .sinks = try f32Of(a, pre ++ "core_attention.attn_sink", &.{heads}),
            .u = try bf16Of(a, pre ++ "vha_postmix_U", &.{ heads, synth.vha_rank }),
            .v = try bf16Of(a, pre ++ "vha_postmix_V", &.{ heads, synth.vha_rank }),
        };
    }
};

/// The block in float64 from the same weights and h, bf16 where the vendor stores it (q's norm and rope rounded once).
pub fn reference(a: std.mem.Allocator, w: *const Weights, h: []const u16, freq: *const [hh.rope / 2]f32, scale: f32) ![]f64 {
    const hf = try a.alloc(f64, h.len);
    for (hf, h) |*o, v| o.* = bf(v);
    const qr = try proj(a, hf, hidden, w.q_down, true);
    const kv = try proj(a, hf, hidden, w.kv, true);
    normRows(qr, q_lora, w.q_norm);
    normRows(kv, hd, w.kv_norm);
    const q = try proj(a, qr, q_lora, w.q_up, true);
    // q per head: weightless RMSNorm, then the turn, rounded once
    for (0..T * heads) |i| {
        const x: *[hd]f64 = q[i * hd ..][0..hd];
        var sq: f64 = 0;
        for (x) |v| sq += v * v;
        const rs = 1 / @sqrt(sq / hd + eps);
        for (x) |*v| v.* *= rs;
        hh.turn(x, freq, @intCast(i / heads));
        for (x) |*v| v.* = bfr(v.*);
    }
    // the store: compressed rows, then the window's keys
    const store = try a.alloc(f64, (comp + T) * hd);
    const cw = try a.alloc(f64, hd);
    for (cw, w.c_norm) |*o, v| o.* = bf(v);
    const kvs = try a.alloc(f64, T * hd);
    const score = try a.alloc(f64, T * hd);
    const ck = try a.alloc(f64, 2 * hd * hidden);
    for (ck, w.c_kv) |*x, b| x.* = bf(b);
    for (0..T) |tk| for (0..hd) |oc| {
        var s0: f64 = 0;
        var s1: f64 = 0;
        for (hf[tk * hidden ..][0..hidden], ck[oc * hidden ..][0..hidden], ck[(hd + oc) * hidden ..][0..hidden]) |x, k0, k1| {
            s0 += x * k0;
            s1 += x * k1;
        }
        kvs[tk * hd + oc] = s0;
        score[tk * hd + oc] = s1;
    };
    var tmp: [2 * hh.ratio]f64 = undefined;
    for (0..comp) |j| {
        const row: *[hd]f64 = store[j * hd ..][0..hd];
        hh.compress(kvs[j * hh.ratio * hd ..][0 .. hh.ratio * hd], score[j * hh.ratio * hd ..][0 .. hh.ratio * hd], w.ape, cw[0..hd], freq, @intCast(j * hh.ratio), eps, hh.exact, &tmp, row);
        for (row) |*v| v.* = bfr(v.*);
    }
    for (0..T) |t| {
        const row: *[hd]f64 = store[(comp + t) * hd ..][0..hd];
        @memcpy(row, kv[t * hd ..][0..hd]);
        hh.turn(row, freq, @intCast(t));
        for (row[hh.nope..]) |*v| v.* = bfr(v.*);
    }
    // attention, VHA, the inverse turn
    const o = try a.alloc(f64, T * heads * hd);
    const keys = try a.alloc(f64, hh.keys(T - 1) * hd);
    const t = try a.alloc(f64, 4 * hh.keys(T - 1) + 1 + hd);
    for (0..T) |r| {
        const n = hh.keys(r);
        const ws: usize = @intCast(hh.windowStart(r));
        var j: usize = 0;
        for (ws..r + 1) |p| {
            @memcpy(keys[j * hd ..][0..hd], store[(comp + p) * hd ..][0..hd]);
            j += 1;
        }
        for (0..hh.compressedRows(r)) |cr| {
            @memcpy(keys[j * hd ..][0..hd], store[cr * hd ..][0..hd]);
            j += 1;
        }
        for (0..heads) |hi| {
            const out: *[hd]f64 = o[(r * heads + hi) * hd ..][0..hd];
            hh.attend(q[(r * heads + hi) * hd ..][0..hd], keys[0 .. n * hd], w.sinks[hi], scale, hh.exact, t, out);
            for (out) |*v| v.* = bfr(v.*);
        }
        var u: [hh.vha_heads * hh.vha_rank]f64 = undefined;
        var vv: [hh.vha_heads * hh.vha_rank]f64 = undefined;
        for (&u, w.u) |*x, b| x.* = bf(b);
        for (&vv, w.v) |*x, b| x.* = bf(b);
        var col: [heads]f64 = undefined;
        var mixed: [heads]f64 = undefined;
        var vt: [heads]f64 = undefined;
        for (0..hd) |dd| {
            for (&col, 0..) |*x, hi| x.* = o[(r * heads + hi) * hd + dd];
            hh.vha(&col, &u, &vv, hh.exact, &vt, &mixed);
            for (mixed, 0..) |x, hi| o[(r * heads + hi) * hd + dd] = bfr(x);
        }
        for (0..heads) |hi| {
            const x: *[hd]f64 = o[(r * heads + hi) * hd ..][0..hd];
            hh.turnBack(x, freq, @intCast(r));
            for (x) |*v| v.* = bfr(v.*);
        }
    }
    // wo_a by groups, the gate, wo_b
    const z = try a.alloc(f64, T * groups * o_lora);
    const gk = (heads / groups) * hd;
    const wrow = try a.alloc(f64, gk);
    for (0..groups) |g| for (0..o_lora) |n| {
        for (wrow, 0..) |*x, k| x.* = w.wa.at(g * o_lora + n, k);
        for (0..T) |r| {
            var acc: f64 = 0;
            for (o[r * heads * hd + g * gk ..][0..gk], wrow) |v, wv| acc += v * wv;
            z[r * groups * o_lora + g * o_lora + n] = bfr(acc);
        }
    };
    const gl = try proj(a, qr, q_lora, w.gate, true);
    for (z, gl) |*zv, g| zv.* = bfr(zv.* * bfr(1 / (1 + @exp(-g))));
    return proj(a, z, groups * o_lora, w.wb, true);
}

/// bf16 device values as float64.
pub fn devF64(a: std.mem.Allocator, rig: *rig_.Rig, ptr: u64, n: usize) ![]f64 {
    const b = std.mem.bytesAsSlice(u16, try rig.bytes(ptr, n * 2));
    const out = try a.alloc(f64, n);
    for (out, b) |*o, v| o.* = bf(v);
    return out;
}

/// A stage's device output against float64 from the device's own inputs: equal bf16, and |error| / row RMS.
pub fn stage(name: []const u8, got: []const f64, want: []const f64, width: usize) void {
    var same: usize = 0;
    var worst: f64 = 0;
    var sum: f64 = 0;
    for (0..got.len / width) |r| {
        var sq: f64 = 0;
        for (want[r * width ..][0..width]) |v| sq += v * v;
        const rr = @sqrt(sq / @as(f64, @floatFromInt(width)));
        for (got[r * width ..][0..width], want[r * width ..][0..width]) |g, v| {
            same += @intFromBool(c.toBf16(@floatCast(v)) == c.toBf16(@floatCast(g)));
            const e = if (rr > 0) @abs(g - v) / rr else @abs(g - v);
            worst = @max(worst, e);
            sum += e;
        }
    }
    const n: f64 = @floatFromInt(got.len);
    std.debug.print("stage {s}: {d} of {d} bf16 equal to float64 from the device's inputs, |error| / row RMS mean {e:.3} max {e:.3}\n", .{ name, same, got.len, sum / n, worst });
}

/// Each stage in float64 from the device's inputs at the vendor's roundings: where the end leaves `reference`.
pub fn stages(a: std.mem.Allocator, w: *const Weights, rig: *rig_.Rig, dd: anytype, h: []const u16, freq: *const [hh.rope / 2]f32, scale: f32) !void {
    const hf = try a.alloc(f64, h.len);
    for (hf, h) |*o, v| o.* = bf(v);
    stage("q_down", try devF64(a, rig, dd.qr, T * q_lora), try proj(a, hf, hidden, w.q_down, true), q_lora);
    stage("kv", try devF64(a, rig, dd.kv, T * hd), try proj(a, hf, hidden, w.kv, true), hd);
    const qr = try devF64(a, rig, dd.qr, T * q_lora);
    normRows(qr, q_lora, w.q_norm);
    const qrn = try devF64(a, rig, dd.qrn, T * q_lora);
    stage("q_down's norm", qrn, qr, q_lora);
    const kv = try devF64(a, rig, dd.kv, T * hd);
    normRows(kv, hd, w.kv_norm);
    const kvn = try devF64(a, rig, dd.kvn, T * hd);
    stage("kv's norm", kvn, kv, hd);
    stage("q_up", try devF64(a, rig, dd.q, T * heads * hd), try proj(a, qrn, q_lora, w.q_up, true), hd);
    // q's norm and turn rounded once, as the vendor's (the device rounds after each)
    const q = try devF64(a, rig, dd.q, T * heads * hd);
    for (0..T * heads) |i| {
        const x: *[hd]f64 = q[i * hd ..][0..hd];
        var sq: f64 = 0;
        for (x) |v| sq += v * v;
        const rs = 1 / @sqrt(sq / hd + eps);
        for (x) |*v| v.* *= rs;
        hh.turn(x, freq, @intCast(i / heads));
        for (x) |*v| v.* = bfr(v.*);
    }
    const qn = try devF64(a, rig, dd.qn, T * heads * hd);
    stage("q's norm and turn", qn, q, hd);
    // the store: the window's keys from the device's kvn, the compressed rows from its fp32 projections
    const store = try devF64(a, rig, dd.store, (comp + T) * hd);
    for (0..T) |t| {
        const row: *[hd]f64 = kvn[t * hd ..][0..hd];
        hh.turn(row, freq, @intCast(t));
        for (row[hh.nope..]) |*v| v.* = bfr(v.*);
    }
    stage("the window's keys", store[comp * hd ..], kvn, hd);
    const st = std.mem.bytesAsSlice(f32, try a.dupe(u8, try rig.bytes(dd.st, T * 2 * hd * 4)));
    const kvs = try a.alloc(f64, T * hd);
    const score = try a.alloc(f64, T * hd);
    for (0..T) |t| for (0..hd) |ch| {
        kvs[t * hd + ch] = st[t * 2 * hd + ch];
        score[t * hd + ch] = st[t * 2 * hd + hd + ch];
    };
    const cw = try a.alloc(f64, hd);
    for (cw, w.c_norm) |*o, v| o.* = bf(v);
    const crow = try a.alloc(f64, comp * hd);
    var tmp: [2 * hh.ratio]f64 = undefined;
    for (0..comp) |j| {
        const row: *[hd]f64 = crow[j * hd ..][0..hd];
        hh.compress(kvs[j * hh.ratio * hd ..][0 .. hh.ratio * hd], score[j * hh.ratio * hd ..][0 .. hh.ratio * hd], w.ape, cw[0..hd], freq, @intCast(j * hh.ratio), eps, hh.exact, &tmp, row);
        for (row) |*v| v.* = bfr(v.*);
    }
    stage("the compressor", store[0 .. comp * hd], crow, hd);
    // attention from the device's q and store
    const o = try a.alloc(f64, T * heads * hd);
    const keys = try a.alloc(f64, hh.keys(T - 1) * hd);
    const tt = try a.alloc(f64, 4 * hh.keys(T - 1) + 1 + hd);
    for (0..T) |r| {
        const n = hh.keys(r);
        const ws: usize = @intCast(hh.windowStart(r));
        var j: usize = 0;
        for (ws..r + 1) |p| {
            @memcpy(keys[j * hd ..][0..hd], store[(comp + p) * hd ..][0..hd]);
            j += 1;
        }
        for (0..hh.compressedRows(r)) |cr| {
            @memcpy(keys[j * hd ..][0..hd], store[cr * hd ..][0..hd]);
            j += 1;
        }
        for (0..heads) |hi| {
            const out: *[hd]f64 = o[(r * heads + hi) * hd ..][0..hd];
            hh.attend(qn[(r * heads + hi) * hd ..][0..hd], keys[0 .. n * hd], w.sinks[hi], scale, hh.exact, tt, out);
            for (out) |*v| v.* = bfr(v.*);
        }
    }
    const od = try devF64(a, rig, dd.o, T * heads * hd);
    stage("attention", od, o, hd);
    // VHA from the device's attention, the turn back from its VHA
    var u: [hh.vha_heads * hh.vha_rank]f64 = undefined;
    var vv: [hh.vha_heads * hh.vha_rank]f64 = undefined;
    for (&u, w.u) |*x, b| x.* = bf(b);
    for (&vv, w.v) |*x, b| x.* = bf(b);
    const mixed = try a.alloc(f64, T * heads * hd);
    var col: [heads]f64 = undefined;
    var mx: [heads]f64 = undefined;
    var vt: [heads]f64 = undefined;
    for (0..T) |r| for (0..hd) |di| {
        for (&col, 0..) |*x, hi| x.* = od[(r * heads + hi) * hd + di];
        hh.vha(&col, &u, &vv, hh.exact, &vt, &mx);
        for (mx, 0..) |x, hi| mixed[(r * heads + hi) * hd + di] = bfr(x);
    };
    const ov = try devF64(a, rig, dd.ov, T * heads * hd);
    stage("VHA", ov, mixed, hd);
    for (0..T * heads) |i| {
        const x: *[hd]f64 = ov[i * hd ..][0..hd];
        hh.turnBack(x, freq, @intCast(i / heads));
        for (x) |*v| v.* = bfr(v.*);
    }
    const oi = try devF64(a, rig, dd.oi, T * heads * hd);
    stage("turn back", oi, ov, hd);
    // wo_a by groups, the gate, the out gate, wo_b, each from the device's inputs
    const z = try a.alloc(f64, T * groups * o_lora);
    const gk = (heads / groups) * hd;
    const wrow = try a.alloc(f64, gk);
    for (0..groups) |g| for (0..o_lora) |n| {
        for (wrow, 0..) |*x, k| x.* = w.wa.at(g * o_lora + n, k);
        for (0..T) |r| {
            var acc: f64 = 0;
            for (oi[r * heads * hd + g * gk ..][0..gk], wrow) |v, wv| acc += v * wv;
            z[r * groups * o_lora + g * o_lora + n] = bfr(acc);
        }
    };
    const zd = try devF64(a, rig, dd.z, T * groups * o_lora);
    stage("wo_a", zd, z, o_lora);
    const gd = try devF64(a, rig, dd.g, T * groups * o_lora);
    stage("gate", gd, try proj(a, qrn, q_lora, w.gate, true), o_lora);
    const y = try a.alloc(f64, T * groups * o_lora);
    for (y, zd, gd) |*yv, zv, g| yv.* = bfr(zv * bfr(1 / (1 + @exp(-g))));
    const yd = try devF64(a, rig, dd.y, T * groups * o_lora);
    stage("out gate", yd, y, o_lora);
    stage("wo_b", try devF64(a, rig, dd.out, T * hidden), try proj(a, yd, groups * o_lora, w.wb, true), hidden);
}

/// x [T, k] times m's rows, each sum in float64, rounded to bf16 when `round`.
fn proj(a: std.mem.Allocator, x: []const f64, k: usize, m: Fp8, round: bool) ![]f64 {
    const y = try a.alloc(f64, T * m.rows);
    const row = try a.alloc(f64, k);
    for (0..m.rows) |n| {
        for (row, 0..) |*v, i| v.* = m.at(n, i);
        for (0..T) |r| {
            var acc: f64 = 0;
            for (x[r * k ..][0..k], row) |xv, wv| acc += xv * wv;
            y[r * m.rows + n] = if (round) bfr(acc) else acc;
        }
    }
    return y;
}

/// RMSNorm of each row times w, rounded to bf16 (fp32 inside, as the vendor's).
fn normRows(x: []f64, width: usize, w: []const u16) void {
    for (0..x.len / width) |r| {
        const row = x[r * width ..][0..width];
        var sq: f64 = 0;
        for (row) |v| sq += v * v;
        const rs = 1 / @sqrt(sq / @as(f64, @floatFromInt(width)) + eps);
        for (row, w) |*v, g| v.* = bfr(v.* * rs * bf(g));
    }
}
