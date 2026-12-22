//! NemoChonk's mixers on the real quant (TF_NEMOCHONK_EXL3) against float64 formulas: GDP, sparse MQA with indexer.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config_hf = @import("../config_hf.zig");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const mixer = @import("mixer.zig");
const state = @import("state.zig");
const rig = @import("gpu_rig_test.zig");

const nc = hip.launches.nemochonk;
const Dense = rig.Dense;
const Checkpoint = core.checkpoint.Checkpoint;
const gpa = std.testing.allocator;
const io = std.testing.io;

fn sigmoid(x: f64) f64 {
    return 1 / (1 + @exp(-x));
}

fn silu(x: f64) f64 {
    return x * sigmoid(x);
}

/// y [n] = W x of a dense [n, k] matrix (fp32 as stored).
fn matvec(a: std.mem.Allocator, w: []const f32, x: []const f64) ![]f64 {
    const y = try a.alloc(f64, w.len / x.len);
    for (y, 0..) |*o, i| {
        var acc: f64 = 0;
        for (x, w[i * x.len ..][0..x.len]) |xv, wv| acc += xv * wv;
        o.* = acc;
    }
    return y;
}

fn l2(x: []f64, scale: f64) void {
    var ss: f64 = 0;
    for (x) |v| ss += v * v;
    const inv = scale / @sqrt(ss + 1e-6);
    for (x) |*v| v.* *= inv;
}

fn layerNorm(a: std.mem.Allocator, x: []const f64, w: []const f32, b: []const f32, eps: f64) ![]f64 {
    var mean: f64 = 0;
    for (x) |v| mean += v;
    mean /= @floatFromInt(x.len);
    var vr: f64 = 0;
    for (x) |v| vr += (v - mean) * (v - mean);
    const inv = 1 / @sqrt(vr / @as(f64, @floatFromInt(x.len)) + eps);
    const y = try a.alloc(f64, x.len);
    for (y, x, w, b) |*o, v, g, bb| o.* = (v - mean) * inv * g + bb;
    return y;
}

fn name(buf: []u8, stem: []const u8, leaf: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ stem, leaf });
}

/// GDP in float64, token by token, as modeling_nemochonk.py writes it.
const GdpRef = struct {
    q: Dense,
    k: Dense,
    v: Dense,
    z: Dense,
    o: Dense,
    decay: []f32,
    beta: []f32,
    conv: []f32,
    a_log: []f32,
    dt_bias: []f32,
    o_norm: []f32,
    win: []f64,
    rec: []f64,
    c: *const config.Config,

    fn of(a: std.mem.Allocator, ck: *Checkpoint, m: []const u8, c: *const config.Config) !GdpRef {
        var b: [192]u8 = undefined;
        const channels: usize = c.gdpQDim() + c.gdpKDim() + c.gdpVDim();
        const win = try a.alloc(f64, (c.gdp_conv - 1) * channels);
        @memset(win, 0);
        const rec = try a.alloc(f64, @as(usize, c.gdp_heads) * c.gdp_v_dim * c.gdp_qk_dim);
        @memset(rec, 0);
        return .{
            .q = try Dense.of(a, ck, try name(&b, m, "q_proj")),
            .k = try Dense.of(a, ck, try name(&b, m, "k_proj")),
            .v = try Dense.of(a, ck, try name(&b, m, "v_proj")),
            .z = try Dense.of(a, ck, try name(&b, m, "o_gate_proj")),
            .o = try Dense.of(a, ck, try name(&b, m, "o_proj")),
            .decay = try rig.floats(a, ck, try name(&b, m, "decay_proj.weight")),
            .beta = try rig.floats(a, ck, try name(&b, m, "beta_proj.weight")),
            .conv = try rig.floats(a, ck, try name(&b, m, "conv1d.weight")),
            .a_log = try rig.floats(a, ck, try name(&b, m, "A_log")),
            .dt_bias = try rig.floats(a, ck, try name(&b, m, "dt_bias")),
            .o_norm = try rig.floats(a, ck, try name(&b, m, "o_norm.weight")),
            .win = win,
            .rec = rec,
            .c = c,
        };
    }

    fn step(g: *GdpRef, a: std.mem.Allocator, x: []const f64) ![]f64 {
        const c = g.c;
        const heads: usize = c.gdp_heads;
        const dk: usize = c.gdp_qk_dim;
        const dv: usize = c.gdp_v_dim;
        const steps: usize = c.gdp_householder;
        const taps: usize = c.gdp_conv;
        const cat = try std.mem.concat(a, f64, &.{ try g.q.apply(a, x), try g.k.apply(a, x), try g.v.apply(a, x) });
        const ch = cat.len;
        const conv = try a.alloc(f64, ch);
        for (conv, 0..) |*o, i| {
            var acc: f64 = 0;
            for (0..taps - 1) |t| acc += g.win[t * ch + i] * g.conv[i * taps + t];
            acc += cat[i] * g.conv[i * taps + taps - 1];
            o.* = silu(acc);
        }
        for (0..taps - 2) |t| @memcpy(g.win[t * ch ..][0..ch], g.win[(t + 1) * ch ..][0..ch]);
        @memcpy(g.win[(taps - 2) * ch ..][0..ch], cat);
        const z = try g.z.apply(a, x);
        const av = try matvec(a, g.decay, x);
        const bv = try matvec(a, g.beta, x);
        const dq = heads * dk;
        const u = try a.alloc(f64, heads * dv);
        for (0..heads) |h| {
            const q = conv[h * dk ..][0..dk];
            l2(q, 1 / @sqrt(@as(f64, @floatFromInt(dk))));
            const pre = av[h] + g.dt_bias[h];
            const soft = if (pre > 20) pre else std.math.log1p(@exp(pre));
            const decay = @exp(-@exp(@as(f64, g.a_log[h])) * soft);
            const s = g.rec[h * dv * dk ..][0 .. dv * dk];
            for (s) |*e| e.* *= decay;
            for (0..steps) |p| {
                const k = conv[dq + (h * steps + p) * dk ..][0..dk];
                l2(k, 1);
                const v = conv[dq + heads * steps * dk + (h * steps + p) * dv ..][0..dv];
                const beta = sigmoid(bv[h * steps + p]);
                for (0..dv) |j| {
                    var pred: f64 = 0;
                    for (0..dk) |i| pred += s[j * dk + i] * k[i];
                    const delta = (v[j] - pred) * beta;
                    for (0..dk) |i| s[j * dk + i] += delta * k[i];
                }
            }
            const uh = u[h * dv ..][0..dv];
            var ms: f64 = 0;
            for (0..dv) |j| {
                var o: f64 = 0;
                for (0..dk) |i| o += s[j * dk + i] * q[i];
                uh[j] = o * silu(z[h * dv + j]);
                ms += uh[j] * uh[j];
            }
            const inv = 1 / @sqrt(ms / @as(f64, @floatFromInt(dv)) + c.norm_eps);
            for (uh, 0..) |*e, j| e.* *= inv * g.o_norm[h * dv + j];
        }
        return g.o.apply(a, u);
    }
};

/// Sparse MQA with the lightning indexer in float64: keys of every row, a query's top `topk` past that many.
const DsaRef = struct {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    qn_w: []f32,
    qn_b: []f32,
    kn_w: []f32,
    kn_b: []f32,
    wq: []f32,
    wk: []f32,
    wts: []f32,
    keys: std.ArrayList([]f64) = .empty,
    vals: std.ArrayList([]f64) = .empty,
    kidx: std.ArrayList([]f64) = .empty,
    c: *const config.Config,

    fn of(a: std.mem.Allocator, ck: *Checkpoint, m: []const u8, c: *const config.Config) !DsaRef {
        var b: [192]u8 = undefined;
        return .{
            .q = try Dense.of(a, ck, try name(&b, m, "q_proj")),
            .k = try Dense.of(a, ck, try name(&b, m, "k_proj")),
            .v = try Dense.of(a, ck, try name(&b, m, "v_proj")),
            .o = try Dense.of(a, ck, try name(&b, m, "o_proj")),
            .qn_w = try rig.floats(a, ck, try name(&b, m, "indexer_q_input_norm.weight")),
            .qn_b = try rig.floats(a, ck, try name(&b, m, "indexer_q_input_norm.bias")),
            .kn_w = try rig.floats(a, ck, try name(&b, m, "indexer_k_norm.weight")),
            .kn_b = try rig.floats(a, ck, try name(&b, m, "indexer_k_norm.bias")),
            .wq = try rig.floats(a, ck, try name(&b, m, "indexer_wq_b.weight")),
            .wk = try rig.floats(a, ck, try name(&b, m, "indexer_wk.weight")),
            .wts = try rig.floats(a, ck, try name(&b, m, "indexer_weights_proj.weight")),
            .c = c,
        };
    }

    /// Row x's key, value and indexer key into the caches.
    fn put(r: *DsaRef, a: std.mem.Allocator, x: []const f64) !void {
        try r.keys.append(a, try r.k.apply(a, x));
        try r.vals.append(a, try r.v.apply(a, x));
        try r.kidx.append(a, try layerNorm(a, try matvec(a, r.wk, x), r.kn_w, r.kn_b, r.c.ix_norm_eps));
    }

    /// The output of row x at position `pos` (its key already put).
    fn out(r: *DsaRef, a: std.mem.Allocator, x: []const f64, pos: usize) ![]f64 {
        const c = r.c;
        const n = pos + 1;
        const keep = try a.alloc(bool, n);
        @memset(keep, true);
        if (r.keys.items.len > c.dsa_topk and n > c.dsa_topk) {
            const qi = try matvec(a, r.wq, try layerNorm(a, x, r.qn_w, r.qn_b, c.ix_norm_eps));
            const wv = try matvec(a, r.wts, x);
            const scale = 1 / @sqrt(@as(f64, @floatFromInt(c.ix_heads * c.ix_dim)));
            const score = try a.alloc(f64, n);
            for (score, 0..) |*sv, s| {
                var tot: f64 = 0;
                for (0..c.ix_heads) |h| {
                    var d: f64 = 0;
                    for (qi[h * c.ix_dim ..][0..c.ix_dim], r.kidx.items[s]) |qv, kv| d += qv * kv;
                    tot += @max(d, 0) * wv[h] * scale;
                }
                sv.* = tot;
            }
            const sorted = try a.dupe(f64, score);
            std.mem.sort(f64, sorted, {}, std.sort.desc(f64));
            const cut = sorted[c.dsa_topk - 1];
            for (keep, score) |*k, sv| k.* = sv >= cut;
        }
        const q = try r.q.apply(a, x);
        const hd: usize = c.head_dim;
        const att = try a.alloc(f64, q.len);
        const p = try a.alloc(f64, n);
        for (0..c.attn_heads) |h| {
            var m: f64 = -std.math.inf(f64);
            for (p, 0..) |*pv, s| {
                var d: f64 = 0;
                for (q[h * hd ..][0..hd], r.keys.items[s]) |qv, kv| d += qv * kv;
                pv.* = if (keep[s]) d / @sqrt(@as(f64, @floatFromInt(hd))) else -std.math.inf(f64);
                m = @max(m, pv.*);
            }
            var sum: f64 = 0;
            for (p) |*pv| {
                pv.* = @exp(pv.* - m);
                sum += pv.*;
            }
            const o = att[h * hd ..][0..hd];
            @memset(o, 0);
            for (p, 0..) |pv, s| for (o, r.vals.items[s]) |*ov, vv| {
                ov.* += pv / sum * vv;
            };
        }
        return r.o.apply(a, att);
    }
};

/// `rows` random bf16 rows [rows, d] and their float64 values.
fn inputs(a: std.mem.Allocator, rows: usize, d: usize, seed: u64) !struct { bits: []u16, x: [][]f64 } {
    var rng = std.Random.DefaultPrng.init(seed);
    const bits = try a.alloc(u16, rows * d);
    for (bits) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    const x = try a.alloc([]f64, rows);
    for (x, 0..) |*r, i| {
        r.* = try a.alloc(f64, d);
        for (r.*, bits[i * d ..][0..d]) |*v, b| v.* = rig.act(b, true);
    }
    return .{ .bits = bits, .x = x };
}

fn firstBlock(c: *const config.Config, kind: config.MixerKind) usize {
    var i: usize = 0;
    while (c.blocks()[i].mixer != kind) i += 1;
    return i;
}

test "NemoChonk GDP mixer: two calls (3 then 2 tokens) equal the float64 recurrence token by token" {
    const dir = rig.checkpointDir() orelse return error.SkipZigTest;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const b = firstBlock(&c, .gdp);
    const g = try rig.Gpu.open(256 << 20);
    defer g.close();
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = 0, .blocks = b + 1 });
    defer w.deinit();
    var st = try state.init(gpa, &g.r, &c, 8, nc.kv_bf16);
    defer st.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const rows = 5;
    const in = try inputs(a, rows, c.hidden, 0x6D70);
    var dx = try g.upload(in.bits);
    defer dx.free();
    const l = w.layers[b];
    const o = g.ops();
    const got = try a.alloc(u16, rows * c.hidden);
    var at: usize = 0;
    for ([_]usize{ 3, 2 }) |n| {
        const x: hip.ops.Tensor = .{ .ptr = @intFromPtr(dx.ptr) + at * c.hidden * 2, .kind = .bf16 };
        const u = try mixer.gdp(o, l.mixer.gdp, &c, st.gdp[l.slot], st.flip, x, n);
        try g.stream.synchronize();
        const part = try g.download(u16, u.ptr, n * c.hidden);
        defer gpa.free(part);
        @memcpy(got[at * c.hidden ..][0 .. n * c.hidden], part);
        st.flip ^= 1;
        at += n;
    }
    var name_buf: [96]u8 = undefined;
    var ref = try GdpRef.of(a, &ck, try std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mixer", .{c.blocks()[b].block_idx}), &c);
    var worst: rig.Quality = .{ .err = 0, .cos = 1 };
    for (0..rows) |r| {
        const want = try ref.step(a, in.x[r]);
        const row = try a.alloc(f32, c.hidden);
        for (row, got[r * c.hidden ..][0..c.hidden]) |*v, bits| v.* = @floatCast(rig.act(bits, true));
        const q = rig.rel(want, row);
        worst = .{ .err = @max(worst.err, q.err), .cos = @min(worst.cos, q.cos) };
    }
    std.debug.print("  nemochonk GDP block {d}: worst relative rms error {e:.3}, worst cosine {d:.6}\n", .{ c.blocks()[b].block_idx, worst.err, worst.cos });
    try std.testing.expect(worst.err < 2e-2 and worst.cos > 0.9998);
}

/// The first DSA layer on `total` rows in two calls (the second past `topk` keys), KV of `kv`; its worst rows.
fn dsaCase(kv: c_int, total: usize, split: usize, check: []const usize) !rig.Quality {
    const dir = rig.checkpointDir().?;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const b = firstBlock(&c, .dsa);
    const g = try rig.Gpu.open(1 << 30);
    defer g.close();
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = 0, .blocks = b + 1 });
    defer w.deinit();
    var st = try state.init(gpa, &g.r, &c, total, kv);
    defer st.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const in = try inputs(a, total, c.hidden, 0x0D5A);
    var dx = try g.upload(in.bits);
    defer dx.free();
    const l = w.layers[b];
    const got = try a.alloc(u16, total * c.hidden);
    for ([_][2]usize{ .{ 0, split }, .{ split, total } }) |span| {
        g.arena.reset();
        const n = span[1] - span[0];
        const x: hip.ops.Tensor = .{ .ptr = @intFromPtr(dx.ptr) + span[0] * c.hidden * 2, .kind = .bf16 };
        const u = try mixer.dsa(g.ops(), l.mixer.dsa, &c, st.dsa[l.slot], kv, span[0], x, n);
        try g.stream.synchronize();
        const part = try g.download(u16, u.ptr, n * c.hidden);
        defer gpa.free(part);
        @memcpy(got[span[0] * c.hidden ..][0 .. n * c.hidden], part);
    }
    var name_buf: [96]u8 = undefined;
    var ref = try DsaRef.of(a, &ck, try std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mixer", .{c.blocks()[b].block_idx}), &c);
    for (in.x) |x| try ref.put(a, x);
    var worst: rig.Quality = .{ .err = 0, .cos = 1 };
    for (check) |r| {
        const want = try ref.out(a, in.x[r], r);
        const row = try a.alloc(f32, c.hidden);
        for (row, got[r * c.hidden ..][0..c.hidden]) |*v, bits| v.* = @floatCast(rig.act(bits, true));
        const q = rig.rel(want, row);
        worst = .{ .err = @max(worst.err, q.err), .cos = @min(worst.cos, q.cos) };
    }
    return worst;
}

test "NemoChonk DSA mixer: causal rows and indexer rows (past 2048 keys) equal float64 attention, bf16 and fp8 KV" {
    if (rig.checkpointDir() == null) return error.SkipZigTest;
    const total = 2100;
    // rows 0, 1 and 1799 attend causally; 1800 still fits 2048 keys; 2060 and 2099 attend the indexer's 2048
    const check = [_]usize{ 0, 1, 1799, 1800, 2060, 2099 };
    const bf = try dsaCase(nc.kv_bf16, total, 1800, &check);
    std.debug.print("  nemochonk DSA bf16 KV: worst relative rms error {e:.3}, worst cosine {d:.6}\n", .{ bf.err, bf.cos });
    const f8 = try dsaCase(nc.kv_fp8, total, 1800, &check);
    std.debug.print("  nemochonk DSA fp8 KV: worst relative rms error {e:.3}, worst cosine {d:.6}\n", .{ f8.err, f8.cos });
    try std.testing.expect(bf.err < 2e-2 and bf.cos > 0.9998);
    try std.testing.expect(f8.err < 6e-2 and f8.cos > 0.998);
}
