//! Exact host simulator for flashnext_attn.cu and flashnext_batch.cu used to prove 0-bit compact QSA parity.
const std = @import("std");
const qsa = @import("cuda_attention.zig");
const scratch = @import("cuda_scratch.zig");
const compact = @import("cuda_qsa_compact.zig");
const state_mod = @import("state.zig");

pub const SimBackend = struct {
    pub const Buffer = []align(16) u8;
    a: std.mem.Allocator,
    live: usize = 0,
    copies: usize = 0,
    zeros: usize = 0,
    pub fn allocationBytes(n: usize) !u64 {
        return n;
    }
    pub fn allocate(b: *SimBackend, n: usize) !Buffer {
        const out = try b.a.alignedAlloc(u8, .@"16", n);
        @memset(out, 0xcc);
        b.live += 1;
        return out;
    }
    pub fn release(b: *SimBackend, buf: Buffer) void {
        b.a.free(buf);
        b.live -= 1;
    }
    pub fn zero(b: *SimBackend, buf: Buffer, off: usize, n: usize) !void {
        b.zeros += 1;
        @memset(buf[off..][0..n], 0);
    }
    pub fn copy(b: *SimBackend, to: Buffer, to_off: usize, from: Buffer, from_off: usize, n: usize) !void {
        b.copies += 1;
        @memcpy(to[to_off..][0..n], from[from_off..][0..n]);
    }
    pub fn write(_: *SimBackend, to: Buffer, off: usize, bytes: []const u8) !void {
        @memcpy(to[off..][0..bytes.len], bytes);
    }
    pub fn drain(_: *SimBackend) !void {}
};

fn bfToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn f32ToBf(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7fff + lsb)) >> 16);
}

fn rbf(v: f32) f32 {
    return bfToF32(f32ToBf(v));
}

fn partner(d: usize, half: usize) usize {
    return if (d < half) d + half else if (d < 2 * half) d - half else d;
}

fn rope(xn: f32, xpn: f32, d: usize, half: usize, pos: i32, inv: [*]const f32) f32 {
    if (d >= 2 * half) return xn;
    const i = if (d < half) d else d - half;
    const angle = @as(f32, @floatFromInt(pos)) * inv[i];
    const s = @sin(angle);
    const c = @cos(angle);
    return if (d < half) xn * c - xpn * s else xpn * s + xn * c;
}

fn mediaPos(pos: i32, d: usize, half: usize, rope3: u64, n: i32, delta: i32) i32 {
    if (rope3 == 0) return pos;
    if (pos < n) {
        const axis: i32 = @intCast((if (d < half) d else d - half) % 3);
        const tbl: [*]const i32 = @ptrFromInt(rope3);
        return tbl[@intCast(axis * n + pos)];
    }
    return pos + delta;
}

pub const SimCuda = struct {
    pub const Driver = struct {};
    pub const Module = struct { d: *const Driver };
    pub const Stream = struct { d: *const Driver };
    pub const Function = enum { prep, pool, scores, select, chunks, merge, gate, pool_media, copy_cols };
    pub const DeviceBuffer = struct { d: *const Driver, ptr: u64, len: usize };
    pub const Args = struct {
        data: [32]u64 = @splat(0),
        n: usize = 0,
        pub fn add(a: *Args, value: anytype) void {
            const T = @TypeOf(value);
            a.data[a.n] = if (T == f32) @as(u32, @bitCast(value)) else if (T == c_int or T == c_longlong) @bitCast(@as(i64, value)) else @intCast(value);
            a.n += 1;
        }
    };
    pub const Launch = struct {
        pub const Dims = struct { x: u32, y: u32 = 1, z: u32 = 1 };
        grid: Dims,
        block: Dims,
        shared: u32,
    };
    pub var launches: usize = 0;

    fn argConst(comptime T: type, a: *const Args, i: usize) [*]const T {
        return @ptrFromInt(a.data[i]);
    }
    fn argOptConst(comptime T: type, a: *const Args, i: usize) ?[*]const T {
        return if (a.data[i] == 0) null else @ptrFromInt(a.data[i]);
    }
    fn argMut(comptime T: type, a: *const Args, i: usize) [*]T {
        return @ptrFromInt(a.data[i]);
    }
    fn argInt(a: *const Args, i: usize) usize {
        return @intCast(@as(i64, @bitCast(a.data[i])));
    }
    fn argI32(a: *const Args, i: usize) i32 {
        return @intCast(@as(i64, @bitCast(a.data[i])));
    }
    fn argF32(a: *const Args, i: usize) f32 {
        return @bitCast(@as(u32, @truncate(a.data[i])));
    }

    fn runPrep(l: Launch, a: *const Args) void {
        const P = argConst(u16, a, 0);
        const pos0: usize = @intCast(argConst(i32, a, 1)[0]);
        const QW = argConst(f32, a, 2);
        const KW = argConst(f32, a, 3);
        const IW = argConst(f32, a, 4);
        const INV = argConst(f32, a, 5);
        const Q = argMut(u16, a, 6);
        const KC = argMut(u16, a, 7);
        const VC = argMut(u16, a, 8);
        const IQ = argMut(u16, a, 9);
        const IKC = argMut(u16, a, 10);
        const eps = argF32(a, 11);
        const pw = argInt(a, 12);
        const nq = argInt(a, 13);
        const nkv = argInt(a, 14);
        const ni = argInt(a, 15);
        const ihd = argInt(a, 16);
        const half = argInt(a, 17);
        const hd: usize = 256;
        for (0..l.grid.x) |r| {
            const pos = pos0 + r;
            const row = r * pw;
            for (0..l.grid.y) |head| {
                if (head >= nq + nkv + ni) {
                    const src = row + nq * 2 * hd + 2 * nkv * hd + ni * ihd;
                    for (0..ihd) |d| IKC[pos * ihd + d] = P[src + d];
                    continue;
                }
                const index = head >= nq + nkv;
                const width: usize = if (index) ihd else hd;
                const src = row + (if (head < nq) head * 2 * hd else if (head < nq + nkv) nq * 2 * hd + (head - nq) * hd else nq * 2 * hd + 2 * nkv * hd + (head - nq - nkv) * ihd);
                const w = if (head < nq) QW else if (head < nq + nkv) KW else IW;
                var ss: f32 = 0;
                for (0..width) |d| {
                    const x = bfToF32(P[src + d]);
                    ss += x * x;
                }
                const rinv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(width)) + eps);
                for (0..width) |d| {
                    const p = partner(d, half);
                    const xn = rbf(bfToF32(P[src + d]) * rinv * w[d]);
                    const xpn = rbf(bfToF32(P[src + p]) * rinv * w[p]);
                    const out = f32ToBf(rope(xn, xpn, d, half, @intCast(pos), INV));
                    if (head < nq) {
                        Q[(r * nq + head) * hd + d] = out;
                    } else if (!index) {
                        const slot = (pos * nkv + head - nq) * hd;
                        KC[slot + d] = out;
                        VC[slot + d] = P[row + nq * 2 * hd + nkv * hd + (head - nq) * hd + d];
                    } else {
                        IQ[(r * ni + head - nq - nkv) * ihd + d] = out;
                    }
                }
            }
        }
    }

    fn runCopyCols(l: Launch, a: *const Args) void {
        const src = argConst(u16, a, 0);
        const src_pitch = argInt(a, 1);
        const dst = argMut(u16, a, 2);
        const dst_pitch = argInt(a, 3);
        const width = argInt(a, 4);
        for (0..l.grid.y) |r| for (0..width) |col| {
            dst[r * dst_pitch + col] = src[r * src_pitch + col];
        };
    }

    fn runPool(l: Launch, a: *const Args, media: bool) void {
        const IKC = argConst(u16, a, 0);
        const POOLED = argMut(u16, a, 1);
        const p0: i32 = argConst(i32, a, 2)[0];
        const W = argConst(f32, a, 3);
        const INV = argConst(f32, a, 4);
        const eps = argF32(a, 5);
        const rows = argI32(a, 6);
        const di = argInt(a, 7);
        const half = argInt(a, 8);
        const ratio = argI32(a, 9);
        const rope3: u64 = if (media) a.data[10] else 0;
        const n: i32 = if (media) argI32(a, 11) else 0;
        const delta: i32 = if (media) argI32(a, 12) else 0;
        var xs: [256]f32 = undefined;
        for (0..l.grid.x) |bx| {
            const b: i32 = @divTrunc(p0, ratio) + @as(i32, @intCast(bx));
            if (ratio * b + ratio > p0 + rows) continue;
            const first: usize = @intCast(ratio * b);
            var ss: f32 = 0;
            for (0..di) |d| {
                var acc = bfToF32(IKC[first * di + d]);
                var k: usize = 1;
                while (k < @as(usize, @intCast(ratio))) : (k += 1) acc += bfToF32(IKC[(first + k) * di + d]);
                const x = rbf(acc / @as(f32, @floatFromInt(ratio)));
                xs[d] = x;
                ss += x * x;
            }
            const rinv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(di)) + eps);
            const bu: usize = @intCast(b);
            for (0..di) |d| {
                const p = partner(d, half);
                const xn = rbf(xs[d] * rinv * W[d]);
                const xpn = rbf(xs[p] * rinv * W[p]);
                const mp = mediaPos(ratio * b, d, half, rope3, n, delta);
                POOLED[bu * di + d] = f32ToBf(rope(xn, xpn, d, half, mp, INV));
            }
        }
    }

    fn runScores(l: Launch, a: *const Args) void {
        const IQ = argConst(u16, a, 0);
        const POOLED = argConst(u16, a, 1);
        const pos0: usize = @intCast(argConst(i32, a, 2)[0]);
        const SC = argMut(f32, a, 3);
        const nb = argInt(a, 4);
        const hi = argInt(a, 5);
        const ratio = argInt(a, 6);
        const top = argInt(a, 7);
        const di: usize = 128;
        const scale = @sqrt(@as(f32, @floatFromInt(di)));
        for (0..l.grid.x) |r| {
            const complete = (pos0 + r + 1) / ratio;
            if (complete <= top) continue;
            for (0..complete) |b| {
                var total: f32 = 0;
                for (0..hi) |h| {
                    var part: f32 = 0;
                    for (0..di) |d| part += bfToF32(POOLED[b * di + d]) * bfToF32(IQ[(r * hi + h) * di + d]);
                    total += @max(@as(f32, 0), part);
                }
                SC[r * nb + b] = total / scale;
            }
        }
    }

    fn runSelect(l: Launch, a: *const Args) void {
        const SC = argConst(f32, a, 0);
        const pos0: usize = @intCast(argConst(i32, a, 1)[0]);
        const IDS = argMut(i32, a, 2);
        const NKR = argMut(i32, a, 3);
        const SPR = argMut(i32, a, 4);
        const nb = argInt(a, 5);
        const idw = argInt(a, 6);
        const top = argInt(a, 7);
        const ratio = argInt(a, 8);
        var order: [1024]usize = undefined;
        for (0..l.grid.x) |r| {
            const pos = pos0 + r;
            const complete = (pos + 1) / ratio;
            if (complete <= top) {
                SPR[r] = 0;
                NKR[r] = @intCast(pos + 1);
                continue;
            }
            SPR[r] = 1;
            const scores = SC[r * nb ..][0..complete];
            for (0..complete) |b| order[b] = b;
            std.mem.sort(usize, order[0..complete], scores, struct {
                fn less(sc: []const f32, x: usize, y: usize) bool {
                    return sc[x] > sc[y] or (sc[x] == sc[y] and x < y);
                }
            }.less);
            std.mem.sort(usize, order[0..top], {}, std.sort.asc(usize));
            var count: usize = 0;
            for (order[0..top]) |b| for (0..ratio) |j| {
                IDS[r * idw + count] = @intCast(b * ratio + j);
                count += 1;
            };
            for (complete * ratio..pos + 1) |tok| {
                IDS[r * idw + count] = @intCast(tok);
                count += 1;
            }
            NKR[r] = @intCast(count);
        }
    }

    fn runChunks(l: Launch, a: *const Args) void {
        const Q = argConst(u16, a, 0);
        const KC = argConst(u16, a, 1);
        const VC = argConst(u16, a, 2);
        const pos0: usize = @intCast(argConst(i32, a, 3)[0]);
        const PO = argMut(f32, a, 4);
        const PM = argMut(f32, a, 5);
        const PL = argMut(f32, a, 6);
        const IDS = argOptConst(i32, a, 7);
        const NKR = argOptConst(i32, a, 8);
        const SPR = argOptConst(i32, a, 9);
        const nq = argInt(a, 10);
        const nkv = argInt(a, 11);
        const group = argInt(a, 12);
        const ch = argInt(a, 13);
        const nch = argInt(a, 14);
        const scale = argF32(a, 15);
        const idw = argInt(a, 16);
        const qsa_on = argInt(a, 17) != 0;
        const hd: usize = 256;
        for (0..l.grid.x) |r| {
            const sparse_row = qsa_on and SPR.?[r] != 0;
            const total: usize = if (sparse_row) @intCast(NKR.?[r]) else pos0 + r + 1;
            for (0..nkv) |kv| for (0..group) |gh| {
                const h = kv * group + gh;
                for (0..nch) |ci| {
                    const lo = ci * ch;
                    const hi = @min(total, lo + ch);
                    const slot = (r * nq + h) * nch + ci;
                    if (lo >= hi) {
                        PM[slot] = -std.math.inf(f32);
                        PL[slot] = 0;
                        @memset(PO[slot * hd ..][0..hd], 0);
                        continue;
                    }
                    var m: f32 = -std.math.inf(f32);
                    var den: f32 = 0;
                    var acc: [hd]f32 = @splat(0);
                    for (lo..hi) |idx| {
                        const tok: usize = if (sparse_row) @intCast(IDS.?[r * idw + idx]) else idx;
                        var dot: f32 = 0;
                        for (0..hd) |d| dot += bfToF32(Q[(r * nq + h) * hd + d]) * bfToF32(KC[(tok * nkv + kv) * hd + d]);
                        const s = dot * scale;
                        const nm = @max(m, s);
                        const alpha = if (m == -std.math.inf(f32)) @as(f32, 0) else @exp(m - nm);
                        const beta = @exp(s - nm);
                        den = den * alpha + beta;
                        for (0..hd) |d| acc[d] = acc[d] * alpha + beta * bfToF32(VC[(tok * nkv + kv) * hd + d]);
                        m = nm;
                    }
                    PM[slot] = m;
                    PL[slot] = den;
                    @memcpy(PO[slot * hd ..][0..hd], &acc);
                }
            };
        }
    }

    fn runMerge(l: Launch, a: *const Args) void {
        const PO = argConst(f32, a, 0);
        const PM = argConst(f32, a, 1);
        const PL = argConst(f32, a, 2);
        const OUT = argMut(u16, a, 4);
        const nq = argInt(a, 7);
        const nch = argInt(a, 11);
        const hd: usize = 256;
        for (0..l.grid.x) |r| for (0..nq) |h| {
            var m: f32 = -std.math.inf(f32);
            for (0..nch) |ci| m = @max(m, PM[(r * nq + h) * nch + ci]);
            var den: f32 = 0;
            var acc: [hd]f32 = @splat(0);
            for (0..nch) |ci| {
                const slot = (r * nq + h) * nch + ci;
                if (PL[slot] == 0) continue;
                const w = @exp(PM[slot] - m);
                den += PL[slot] * w;
                for (0..hd) |d| acc[d] += PO[slot * hd + d] * w;
            }
            for (0..hd) |d| OUT[(r * nq + h) * hd + d] = f32ToBf(acc[d] / den);
        };
    }

    fn runGate(l: Launch, a: *const Args) void {
        const O = argConst(u16, a, 0);
        const P = argConst(u16, a, 1);
        const OUT = argMut(u16, a, 2);
        const pw = argInt(a, 4);
        const nq = argInt(a, 5);
        const hd: usize = 256;
        for (0..l.grid.x) |r| for (0..nq) |h| for (0..hd) |d| {
            const o = bfToF32(O[(r * nq + h) * hd + d]);
            const gv = bfToF32(P[r * pw + h * 2 * hd + hd + d]);
            OUT[(r * nq + h) * hd + d] = f32ToBf(o / (1.0 + @exp(-gv)));
        };
    }

    pub const launch = struct {
        pub fn launch(f: Function, l: Launch, _: Stream, a: *Args) !void {
            launches += 1;
            switch (f) {
                .prep => runPrep(l, a),
                .copy_cols => runCopyCols(l, a),
                .pool => runPool(l, a, false),
                .pool_media => runPool(l, a, true),
                .scores => runScores(l, a),
                .select => runSelect(l, a),
                .chunks => runChunks(l, a),
                .merge => runMerge(l, a),
                .gate => runGate(l, a),
            }
        }
    };
};

pub const K = qsa.Kernels(SimCuda);
pub const State = state_mod.State(SimBackend);

pub fn kernels(d: *const SimCuda.Driver) K {
    return .{ .attention = .{ .d = d }, .batch = .{ .d = d }, .f = .{ .prep, .pool, .scores, .select, .chunks, .merge, .gate, .pool_media, .copy_cols } };
}

pub const Weights = struct {
    qn: []align(16) f32,
    kn: []align(16) f32,
    iqn: []align(16) f32,
    ikn: []align(16) f32,
    rope: []align(16) f32,
    pub fn init(a: std.mem.Allocator, g: qsa.Geometry) !Weights {
        const out: Weights = .{
            .qn = try a.alignedAlloc(f32, .@"16", 256),
            .kn = try a.alignedAlloc(f32, .@"16", 256),
            .iqn = try a.alignedAlloc(f32, .@"16", g.index_dim),
            .ikn = try a.alignedAlloc(f32, .@"16", g.index_dim),
            .rope = try a.alignedAlloc(f32, .@"16", g.rotary / 2),
        };
        for (out.qn, 0..) |*v, i| v.* = 0.75 + 0.003 * @as(f32, @floatFromInt(i % 19));
        for (out.kn, 0..) |*v, i| v.* = 0.85 + 0.002 * @as(f32, @floatFromInt(i % 23));
        for (out.iqn, 0..) |*v, i| v.* = 0.90 + 0.004 * @as(f32, @floatFromInt(i % 13));
        for (out.ikn, 0..) |*v, i| v.* = 0.80 + 0.005 * @as(f32, @floatFromInt(i % 17));
        for (out.rope, 0..) |*v, i| v.* = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(g.rotary)));
        return out;
    }
    pub fn deinit(w: Weights, a: std.mem.Allocator) void {
        a.free(w.qn);
        a.free(w.kn);
        a.free(w.iqn);
        a.free(w.ikn);
        a.free(w.rope);
    }
};

pub const StepOutput = struct {
    out: []u16,
    scores: []f32,
    ids: []i32,
    nkr: []i32,
    spr: []i32,
    pub fn deinit(o: StepOutput, a: std.mem.Allocator) void {
        a.free(o.out);
        a.free(o.scores);
        a.free(o.ids);
        a.free(o.nkr);
        a.free(o.spr);
    }
};

fn dbuf(d: *const SimCuda.Driver, slice: []u8) SimCuda.DeviceBuffer {
    return .{ .d = d, .ptr = @intFromPtr(slice.ptr), .len = slice.len };
}

/// Run one QSA pass on `state` using production `cuda_attention.encode` and `cuda_qsa_compact`.
pub fn runStep(
    a: std.mem.Allocator,
    d: *const SimCuda.Driver,
    b: *SimBackend,
    w: Weights,
    g: qsa.Geometry,
    state: *State,
    layer: usize,
    proj: []align(16) u8,
    rows: usize,
    gate: bool,
    workspace_opt: ?[]align(16) u8,
) !StepOutput {
    const is_compact = state.layout.compact_index;
    const p: qsa.Call = .{ .rows = rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = 1e-6, .gate = gate, .phase_scratch = true, .retain_scratch = true, .compact_index = is_compact };
    const z = try qsa.sizes(g, p);
    const plan = try scratch.layout(z, p);
    const owned_ws = workspace_opt == null;
    const ws = workspace_opt orelse try a.alignedAlloc(u8, .@"16", plan.stats.peak);
    defer if (owned_ws) a.free(ws);
    if (ws.len < plan.stats.peak) return error.Qwen4AttentionBuffer;
    @memset(ws[0..plan.stats.peak], 0xde);
    var buffers: [23]SimCuda.DeviceBuffer = undefined;
    var views: [23]K.View = undefined;
    for (scratch.transient, plan.offsets, plan.requests) |i, off, req| {
        if (scratch.slotFor(i, p) == null) continue;
        buffers[i] = dbuf(d, ws);
        views[i] = .{ .buffer = &buffers[i], .offset = off, .len = req.bytes };
    }
    buffers[0] = dbuf(d, proj);
    views[0] = .{ .buffer = &buffers[0], .len = proj.len };
    buffers[2] = dbuf(d, std.mem.sliceAsBytes(w.qn));
    buffers[3] = dbuf(d, std.mem.sliceAsBytes(w.kn));
    buffers[4] = dbuf(d, std.mem.sliceAsBytes(w.iqn));
    buffers[5] = dbuf(d, std.mem.sliceAsBytes(w.ikn));
    buffers[6] = dbuf(d, std.mem.sliceAsBytes(w.rope));
    for (2..7) |i| views[i] = .{ .buffer = &buffers[i], .len = buffers[i].len };
    const l = state.layout.layers[layer];
    const kv = [_]State.View{ try state.kv(l.key), try state.kv(l.value), try state.kv(l.pooled) };
    for (kv, [_]usize{ 8, 9, 12 }) |span, i| {
        buffers[i] = dbuf(d, span.buffer);
        views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = span.len };
    }
    if (is_compact) {
        const pos = [2]i32{ @intCast(state.base_pos), @intCast(state.base_pos % g.ratio) };
        try b.write(ws, views[1].offset, std.mem.asBytes(&pos));
        try compact.loadTail(b, state, l.index, ws, views[11].offset, g, state.base_pos);
    } else {
        const raw = try state.kv(l.index);
        buffers[11] = dbuf(d, raw.buffer);
        views[11] = .{ .buffer = &buffers[11], .offset = raw.offset, .len = raw.len };
        const start: i32 = @intCast(state.base_pos);
        try b.write(ws, views[1].offset, std.mem.asBytes(&start));
    }
    try kernels(d).encode(.{ .d = d }, g, p, views);
    if (is_compact) try compact.saveTails(b, state, l.index, ws, views[11].offset, g, state.base_pos, rows);
    const out_idx: usize = if (gate) 21 else 20;
    const out_bytes = ws[views[out_idx].offset..][0..views[out_idx].len];
    const out = try a.dupe(u16, @alignCast(std.mem.bytesAsSlice(u16, out_bytes)));
    errdefer a.free(out);
    const scores = if (z.sparse) try a.dupe(f32, @alignCast(std.mem.bytesAsSlice(f32, ws[views[13].offset..][0..views[13].len]))) else try a.alloc(f32, 0);
    errdefer a.free(scores);
    const ids = if (z.sparse) try a.dupe(i32, @alignCast(std.mem.bytesAsSlice(i32, ws[views[14].offset..][0..views[14].len]))) else try a.alloc(i32, 0);
    errdefer a.free(ids);
    const nkr = if (z.sparse) try a.dupe(i32, @alignCast(std.mem.bytesAsSlice(i32, ws[views[15].offset..][0..views[15].len]))) else try a.alloc(i32, 0);
    errdefer a.free(nkr);
    const spr = if (z.sparse) try a.dupe(i32, @alignCast(std.mem.bytesAsSlice(i32, ws[views[16].offset..][0..views[16].len]))) else try a.alloc(i32, 0);
    return .{ .out = out, .scores = scores, .ids = ids, .nkr = nkr, .spr = spr };
}
