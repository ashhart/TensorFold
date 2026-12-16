//! Host-memory CUDA simulator for Qwen4 QSA compaction parity and negative-control tests.
const std = @import("std");
const a = std.testing.allocator;
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const qsa = @import("cuda_attention.zig");
const cuda_gpu = @import("cuda_gpu.zig");
const arena_mod = @import("arena.zig");
const model_mod = @import("model.zig");
const state_mod = @import("state.zig");
const snap_mod = @import("snapshot.zig");
const convert = @import("core").quant.convert;

pub fn bfToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn f32ToBf(v: f32) u16 {
    return convert.bf16(v);
}

fn rbf(v: f32) f32 {
    return bfToF32(f32ToBf(v));
}

fn ropeVal(xn: f32, xpn: f32, d: usize, half: usize, pos: i32, inv: []const f32) f32 {
    if (d >= 2 * half) return xn;
    const i = if (d < half) d else d - half;
    const ang = @as(f32, @floatFromInt(pos)) * inv[i];
    const s = @sin(ang);
    const c = @cos(ang);
    return if (d < half) xn * c - xpn * s else xpn * s + xn * c;
}

pub const SimCuda = struct {
    pub const Driver = struct {
        prep_grid_y: u32 = 0,
        pool_calls: usize = 0,
        pool_media_calls: usize = 0,
        pool_media_grid_x: u32 = 0,
        pool_media_n: c_int = -1,
        pool_media_delta: c_int = -1,
        pool_media_rope3: u64 = 0,
        copy_cols_calls: usize = 0,
        score_calls: usize = 0,
        select_calls: usize = 0,
        inject_delta_offset: c_int = 0,
        inject_tail_shift: usize = 0,
        last_scores: []f32 = &.{},
        last_ids: []i32 = &.{},
        last_nkr: []i32 = &.{},
        last_spr: []i32 = &.{},
        api: Api = .{},

        const Api = struct {
            pub fn cuMemcpyDtoDAsync_v2(_: @This(), dst: u64, src: u64, n: usize, _: usize) c_int {
                if (n > 0) @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
                return 0;
            }
            pub fn cuMemsetD8Async(_: @This(), dst: u64, val: u8, n: usize, _: usize) c_int {
                if (n > 0) @memset(@as([*]u8, @ptrFromInt(dst))[0..n], val);
                return 0;
            }
        };

        pub fn check(_: *const @This(), rc: c_int, _: []const u8) !void {
            if (rc != 0) return error.SimCudaFailure;
        }
        pub fn synchronize(_: *const @This()) !void {}
    };

    pub const Context = struct {
        d: *const Driver,
        pub fn makeCurrent(_: *const @This()) !void {}
        pub fn healthy(_: *const @This()) bool {
            return true;
        }
    };

    pub const Stream = struct {
        d: *const Driver,
        handle: usize = 1,
        pub fn synchronize(_: @This()) !void {}
    };

    pub const Event = struct {
        pub fn init(_: *const Driver, _: bool) !@This() {
            return .{};
        }
        pub fn deinit(_: *@This()) void {}
        pub fn record(_: *@This(), _: Stream) !void {}
        pub fn synchronize(_: *@This()) !void {}
        pub fn elapsedMs(_: @This(), _: @This()) !f32 {
            return 0;
        }
    };

    pub const DeviceBuffer = struct {
        d: *const Driver,
        ptr: u64,
        len: usize,
        borrowed: bool = false,
        backing: ?[]align(16) u8 = null,

        pub fn alloc(d: *const Driver, n: usize) !@This() {
            const buf = try a.alignedAlloc(u8, .@"16", @max(n, 16));
            @memset(buf, 0xcc);
            return .{ .d = d, .ptr = @intFromPtr(buf.ptr), .len = n, .backing = buf };
        }
        pub fn fromHost(d: *const Driver, bytes: []const u8) !@This() {
            var out = try alloc(d, bytes.len);
            @memcpy(out.backing.?[0..bytes.len], bytes);
            return out;
        }
        pub fn at(b: @This(), offset: usize) !u64 {
            if (offset > b.len) return error.OutOfBounds;
            return b.ptr + offset;
        }
        pub fn uploadAsync(b: @This(), offset: usize, bytes: []const u8, _: usize) !void {
            if (offset > b.len or bytes.len > b.len - offset) return error.OutOfBounds;
            @memcpy(@as([*]u8, @ptrFromInt(b.ptr + offset))[0..bytes.len], bytes);
        }
        pub fn download(b: @This(), offset: usize, out: []u8) !void {
            if (offset > b.len or out.len > b.len - offset) return error.OutOfBounds;
            @memcpy(out, @as([*]const u8, @ptrFromInt(b.ptr + offset))[0..out.len]);
        }
        pub fn free(b: *@This()) void {
            if (b.backing) |mem| a.free(mem);
            b.backing = null;
        }
    };

    pub const HostBuffer = struct {
        bytes: []u8,
        pub fn free(_: *@This()) void {}
        pub fn device(_: @This()) !u64 {
            return 0;
        }
    };

    pub const KernelKind = enum { prep, pool, pool_media, scores, select, chunks, merge, gate, copy_cols, pointwise };

    pub const Function = struct {
        d: *const Driver,
        kind: KernelKind,
        pub fn attribute(_: @This(), _: anytype) !c_int {
            return 1024;
        }
        pub fn allowDynamicShared(_: @This(), _: u32) !void {}
    };

    pub const Module = struct {
        d: *const Driver,
        pub fn load(d: *const Driver, _: []const u8) !@This() {
            return .{ .d = d };
        }
        pub fn function(m: @This(), name: [:0]const u8) !Function {
            const s: []const u8 = name;
            if (std.mem.eql(u8, s, "fn_attn_prep")) return .{ .d = m.d, .kind = .prep };
            if (std.mem.eql(u8, s, "fn_qsa_pool")) return .{ .d = m.d, .kind = .pool };
            if (std.mem.eql(u8, s, "fn_qsa_pool_media")) return .{ .d = m.d, .kind = .pool_media };
            if (std.mem.eql(u8, s, "fn_qsa_scores")) return .{ .d = m.d, .kind = .scores };
            if (std.mem.eql(u8, s, "fn_qsa_select")) return .{ .d = m.d, .kind = .select };
            if (std.mem.eql(u8, s, "fn_attn_chunks_one")) return .{ .d = m.d, .kind = .chunks };
            if (std.mem.eql(u8, s, "fn_attn_merge")) return .{ .d = m.d, .kind = .merge };
            if (std.mem.eql(u8, s, "fn_attn_gate")) return .{ .d = m.d, .kind = .gate };
            if (std.mem.eql(u8, s, "fn_copy_cols")) return .{ .d = m.d, .kind = .copy_cols };
            return .{ .d = m.d, .kind = .pointwise };
        }
        pub fn unload(_: *@This()) void {}
    };

    pub const Config = struct {
        grid: struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 },
        block: struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 },
        shared: u32 = 0,
    };

    pub const Args = struct {
        u64s: [16]u64 = @splat(0),
        nu: usize = 0,
        i32s: [16]c_int = @splat(0),
        ni: usize = 0,
        f32s: [4]f32 = @splat(0),
        nf: usize = 0,
        pub fn add(s: *@This(), v: anytype) void {
            const T = @TypeOf(v);
            if (T == u64) {
                s.u64s[s.nu] = v;
                s.nu += 1;
            } else if (T == c_longlong) {
                s.u64s[s.nu] = @bitCast(v);
                s.nu += 1;
            } else if (T == c_int) {
                s.i32s[s.ni] = v;
                s.ni += 1;
            } else if (T == f32) {
                s.f32s[s.nf] = v;
                s.nf += 1;
            }
        }
    };

    pub const launch = struct {
        fn ptrU16(addr: u64) [*]u16 {
            return @ptrFromInt(addr);
        }
        fn ptrF32(addr: u64) [*]f32 {
            return @ptrFromInt(addr);
        }
        fn ptrI32(addr: u64) [*]i32 {
            return @ptrFromInt(addr);
        }

        fn runPrep(c: Config, args: *const Args) void {
            const p = ptrU16(args.u64s[0]);
            const pos0 = ptrI32(args.u64s[1])[0];
            const qw = ptrF32(args.u64s[2]);
            const kw = ptrF32(args.u64s[3]);
            const iw = ptrF32(args.u64s[4]);
            const inv = ptrF32(args.u64s[5]);
            const q_out = ptrU16(args.u64s[6]);
            const kc = ptrU16(args.u64s[7]);
            const vc = ptrU16(args.u64s[8]);
            const iq = ptrU16(args.u64s[9]);
            const ikc = ptrU16(args.u64s[10]);
            const eps = args.f32s[0];
            const pw: usize = @intCast(args.i32s[0]);
            const nq: usize = @intCast(args.i32s[1]);
            const nkv: usize = @intCast(args.i32s[2]);
            const ni: usize = @intCast(args.i32s[3]);
            const ihd: usize = @intCast(args.i32s[4]);
            const half: usize = @intCast(args.i32s[5]);
            const hd: usize = 256;
            for (0..c.grid.x) |r| {
                const pos: usize = @intCast(pos0 + @as(i32, @intCast(r)));
                const row = r * pw;
                for (0..c.grid.y) |head| {
                    if (head >= nq + nkv + ni) {
                        const ik_col = nq * 2 * hd + 2 * nkv * hd + ni * ihd;
                        @memcpy(ikc[pos * ihd ..][0..ihd], p[row + ik_col ..][0..ihd]);
                        continue;
                    }
                    const is_idx = head >= nq + nkv;
                    const width = if (is_idx) ihd else hd;
                    const src = row + if (head < nq) head * 2 * hd else if (head < nq + nkv) nq * 2 * hd + (head - nq) * hd else nq * 2 * hd + 2 * nkv * hd + (head - nq - nkv) * ihd;
                    const w = if (head < nq) qw else if (head < nq + nkv) kw else iw;
                    var ss: f32 = 0;
                    for (0..width) |d| {
                        const x = bfToF32(p[src + d]);
                        ss += x * x;
                    }
                    const rinv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(width)) + eps);
                    for (0..width) |d| {
                        const part = if (d < half) d + half else if (d < 2 * half) d - half else d;
                        const xn = rbf(bfToF32(p[src + d]) * rinv * w[d]);
                        const xpn = rbf(bfToF32(p[src + part]) * rinv * w[part]);
                        const out = f32ToBf(ropeVal(xn, xpn, d, half, @intCast(pos), inv[0..half]));
                        if (head < nq) {
                            q_out[(r * nq + head) * hd + d] = out;
                        } else if (!is_idx) {
                            const slot = (pos * nkv + head - nq) * hd;
                            kc[slot + d] = out;
                            vc[slot + d] = p[row + nq * 2 * hd + nkv * hd + (head - nq) * hd + d];
                        } else {
                            iq[(r * ni + head - nq - nkv) * ihd + d] = out;
                        }
                    }
                }
            }
        }

        fn runPool(c: Config, args: *const Args, media: bool, delta_fault: c_int, tail_shift: usize) void {
            const ikc = ptrU16(args.u64s[0]);
            const pooled = ptrU16(args.u64s[1]);
            const p0 = ptrI32(args.u64s[2])[0];
            const w = ptrF32(args.u64s[3]);
            const inv = ptrF32(args.u64s[4]);
            const eps = args.f32s[0];
            const rows = args.i32s[0];
            const di: usize = @intCast(args.i32s[1]);
            const half: usize = @intCast(args.i32s[2]);
            const ratio: usize = @intCast(args.i32s[3]);
            const rope3 = if (media) args.u64s[5] else 0;
            const n_media = if (media) args.i32s[4] else 0;
            const delta = if (media) args.i32s[5] + delta_fault else 0;
            var xs: [128]f32 = undefined;
            for (0..c.grid.x) |bx| {
                const b: i32 = @divTrunc(p0, @as(i32, @intCast(ratio))) + @as(i32, @intCast(bx));
                if (@as(i32, @intCast(ratio)) * b + @as(i32, @intCast(ratio)) > p0 + rows) continue;
                const first: usize = @intCast(@as(i32, @intCast(ratio)) * b);
                var ss: f32 = 0;
                for (0..di) |d| {
                    var acc = bfToF32(ikc[(first + tail_shift) * di + d]);
                    for (1..ratio) |k| acc += bfToF32(ikc[(first + k) * di + d]);
                    const x = rbf(acc / @as(f32, @floatFromInt(ratio)));
                    xs[d] = x;
                    ss += x * x;
                }
                const rinv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(di)) + eps);
                const raw_pos: i32 = @as(i32, @intCast(ratio)) * b;
                const rope_pos: i32 = if (rope3 == 0) raw_pos else blk: {
                    std.debug.assert(raw_pos >= n_media);
                    break :blk raw_pos + delta;
                };
                const dst_b: usize = @intCast(b);
                for (0..di) |d| {
                    const part = if (d < half) d + half else if (d < 2 * half) d - half else d;
                    const xn = rbf(xs[d] * rinv * w[d]);
                    const xpn = rbf(xs[part] * rinv * w[part]);
                    pooled[dst_b * di + d] = f32ToBf(ropeVal(xn, xpn, d, half, rope_pos, inv[0..half]));
                }
            }
        }

        fn runScores(d: *Driver, c: Config, args: *const Args) void {
            const iq = ptrU16(args.u64s[0]);
            const pooled = ptrU16(args.u64s[1]);
            const p0 = ptrI32(args.u64s[2])[0];
            const sc = ptrF32(args.u64s[3]);
            const nb: usize = @intCast(args.i32s[0]);
            const hi: usize = @intCast(args.i32s[1]);
            const ratio: usize = @intCast(args.i32s[2]);
            const top: usize = @intCast(args.i32s[3]);
            const di: usize = 128;
            const scale = @sqrt(@as(f32, @floatFromInt(di)));
            for (0..c.grid.x) |r| {
                const complete: usize = @intCast(@divTrunc(p0 + @as(i32, @intCast(r)) + 1, @as(i32, @intCast(ratio))));
                if (complete <= top) continue;
                for (0..complete) |b| {
                    var total: f32 = 0;
                    for (0..hi) |h| {
                        var dot: f32 = 0;
                        for (0..di) |k| dot += bfToF32(pooled[b * di + k]) * bfToF32(iq[(r * hi + h) * di + k]);
                        total += @max(dot, 0.0);
                    }
                    sc[r * nb + b] = total / scale;
                }
            }
            d.last_scores = sc[0 .. c.grid.x * nb];
        }

        fn runSelect(d: *Driver, c: Config, args: *const Args) void {
            const sc = ptrF32(args.u64s[0]);
            const p0 = ptrI32(args.u64s[1])[0];
            const ids = ptrI32(args.u64s[2]);
            const nkr = ptrI32(args.u64s[3]);
            const spr = ptrI32(args.u64s[4]);
            const nb: usize = @intCast(args.i32s[0]);
            const idw: usize = @intCast(args.i32s[1]);
            const top: usize = @intCast(args.i32s[2]);
            const ratio: usize = @intCast(args.i32s[3]);
            var order: [256]usize = undefined;
            for (0..c.grid.x) |r| {
                const end: usize = @intCast(p0 + @as(i32, @intCast(r)) + 1);
                const complete = end / ratio;
                if (complete <= top) {
                    spr[r] = 0;
                    nkr[r] = @intCast(end);
                    continue;
                }
                spr[r] = 1;
                for (0..complete) |b| order[b] = b;
                const row_sc = sc[r * nb ..][0..complete];
                std.mem.sort(usize, order[0..complete], row_sc, struct {
                    fn less(vals: []const f32, lhs: usize, rhs: usize) bool {
                        return vals[lhs] > vals[rhs] or (vals[lhs] == vals[rhs] and lhs < rhs);
                    }
                }.less);
                std.mem.sort(usize, order[0..top], {}, std.sort.asc(usize));
                var out_i: usize = 0;
                for (order[0..top]) |b| for (0..ratio) |j| {
                    ids[r * idw + out_i] = @intCast(b * ratio + j);
                    out_i += 1;
                };
                for (complete * ratio..end) |pos| {
                    ids[r * idw + out_i] = @intCast(pos);
                    out_i += 1;
                }
                nkr[r] = @intCast(out_i);
            }
            d.last_ids = ids[0 .. c.grid.x * idw];
            d.last_nkr = nkr[0..c.grid.x];
            d.last_spr = spr[0..c.grid.x];
        }

        pub fn launch(f: Function, c: Config, s: Stream, args: *Args) !void {
            const d: *Driver = @constCast(s.d);
            switch (f.kind) {
                .prep => {
                    d.prep_grid_y = c.grid.y;
                    runPrep(c, args);
                },
                .pool => {
                    d.pool_calls += 1;
                    runPool(c, args, false, 0, 0);
                },
                .pool_media => {
                    d.pool_media_calls += 1;
                    d.pool_media_grid_x = c.grid.x;
                    d.pool_media_n = args.i32s[4];
                    d.pool_media_delta = args.i32s[5];
                    d.pool_media_rope3 = args.u64s[5];
                    runPool(c, args, true, d.inject_delta_offset, d.inject_tail_shift);
                },
                .scores => {
                    d.score_calls += 1;
                    runScores(d, c, args);
                },
                .select => {
                    d.select_calls += 1;
                    runSelect(d, c, args);
                },
                .copy_cols => {
                    d.copy_cols_calls += 1;
                    const src = ptrU16(args.u64s[0]);
                    const sp: usize = @intCast(args.u64s[1]);
                    const dst = ptrU16(args.u64s[2]);
                    const dp: usize = @intCast(args.u64s[3]);
                    const w: usize = @intCast(args.i32s[0]);
                    for (0..c.grid.y) |r| @memcpy(dst[r * dp ..][0..w], src[r * sp ..][0..w]);
                },
                .chunks, .merge, .gate, .pointwise => {},
            }
        }
    };
};

pub const Rig = struct {
    pub const G = cuda_gpu.Gpu(SimCuda);
    pub const B = G.Storage;
    pub const State = state_mod.State(B);
    pub const Snap = snap_mod.Snapshot(B);
    pub const Arena = arena_mod.Arena(B);
    pub const Model = model_mod.Model(B);

    drv: SimCuda.Driver = .{},
    ctx: SimCuda.Context = undefined,
    storage: B = undefined,
    gpu: G = undefined,
    scratch: Arena = undefined,
    weights: Model.Indexed = undefined,
    proj: SimCuda.DeviceBuffer = undefined,
    out: SimCuda.DeviceBuffer = undefined,
    pw: usize = 0,
    max_rows: usize = 0,

    pub fn init(r: *Rig, c: *const cfg.Config, capacity: usize, max_rows: usize) !void {
        r.ctx = .{ .d = &r.drv };
        r.storage = .{ .driver = &r.drv, .context = &r.ctx, .stream = .{ .d = &r.drv } };
        var p: cfg.Problem = .{};
        const img: [8]u8 align(8) = @splat(1);
        r.gpu = try G.load(a, &r.storage, c, &p, .{ .projection = &img, .hc_scalar = &img, .hc = &img, .gdn = &img, .attention = &img, .batch = &img, .ple = &img }, .hf);
        errdefer r.gpu.deinitDrained();
        const g = try qsa.Geometry.of(c, &p);
        r.pw = g.projectionWidth();
        r.max_rows = max_rows;
        const sc_bytes = try admission.scratchBytes(c, g, .cuda, .{ .rows = max_rows, .call_rows = max_rows, .logit_rows = 1, .streams = 1, .capacity = capacity });
        r.scratch = try Arena.open(&r.storage, sc_bytes, sc_bytes);
        errdefer r.storage.release(r.scratch.buffer);
        var rng = std.Random.DefaultPrng.init(0x6567);
        const qn = try makeF32(&r.storage, 256, &rng);
        errdefer r.storage.release(qn);
        const kn = try makeF32(&r.storage, 256, &rng);
        errdefer r.storage.release(kn);
        const iqn = try makeF32(&r.storage, c.index_dim, &rng);
        errdefer r.storage.release(iqn);
        const ikn = try makeF32(&r.storage, c.index_dim, &rng);
        errdefer r.storage.release(ikn);
        r.weights = .{
            .q = undefined,
            .k = undefined,
            .v = undefined,
            .index = undefined,
            .out = undefined,
            .qn = .{ .buffer = qn, .centered = false, .prepared = true },
            .kn = .{ .buffer = kn, .centered = false, .prepared = true },
            .iqn = .{ .buffer = iqn, .centered = false, .prepared = true },
            .ikn = .{ .buffer = ikn, .centered = false, .prepared = true },
        };
        r.proj = try r.storage.allocate(max_rows * r.pw * 2);
        errdefer r.storage.release(r.proj);
        r.out = try r.storage.allocate(max_rows * c.heads * c.head_dim * 2);
    }

    fn makeF32(b: *B, n: usize, rng: *std.Random.DefaultPrng) !SimCuda.DeviceBuffer {
        const vals = try a.alloc(f32, n);
        defer a.free(vals);
        for (vals) |*v| v.* = 0.5 + rng.random().float(f32);
        return b.upload(std.mem.sliceAsBytes(vals));
    }

    pub fn deinit(r: *Rig) void {
        r.storage.release(r.out);
        r.storage.release(r.proj);
        r.storage.release(r.weights.ikn.buffer);
        r.storage.release(r.weights.iqn.buffer);
        r.storage.release(r.weights.kn.buffer);
        r.storage.release(r.weights.qn.buffer);
        r.storage.release(r.scratch.buffer);
        r.gpu.deinitDrained();
    }

    pub fn step(r: *Rig, st: *State, all_proj: []const u16, start_tok: usize, rows: usize, last_only: bool) !void {
        try st.beginMode(rows, last_only);
        const bytes = rows * r.pw * 2;
        @memcpy(r.proj.backing.?[0..bytes], std.mem.sliceAsBytes(all_proj[start_tok * r.pw ..][0 .. rows * r.pw]));
        const x: Arena.Tensor = .{ .buffer = r.proj, .offset = 0, .rows = rows, .width = r.pw, .kind = .bf16 };
        const y: Arena.Tensor = .{ .buffer = r.out, .offset = 0, .rows = rows, .width = st.c.heads * st.c.head_dim, .kind = .bf16 };
        try r.gpu.indexed(&r.scratch, r.weights, st, 1, x, y);
        try st.captured(0);
        try st.captured(1);
        var toks: [64]u32 = undefined;
        for (0..rows) |i| toks[i] = @intCast((start_tok + i) % st.c.vocab);
        try st.advanced(toks[0..rows]);
    }
};
