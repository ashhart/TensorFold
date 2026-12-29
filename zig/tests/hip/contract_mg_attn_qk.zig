//! Fused QK+KV decode/verify (8w & 16w) and merge128 +Inf/-0.0 edge parity contracts for Muse Glimmer attention.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_mg_attn_ref.zig");
const mg_ref = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mg = hip.mg_attention;

pub const QkPath = enum { decode, verify_8w, verify_16w };
pub const QkPlant = struct { symbol: [:0]const u8, gate: g.Gate };
pub const QkCase = struct { name: []const u8, path: QkPath, window: u32, rope: bool, gated: bool, plant: ?QkPlant = null };

pub const qk_cases = [_]QkCase{
    .{ .name = "hip mg_attn decode_qk then merge128 (full, NoPE, gate)", .path = .decode, .window = 0, .rope = false, .gated = true },
    .{ .name = "hip mg_attn decode_qk then merge128 (window 2048, RoPE)", .path = .decode, .window = 2048, .rope = true, .gated = false },
    .{ .name = "hip mg_attn verify_qk 8w then merge128 (window 2048, RoPE, gate)", .path = .verify_8w, .window = 2048, .rope = true, .gated = true },
    .{ .name = "hip mg_attn verify_qk 16w then merge128 (full, NoPE, gate)", .path = .verify_16w, .window = 0, .rope = false, .gated = true },
    .{ .name = "hip mg_attn verify_qk 16w then merge128 (window 2048, RoPE)", .path = .verify_16w, .window = 2048, .rope = true, .gated = false },
    .{ .name = "control: mg_attn decode_qk keeps masked keys' V", .path = .decode, .window = 2048, .rope = true, .gated = false, .plant = .{ .symbol = "tf_ctl_mg_decode_qk_keep_masked_v", .gate = .nonfinite } },
    .{ .name = "control: mg_attn decode_qk drops each row's last tile", .path = .decode, .window = 0, .rope = false, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_decode_qk_drop_last_tile", .gate = .shapes } },
    .{ .name = "control: mg_attn verify_qk 8w drops each row's last tile", .path = .verify_8w, .window = 2048, .rope = true, .gated = false, .plant = .{ .symbol = "tf_ctl_mg_verify_qk_8w_drop_last_tile", .gate = .shapes } },
    .{ .name = "control: mg_attn verify_qk 16w drops each row's last tile", .path = .verify_16w, .window = 0, .rope = false, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_verify_qk_drop_last_tile", .gate = .shapes } },
};

// Distinct sequences for decode_qk (n == 1 per sequence), <=8 rows & <=2 supers for verify_8w, and 16w groups.
const decode_qk_full = [_]c.Shape{
    .{ .rows = 1, .n = 1, .k = 200 },
    .{ .rows = 4, .n = 1, .k = 1500 },
    .{ .rows = 3, .n = 1, .k = 65545 },
};
const decode_qk_win = [_]c.Shape{
    .{ .rows = 1, .n = 1, .k = 300 },
    .{ .rows = 5, .n = 1, .k = 2300 },
    .{ .rows = 3, .n = 1, .k = 5000 },
};
const verify_8w_shapes = [_]c.Shape{
    .{ .rows = 4, .n = 4, .k = 200 },
    .{ .rows = 6, .n = 6, .k = 400 },
    .{ .rows = 12, .n = 6, .k = 480 },
};
const verify_16w_full = [_]c.Shape{
    .{ .rows = 16, .n = 16, .k = 1300 },
    .{ .rows = 13, .n = 13, .k = 65545 },
};
const verify_16w_win = [_]c.Shape{
    .{ .rows = 16, .n = 16, .k = 2100 },
    .{ .rows = 32, .n = 16, .k = 5000 },
};

fn qkServed(case: QkCase) []const c.Shape {
    return switch (case.path) {
        .decode => if (case.window == 0) &decode_qk_full else &decode_qk_win,
        .verify_8w => &verify_8w_shapes,
        .verify_16w => if (case.window == 0) &verify_16w_full else &verify_16w_win,
    };
}

fn qkDepth(s: c.Shape) usize {
    return 32 + 5 * ((s.k + s.rows) / mg.page + 2);
}

fn qkSpec(case: QkCase) c.Spec {
    return .{
        .name = case.name,
        .accum = .f32,
        .depth = qkDepth,
        .ops = 12,
        .out = .bf16,
        .replaces = if (case.path != .decode) "sequential tf_mg_attn_decode_bf16_qk then tf_mg_attn_merge128" else null,
        .served = qkServed(case),
    };
}

fn normRopeHead(raw: []const u16, pos: i32, inv: ?*const [64]f32, scale: f64, out: []u16) void {
    var x: [mg.d]f64 = undefined;
    var sq: f64 = 0;
    for (&x, raw) |*dst, b| {
        dst.* = c.fromBf16(b);
        sq += dst.* * dst.*;
    }
    const inv_rms = 1.0 / @sqrt(sq / mg.d + mg_ref.rms_eps);
    var y: [mg.d]f64 = undefined;
    for (&y, x) |*dst, v| dst.* = v * inv_rms * scale;
    if (inv) |iv| {
        for (0..64) |t| {
            const ang: f32 = @as(f32, @floatFromInt(pos)) * iv[t];
            const co: f64 = @cos(@as(f64, ang));
            const si: f64 = @sin(@as(f64, ang));
            const lo = y[t] * co - y[t + 64] * si;
            const hi = y[t + 64] * co + y[t] * si;
            out[t] = c.toBf16(@floatCast(lo));
            out[t + 64] = c.toBf16(@floatCast(hi));
        }
    } else {
        for (out, y) |*dst, v| dst.* = c.toBf16(@floatCast(v));
    }
}

/// Fused QK norm + RoPE + KV write + attention + merge128; verifies attention output and written KV slots.
pub const AttnQk = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    case: QkCase,
    planted: ?hip.Function = null,
    arena: std.heap.ArenaAllocator,
    f: ref.Fixture = undefined,
    allow: []f64 = &.{},
    inv_host: [64]f32 = undefined,
    kpool0: u64 = 0,
    vpool0: u64 = 0,
    pool_bytes: usize = 0,
    pool: mg.Pool = undefined,
    rows: mg.Rows = undefined,
    qk: mg.QkParams = undefined,
    to: mg.Merge = undefined,
    groups: u64 = 0,
    group_count: u32 = 0,
    supers: u32 = 0,
    max_group: u32 = mg.group_rows,
    base_out: u64 = 0,
    base_kpool: u64 = 0,
    base_vpool: u64 = 0,
    v_raw: []u16 = &.{},

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, case: QkCase) AttnQk {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .case = case, .arena = .init(a), .inv_host = mg_ref.inverse() };
    }

    pub fn deinit(self: *AttnQk) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *AttnQk) g.Kernel {
        return .{ .spec = qkSpec(self.case), .ctx = self, .vt = &vt, .control = if (self.case.plant) |p| p.gate else null };
    }

    const vt = g.hooks(AttnQk);

    fn input(self: *AttnQk, data: anytype) !u64 {
        return self.rig.input(std.mem.sliceAsBytes(data));
    }

    pub fn prepare(self: *AttnQk, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 65535) return false;
        if (shape.n == 0 or shape.n > mg.group_rows or shape.k + 1 < 37 * ((shape.rows - 1) / shape.n) + shape.n) return false;
        if (self.case.path == .decode and shape.n != 1) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const meta = try ref.decodeRows(a, shape.rows, shape.n, shape.k);
        self.f = try ref.build(a, meta, self.case.window, self.case.gated, fill, seed);
        const f = &self.f;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x514b);
        const rng = prng.random();
        const q_raw = try a.alloc(u16, meta.len * mg.q_width);
        const k_raw = try a.alloc(u16, meta.len * mg.kv_width);
        const v_raw = try a.alloc(u16, meta.len * mg.kv_width);
        for (q_raw) |*x| x.* = if (fill == .stress) 0 else c.toBf16(@floatCast(rng.floatNorm(f64)));
        for (k_raw) |*x| x.* = if (fill == .stress) 0 else c.toBf16(@floatCast(rng.floatNorm(f64)));
        // V for new rows copies Fixture's values so stress & nonfinite expectations stay aligned.
        for (meta, 0..) |m, r| {
            const s: usize = @intCast(m.seq);
            const p: usize = @intCast(m.pos);
            for (0..mg.kv_heads) |h| {
                const src_at = ((p - f.first[s]) * mg.kv_heads + h) * mg.d;
                @memcpy(v_raw[(r * mg.kv_heads + h) * mg.d ..][0..mg.d], f.v[s][src_at..][0..mg.d]);
            }
        }
        self.v_raw = v_raw;
        const inv_ptr: ?*const [64]f32 = if (self.case.rope) &self.inv_host else null;
        // Overwrite Fixture's q and new-row k with f64-normalized (+ RoPE) BF16 values, and poison pool slots.
        for (meta, 0..) |m, r| {
            const s: usize = @intCast(m.seq);
            const p: usize = @intCast(m.pos);
            const pg = f.pageOf(s, p);
            for (0..mg.heads) |h| {
                const at = r * mg.q_width + h * mg.d;
                normRopeHead(q_raw[at..][0..mg.d], m.pos, inv_ptr, mg_ref.qk_scale, f.q[at..][0..mg.d]);
            }
            for (0..mg.kv_heads) |h| {
                const kat = (r * mg.kv_heads + h) * mg.d;
                const dst_at = ((p - f.first[s]) * mg.kv_heads + h) * mg.d;
                normRopeHead(k_raw[kat..][0..mg.d], m.pos, inv_ptr, 1.0, f.k[s][dst_at..][0..mg.d]);
                const base = (h * f.count + pg) * mg.page_elems;
                for (0..mg.d) |e| {
                    f.kpool[base + mg.kAt(p % mg.page, e)] = 0x7fc0;
                    f.vpool[base + mg.vAt(p % mg.page, e)] = 0x7fc0;
                }
            }
        }
        self.allow = try a.alloc(f64, self.count());
        self.pool_bytes = f.kpool.len * 2;
        self.kpool0 = try self.input(f.kpool);
        self.vpool0 = try self.input(f.vpool);
        self.pool = .{ .k = try self.rig.scratch(self.pool_bytes), .v = try self.rig.scratch(self.pool_bytes), .count = f.count, .wrap = f.wrap };
        const q = try self.input(q_raw);
        const gate = if (f.gate.len > 0) try self.input(f.gate) else 0;
        const tables = try self.input(f.tables);
        const out_bytes = meta.len * mg.q_width * 2;
        const out = try self.rig.output(out_bytes);
        self.to = .{ .gate = gate, .out = out };
        const chunks = mg.maxChunks(meta, self.case.window);
        self.rows = .{
            .q = q,
            .meta = try self.input(meta),
            .tables = tables,
            .table_ld = f.table_ld,
            .rows = @intCast(meta.len),
            .window = self.case.window,
            .max_chunks = chunks,
            .part_o = try self.rig.scratch(mg.partOBytes(meta.len, chunks)),
            .part_ml = try self.rig.scratch(mg.partMlBytes(meta.len, chunks)),
        };
        self.qk = .{
            .k = try self.input(k_raw),
            .v = try self.input(v_raw),
            .inv = if (self.case.rope) try self.input(&self.inv_host) else 0,
            .qk_scale = mg_ref.qk_scale,
            .eps = mg_ref.rms_eps,
        };
        if (self.case.path != .decode) {
            const groups = try a.alloc(mg.Group, meta.len);
            self.group_count = @intCast(try mg.buildGroups(meta, groups));
            self.groups = try self.input(groups[0..self.group_count]);
            self.supers = mg.verifySupersForGroups(meta, groups[0..self.group_count], self.case.window);
            self.max_group = mg.maxGroupRows(groups[0..self.group_count]);
            if (self.case.path == .verify_8w and (self.max_group > 8 or self.supers > 2)) return false;
            self.base_out = try self.rig.scratch(out_bytes);
            self.base_kpool = try self.rig.scratch(self.pool_bytes);
            self.base_vpool = try self.rig.scratch(self.pool_bytes);
        }
        return true;
    }

    fn resetPools(self: *const AttnQk, kp: u64, vp: u64) !void {
        const kb: hip.DeviceBuffer = .{ .r = self.rig.r, .ptr = @ptrFromInt(kp), .len = self.pool_bytes };
        const vb: hip.DeviceBuffer = .{ .r = self.rig.r, .ptr = @ptrFromInt(vp), .len = self.pool_bytes };
        try kb.copyFromAsync(0, self.kpool0, self.pool_bytes, self.rig.s);
        try vb.copyFromAsync(0, self.vpool0, self.pool_bytes, self.rig.s);
    }

    pub fn run(self: *AttnQk) !void {
        const st = self.rig.s.handle;
        try self.resetPools(self.pool.k, self.pool.v);
        if (self.case.path == .decode) {
            if (self.planted) |f|
                try mg.decodeQkWith(self.l, f, self.pool, self.rows, self.qk, ref.scale, st)
            else
                try mg.decodeQk(self.l, self.pool, self.rows, self.qk, ref.scale, st);
        } else if (self.planted) |f| {
            const blk: u32 = if (self.case.path == .verify_8w) 256 else 512;
            try mg.verifyQkWith(self.l, f, blk, self.pool, self.rows, self.qk, self.groups, self.group_count, self.supers, ref.scale, st);
        } else {
            try mg.verifyForQk(self.l, self.pool, self.rows, self.qk, self.groups, self.group_count, self.supers, self.max_group, ref.scale, st);
        }
        try mg.mergeFast(self.l, self.rows, self.to, st);
        try self.rig.s.synchronize();
        // Verify V was written verbatim into every new row's fragment-order slot (non-planted runs).
        if (self.planted == null) {
            const vgot = std.mem.bytesAsSlice(u16, try self.rig.bytes(self.pool.v, self.pool_bytes));
            for (self.f.meta, 0..) |m, r| {
                const pg = self.f.pageOf(@intCast(m.seq), @intCast(m.pos));
                const slot: usize = @as(usize, @intCast(m.pos)) & 63;
                for (0..mg.kv_heads) |h| {
                    const base = (h * self.f.count + pg) * mg.page_elems;
                    for (0..mg.d) |e| {
                        const want_v = self.v_raw[(r * mg.kv_heads + h) * mg.d + e];
                        if (vgot[base + mg.vAt(slot, e)] != want_v) return error.QkAttentionValueMismatch;
                    }
                }
            }
        }
    }

    /// Verify baseline: sequential 1-row decodeQk calls in position order into fresh pools, then mergeFast.
    pub fn replaced(self: *AttnQk) ![]const u8 {
        const st = self.rig.s.handle;
        const base_pool: mg.Pool = .{ .k = self.base_kpool, .v = self.base_vpool, .count = self.pool.count, .wrap = self.pool.wrap };
        try self.resetPools(base_pool.k, base_pool.v);
        const o_stride = mg.partOBytes(1, self.rows.max_chunks);
        const ml_stride = mg.partMlBytes(1, self.rows.max_chunks);
        for (0..self.rows.rows) |r| {
            const one: mg.Rows = .{
                .q = self.rows.q + r * mg.q_width * 2,
                .meta = self.rows.meta + r * @sizeOf(mg.RowMeta),
                .tables = self.rows.tables,
                .table_ld = self.rows.table_ld,
                .rows = 1,
                .window = self.rows.window,
                .max_chunks = self.rows.max_chunks,
                .part_o = self.rows.part_o + r * o_stride,
                .part_ml = self.rows.part_ml + r * ml_stride,
            };
            const qk1: mg.QkParams = .{
                .k = self.qk.k + r * mg.kv_width * 2,
                .v = self.qk.v + r * mg.kv_width * 2,
                .inv = self.qk.inv,
                .qk_scale = self.qk.qk_scale,
                .eps = self.qk.eps,
            };
            try mg.decodeQk(self.l, base_pool, one, qk1, ref.scale, st);
        }
        var to = self.to;
        to.out = self.base_out;
        try mg.mergeFast(self.l, self.rows, to, st);
        return self.rig.bytes(self.base_out, self.count() * 2);
    }

    pub fn count(self: *AttnQk) usize {
        return self.f.meta.len * mg.q_width;
    }

    pub fn reference(self: *AttnQk, want: []f64, mag: []f64) !void {
        try ref.reference(self.rig.a, &self.f, want, mag, self.allow);
    }

    pub fn bounds(self: *AttnQk, want: []const f64, _: []const f64, allow: []f64) !void {
        if (self.f.fill == .stress) {
            for (want, allow) |w, *x| x.* = c.boundExact(qkSpec(self.case), w);
        } else @memcpy(allow, self.allow);
    }

    pub fn simulate(self: *AttnQk, acc: c.Accum, order: g.Order, out: []f64) !void {
        try ref.simulate(self.rig.a, &self.f, acc, order, out);
    }
};

pub const MergeCase = struct { name: []const u8, gated: bool, plant: ?[:0]const u8 = null };

pub const merge_cases = [_]MergeCase{
    .{ .name = "hip mg_attn merge128 vs merge (edge +Inf/-0.0, ungated)", .gated = false },
    .{ .name = "hip mg_attn merge128 vs merge (edge +Inf/-0.0, gated)", .gated = true },
    .{ .name = "control: mg_attn merge128 drops each row's last chunk", .gated = false, .plant = "tf_ctl_mg_merge128_drop_last" },
};

const merge_shapes = [_]c.Shape{
    .{ .rows = 8, .n = 32, .k = 100 }, // n = 1 chunk: exercises fast path +Inf / -0.0 / -Inf / NaN edges
    .{ .rows = 8, .n = 32, .k = 700 }, // n = 3 chunks
    .{ .rows = 16, .n = 32, .k = 1280 }, // n = 6 chunks
};

fn mergeDepth(_: c.Shape) usize {
    return 0;
}

/// Direct bit-exact parity of merge128 against merge on n == 1 (+Inf, -Inf, NaN, -0.0) and multi-chunk partials.
pub const MergeEdge = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    case: MergeCase,
    planted: ?hip.Function = null,
    arena: std.heap.ArenaAllocator,
    rows: mg.Rows = undefined,
    to: mg.Merge = undefined,
    base: u64 = 0,
    want: []const u8 = &.{},

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, case: MergeCase) MergeEdge {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .case = case, .arena = .init(a) };
    }

    pub fn deinit(self: *MergeEdge) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *MergeEdge) g.Kernel {
        const s: c.Spec = .{
            .name = self.case.name,
            .accum = .none,
            .depth = mergeDepth,
            .out = .raw,
            .replaces = "tf_mg_attn_merge",
            .nan = .{ .stated = "bit-identical to tf_mg_attn_merge on +Inf, -Inf, NaN, -0.0 and finite partials" },
            .served = &merge_shapes,
        };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.case.plant != null) .shapes else null };
    }

    const vt = g.hooks(MergeEdge);

    pub fn prepare(self: *MergeEdge, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 65535 or shape.n != mg.heads) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const meta = try a.alloc(mg.RowMeta, shape.rows);
        for (meta) |*m| m.* = .{ .pos = @intCast(shape.k), .seq = 0 };
        const chunks = mg.maxChunks(meta, 0);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x6d31);
        const rng = prng.random();
        const po = try a.alloc(f32, shape.rows * mg.heads * chunks * mg.d);
        const pml = try a.alloc(f32, shape.rows * mg.heads * chunks * 2);
        for (po) |*x| x.* = @floatCast(rng.floatNorm(f64));
        for (0..shape.rows * mg.heads * chunks) |slot| {
            pml[slot * 2] = @floatCast(rng.floatNorm(f64) * 4.0);
            pml[slot * 2 + 1] = @floatCast(0.25 + rng.float(f64) * 4.0);
        }
        // Plant B6 edge cases on n == 1 (every fill) and nonfinite multi-chunk cases.
        if (chunks == 1 or fill == .nonfinite) {
            const n_cases = @min(shape.rows, 6);
            for (0..n_cases) |r| {
                const slot = (r * mg.heads + 0) * chunks;
                switch (r) {
                    0 => { // +Inf max: merge produces exp2(+Inf - +Inf) = NaN
                        pml[slot * 2] = std.math.inf(f32);
                        pml[slot * 2 + 1] = 1.0;
                        @memset(po[slot * mg.d ..][0..mg.d], 1.5);
                    },
                    1 => { // -0.0 numerator with finite max & positive l: merge normalizes to +0.0
                        pml[slot * 2] = 0.0;
                        pml[slot * 2 + 1] = 1.0;
                        @memset(po[slot * mg.d ..][0..mg.d], -0.0);
                    },
                    2 => { // -Inf max
                        pml[slot * 2] = -std.math.inf(f32);
                        pml[slot * 2 + 1] = 0.0;
                        @memset(po[slot * mg.d ..][0..mg.d], 0.0);
                    },
                    3 => { // NaN max
                        pml[slot * 2] = std.math.nan(f32);
                        pml[slot * 2 + 1] = 1.0;
                    },
                    4 => { // -0.0 denominator with positive numerator -> +Inf (same sign as merge)
                        pml[slot * 2] = 0.0;
                        pml[slot * 2 + 1] = -0.0;
                        @memset(po[slot * mg.d ..][0..mg.d], 1.0);
                    },
                    else => { // -0.0 / -0.0 -> NaN
                        pml[slot * 2] = 0.0;
                        pml[slot * 2 + 1] = -0.0;
                        @memset(po[slot * mg.d ..][0..mg.d], -0.0);
                    },
                }
            }
        }
        var gate: u64 = 0;
        if (self.case.gated) {
            const gbuf = try a.alloc(u16, shape.rows * mg.q_width);
            for (gbuf) |*x| x.* = c.toBf16(@floatCast(rng.floatNorm(f64)));
            gate = try self.rig.input(std.mem.sliceAsBytes(gbuf));
        }
        const out_bytes = shape.rows * mg.q_width * 2;
        self.rows = .{
            .q = 0,
            .meta = try self.rig.input(std.mem.sliceAsBytes(meta)),
            .tables = 0,
            .table_ld = 1,
            .rows = @intCast(shape.rows),
            .window = 0,
            .max_chunks = chunks,
            .part_o = try self.rig.input(std.mem.sliceAsBytes(po)),
            .part_ml = try self.rig.input(std.mem.sliceAsBytes(pml)),
        };
        self.to = .{ .gate = gate, .out = try self.rig.output(out_bytes) };
        self.base = try self.rig.scratch(out_bytes);
        // Compute reference merge output once for bit-exact check.
        var to_base = self.to;
        to_base.out = self.base;
        try mg.mergeWith(self.l, self.l.mg_attention.merge, self.rows, to_base, self.rig.s.handle);
        self.want = try a.dupe(u8, try self.rig.bytes(self.base, out_bytes));
        return true;
    }

    pub fn run(self: *MergeEdge) !void {
        const st = self.rig.s.handle;
        try mg.mergeWithBlock32(self.l, self.planted orelse self.l.mg_attention.merge128, self.rows, self.to, st);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *MergeEdge) ![]const u8 {
        return self.want;
    }

    pub fn count(self: *MergeEdge) usize {
        return self.want.len;
    }

    pub fn reference(_: *MergeEdge, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *MergeEdge, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, self.want)) return "merge128 bytes differ from tf_mg_attn_merge";
        return null;
    }
};
