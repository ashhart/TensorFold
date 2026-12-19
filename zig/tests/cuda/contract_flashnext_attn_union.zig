//! Whole-operation contract for opt-in UQ=4 union sparse prompt attention fn_attn_fused_g8_union4[_paged].
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const attn = @import("contract_attn.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Heads = flash.Heads;

pub const hd: usize = 256;
pub const qh: usize = 16;
pub const hk: usize = 2;
pub const group: usize = qh / hk;
pub const idw: usize = 2052;
pub const ptok: usize = 48;
pub const scale: f64 = 0.0625;
pub const heads_g8: Heads = .{ .nk = 16, .nv = 32, .q = qh, .kv = hk };
pub const proj_w: usize = heads_g8.projN();
pub const xs_groups: usize = hd / 32;

pub const Mode = enum { plain, paged, plain_gated, paged_gated, default_off_plain, default_off_paged };
pub const Fault = enum { none, drop_last_block, wrong_page, corrupt_gate, force_union4 };

pub const Entry = struct { mode: Mode, fault: Fault = .none };
pub const entries = [_]Entry{
    .{ .mode = .default_off_plain },
    .{ .mode = .default_off_paged },
    .{ .mode = .default_off_plain, .fault = .force_union4 },
    .{ .mode = .plain },
    .{ .mode = .paged },
    .{ .mode = .plain_gated },
    .{ .mode = .paged_gated },
    .{ .mode = .plain, .fault = .drop_last_block },
    .{ .mode = .paged, .fault = .wrong_page },
    .{ .mode = .plain_gated, .fault = .corrupt_gate },
};

const served = [_]c.Shape{
    .{ .rows = 1, .n = qh, .k = 64 },
    .{ .rows = 4, .n = qh, .k = 128 },
    .{ .rows = 13, .n = qh, .k = 260 },
    .{ .rows = 17, .n = qh, .k = 516 },
};

fn keyChain(s: c.Shape) usize {
    return s.k + 32 + 4;
}

pub fn spec(entry: Entry) c.Spec {
    const def_off = entry.mode == .default_off_plain or entry.mode == .default_off_paged;
    const gated = def_off or entry.mode == .plain_gated or entry.mode == .paged_gated;
    return .{
        .name = switch (entry.fault) {
            .none => switch (entry.mode) {
                .default_off_plain => "cuda flashnext default-off whole-path bit-exact regression (plain, TF_FLASHNEXT_ATTN_UNION4=0)",
                .default_off_paged => "cuda flashnext default-off whole-path bit-exact regression (paged, TF_FLASHNEXT_ATTN_UNION4=0)",
                .plain => "cuda flashnext opt-in approximate union4 attention fn_attn_fused_g8_union4 (ungated)",
                .paged => "cuda flashnext opt-in approximate union4 attention fn_attn_fused_g8_union4_paged (ungated)",
                .plain_gated => "cuda flashnext opt-in approximate union4 attention fn_attn_fused_g8_union4 (fused gate+XS)",
                .paged_gated => "cuda flashnext opt-in approximate union4 attention fn_attn_fused_g8_union4_paged (fused gate+XS)",
            },
            .drop_last_block => "control: fn_attn_fused_g8_union4 drops last selected sparse block",
            .wrong_page => "control: fn_attn_fused_g8_union4_paged swaps two KV page table entries",
            .corrupt_gate => "control: fn_attn_fused_g8_union4 corrupts fused gate projection",
            .force_union4 => "control: default-off regression with union4 enabled breaks old-kernel byte equality",
        },
        .accum = if (gated) .none else .f32,
        .depth = keyChain,
        .ops = 1,
        .out = if (gated) .raw else .bf16,
        .replaces = if (def_off) (if (entry.mode == .default_off_paged) "fn_attn_fused_paged + fn_attn_gate" else "fn_attn_fused + fn_attn_gate") else null,
        .nan = if (def_off) .{ .stated = "default-off path is bit-exact with fn_attn_fused[_paged] + fn_attn_gate, including nonfinite inputs" } else if (gated) .{ .stated = "gated BF16 OUT and FP32 32-group XS match whole-operation float64 attention+gate+XS" } else .propagate,
        .tiles = .{ .{ .size = 4, .min = 1 }, .{}, .{ .size = 32 } },
        .served = &served,
        .sums = if (gated) .{} else .{ .why = attn.why },
    };
}

/// Fused gate scalar in float64: o / (1 + exp(-g)).
pub fn gateRef(o: f64, gv: f64) f64 {
    return o / (1.0 + @exp(-gv));
}

/// Exact butterfly 32-group sum of 32 BF16 values matching fn_attn_union::write_gated.
pub fn butterflySum32(vals: [32]u16) f32 {
    var lane_c0: [4]f32 = @splat(0);
    var lane_c1: [4]f32 = @splat(0);
    for (0..4) |t| {
        var y: [4][2]f32 = undefined;
        for (0..4) |i| {
            y[i][0] = c.fromBf16(vals[i * 8 + 2 * t]);
            y[i][1] = c.fromBf16(vals[i * 8 + 2 * t + 1]);
        }
        lane_c0[t] = (y[0][0] + y[2][0]) + (y[1][0] + y[3][0]);
        lane_c1[t] = (y[0][1] + y[2][1]) + (y[1][1] + y[3][1]);
    }
    var x0: [4]f32 = undefined;
    var x1: [4]f32 = undefined;
    for (0..4) |t| {
        x0[t] = lane_c0[t] + lane_c0[t ^ 2];
        x1[t] = lane_c1[t] + lane_c1[t ^ 2];
    }
    return (x0[0] + x0[1]) + (x1[0] + x1[1]);
}

/// Causal keys visible to row `r` under union4's block bitmap: ascending deduplicated indices `< pos0 + r + 1`.
pub fn rowKeys(out: []usize, pos0: usize, r: usize, spr: i32, nkr: i32, row_ids: []const i32) usize {
    const end_r = pos0 + r + 1;
    if (spr == 0) {
        for (0..end_r) |k| out[k] = k;
        return end_r;
    }
    const max_blk = (end_r + 3) / 4;
    var n: usize = 0;
    const n_comp: usize = @intCast(@max(0, nkr) >> 2);
    const has_tail = (nkr & 3) != 0;
    const tail_blk = (end_r - 1) >> 2;
    for (0..max_blk) |b| {
        var hit = has_tail and b == tail_blk;
        if (!hit) {
            for (0..n_comp) |j| {
                if (@as(usize, @intCast(row_ids[j * 4] >> 2)) == b) {
                    hit = true;
                    break;
                }
            }
        }
        if (!hit) continue;
        for (0..4) |o| {
            const k = b * 4 + o;
            if (k < end_r) {
                out[n] = k;
                n += 1;
            }
        }
    }
    return n;
}

pub const Union4 = struct {
    rig: rig_.Rig,
    glue: *const flash.Glue,
    entry: Entry,
    arena: std.heap.ArenaAllocator,
    r: ?attn.Ref = null,
    rows: usize = 0,
    pos0: usize = 0,
    kv_len: usize = 0,
    q: []u16 = &.{},
    kc: []u16 = &.{},
    vc: []u16 = &.{},
    proj: []u16 = &.{},
    ids: []i32 = &.{},
    nkr: []i32 = &.{},
    spr: []i32 = &.{},
    table: []u32 = &.{},
    dev: [9]u64 = @splat(0),
    out_ptr: u64 = 0,
    xs_ptr: u64 = 0,
    ao_scratch: u64 = 0,
    base_ao: u64 = 0,
    base_out: u64 = 0,
    base_xs: u64 = 0,
    base_buf: std.ArrayList(u8) = .empty,
    pg: flash.Pg = .{},
    msg: [240]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, glue: *const flash.Glue, entry: Entry) Union4 {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .glue = glue, .entry = entry, .arena = .init(gpu.gpa) };
    }

    pub fn deinit(self: *Union4) void {
        if (self.r) |*r| r.deinit();
        self.base_buf.deinit(self.rig.gpu.gpa);
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Union4) g.Kernel {
        return .{
            .spec = spec(self.entry),
            .ctx = self,
            .vt = &vt,
            .control = if (self.entry.fault == .none) null else .shapes,
        };
    }

    const vt = g.hooks(Union4);

    fn isDefaultOff(self: *const Union4) bool {
        return self.entry.mode == .default_off_plain or self.entry.mode == .default_off_paged;
    }

    fn isPaged(self: *const Union4) bool {
        return self.entry.mode == .paged or self.entry.mode == .paged_gated or self.entry.mode == .default_off_paged;
    }

    fn isGated(self: *const Union4) bool {
        return self.isDefaultOff() or self.entry.mode == .plain_gated or self.entry.mode == .paged_gated;
    }

    pub fn prepare(self: *Union4, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (self.r) |*r| r.deinit();
        self.r = null;
        if (shape.rows == 0 or shape.n != qh or shape.k < shape.rows or shape.k > 2048) return false;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed ^ 0x756e3434);
        const rng = prng.random();
        self.rows = shape.rows;
        self.kv_len = shape.k;
        self.pos0 = self.kv_len - self.rows;
        const extra_poison: usize = 4; // poison tail past max_end to catch OOB reads
        const pool = self.kv_len + extra_poison;

        self.q = try a.alloc(u16, self.rows * qh * hd);
        self.kc = try a.alloc(u16, pool * hk * hd);
        self.vc = try a.alloc(u16, pool * hk * hd);
        self.ids = try a.alloc(i32, self.rows * idw);
        self.nkr = try a.alloc(i32, self.rows);
        self.spr = try a.alloc(i32, self.rows);
        @memset(self.ids, 0);

        for ([_][]u16{ self.q, self.kc, self.vc }) |buf| for (buf) |*e| {
            e.* = attn.normal(rng);
        };
        const nan16 = c.toBf16(std.math.nan(f32));
        for (self.kv_len..pool) |k| {
            @memset(self.kc[k * hk * hd ..][0 .. hk * hd], nan16);
            @memset(self.vc[k * hk * hd ..][0 .. hk * hd], nan16);
        }

        // Mix dense and sparse rows across 4-row CTA groups, including partial trailing blocks.
        for (0..self.rows) |r| {
            const end_r = self.pos0 + r + 1;
            const n_full_blk = end_r / 4;
            const use_sparse = fill != .stress and n_full_blk >= 8 and (r % 2 == 1 or self.entry.fault == .drop_last_block);
            self.spr[r] = if (use_sparse) 1 else 0;
            if (!use_sparse) {
                self.nkr[r] = @intCast(end_r);
                continue;
            }
            const pick_blks = @min(n_full_blk, @max(@as(usize, 4), n_full_blk / 2));
            const row_ids = self.ids[r * idw ..][0..idw];
            for (0..pick_blks) |j| {
                const blk = (j * n_full_blk) / pick_blks;
                for (0..4) |o| row_ids[j * 4 + o] = @intCast(blk * 4 + o);
            }
            const rem: usize = end_r & 3;
            self.nkr[r] = @intCast(pick_blks * 4 + rem);
        }

        if (fill == .nonfinite) {
            self.q[3] = nan16;
            self.vc[0 * hk * hd + 1 * hd + 7] = c.toBf16(std.math.inf(f32));
            self.vc[1 * hk * hd + 1 * hd + 9] = c.toBf16(-std.math.inf(f32));
        } else if (fill == .stress) {
            const key = try a.alloc(u16, hd);
            for (key) |*e| e.* = attn.normal(rng);
            for (0..self.kv_len) |k| for (0..hk) |h| {
                @memcpy(self.kc[(k * hk + h) * hd ..][0..hd], key);
            };
            const col = try a.alloc(f32, self.kv_len);
            for (0..hk) |h| for (0..hd) |d| {
                attn.mirrored(rng, col);
                for (col, 0..) |v, k| self.vc[(k * hk + h) * hd + d] = c.toBf16(v);
            };
        }

        if (self.isGated()) {
            self.proj = try a.alloc(u16, self.rows * proj_w);
            @memset(self.proj, 0);
            for (0..self.rows) |r| for (0..qh) |h| {
                const g_slice = self.proj[r * proj_w + h * 2 * hd + hd ..][0..hd];
                for (g_slice) |*e| e.* = attn.normal(rng);
            };
            if (fill == .nonfinite and self.rows > 1) {
                self.proj[1 * proj_w + 0 * 2 * hd + hd + 5] = nan16;
            }
        }

        self.r = try attn.Ref.init(self.rig.gpu.gpa, hd, self.kv_len);
        const pos_arr = [4]i32{ @intCast(self.pos0), 0, 0, 0 };
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(&pos_arr));

        var nkr_dev = try a.dupe(i32, self.nkr);
        if (self.entry.fault == .drop_last_block) {
            for (0..self.rows) |r| if (self.spr[r] != 0 and nkr_dev[r] >= 8) {
                nkr_dev[r] -= 4;
            };
        }
        self.dev[4] = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        self.dev[5] = try self.rig.input(std.mem.sliceAsBytes(nkr_dev));
        self.dev[6] = try self.rig.input(std.mem.sliceAsBytes(self.spr));

        if (self.isPaged()) {
            const np = (pool + ptok - 1) / ptok;
            self.table = try a.alloc(u32, np);
            for (self.table, 0..) |*id, i| id.* = @intCast(np - 1 - i);
            const page_elems = ptok * 2 * hk * hd;
            const arena_kv = try a.alloc(u16, np * page_elems);
            @memset(arena_kv, nan16);
            for (0..pool) |k| {
                const p = self.table[k / ptok];
                const slot = k % ptok;
                @memcpy(arena_kv[p * page_elems + slot * hk * hd ..][0 .. hk * hd], self.kc[k * hk * hd ..][0 .. hk * hd]);
                @memcpy(arena_kv[p * page_elems + ptok * hk * hd + slot * hk * hd ..][0 .. hk * hd], self.vc[k * hk * hd ..][0 .. hk * hd]);
            }
            const dev_table = try a.dupe(u32, self.table);
            if (self.entry.fault == .wrong_page and dev_table.len >= 2) {
                std.mem.swap(u32, &dev_table[0], &dev_table[1]);
            }
            const base_kv = try self.rig.input(std.mem.sliceAsBytes(arena_kv));
            self.dev[1] = base_kv;
            self.dev[2] = base_kv + ptok * hk * hd * 2;
            self.pg = .{ .pt = try self.rig.input(std.mem.sliceAsBytes(dev_table)), .ps = @intCast(page_elems), .ptok = ptok };
        } else {
            self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(self.kc));
            self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(self.vc));
            self.pg = .{};
        }

        if (self.isGated()) {
            const dev_proj = try a.dupe(u16, self.proj);
            if (self.entry.fault == .corrupt_gate) {
                for (dev_proj) |*e| e.* = c.toBf16(-c.fromBf16(e.*) - 2.0);
            }
            self.dev[7] = try self.rig.input(std.mem.sliceAsBytes(dev_proj));
        } else {
            self.dev[7] = 0;
        }

        self.out_ptr = try self.rig.output(self.rows * qh * hd * 2);
        self.xs_ptr = if (self.isGated()) try self.rig.output(self.rows * qh * xs_groups * 4) else 0;
        if (self.isDefaultOff()) {
            self.ao_scratch = try self.rig.scratch(self.rows * qh * hd * 4);
            self.base_ao = try self.rig.scratch(self.rows * qh * hd * 4);
            self.base_out = try self.rig.scratch(self.rows * qh * hd * 2);
            self.base_xs = try self.rig.scratch(self.rows * qh * xs_groups * 4);
        }
        return true;
    }

    pub fn run(self: *Union4) !void {
        if (self.isDefaultOff()) {
            const forms: @FieldType(flash.batch_state.Kernels, "forms") = .{};
            const use_union = flash.Glue.union_ops.dispatch(
                forms.attn_union4 or self.entry.fault == .force_union4,
                self.rows,
                16,
                heads_g8,
                4,
                0,
                false,
                true,
            );
            if (use_union) {
                try self.glue.attnFusedG8Union4(
                    self.rig.s,
                    self.dev[0],
                    self.dev[1],
                    self.dev[2],
                    self.dev[3],
                    self.out_ptr,
                    self.dev[4],
                    self.dev[5],
                    self.dev[6],
                    .{ .proj = self.dev[7], .xs = self.xs_ptr, .pw = proj_w },
                    self.rows,
                    heads_g8,
                    self.pg,
                );
            } else {
                try self.glue.attnFused(self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.ao_scratch, self.dev[4], self.dev[5], self.dev[6], self.rows, heads_g8, self.pg);
                try self.glue.attnGate(self.rig.s, self.ao_scratch, self.dev[7], self.out_ptr, self.xs_ptr, self.rows, proj_w, qh, hd);
            }
            try self.rig.s.synchronize();
            return;
        }
        try self.glue.attnFusedG8Union4(
            self.rig.s,
            self.dev[0],
            self.dev[1],
            self.dev[2],
            self.dev[3],
            self.out_ptr,
            self.dev[4],
            self.dev[5],
            self.dev[6],
            if (self.isGated()) .{ .proj = self.dev[7], .xs = self.xs_ptr, .pw = proj_w } else .{},
            self.rows,
            heads_g8,
            self.pg,
        );
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const Union4) usize {
        return self.rows * qh * hd;
    }

    pub fn load(self: *Union4, i: usize, head: *attn.Head) !void {
        const r = i / qh;
        const h = i % qh;
        const kh = h / group;
        for (head.q, self.q[(r * qh + h) * hd ..][0..hd]) |*y, x| y.* = c.fromBf16(x);
        const a = self.arena.allocator();
        const keys = try a.alloc(usize, self.kv_len);
        const n = rowKeys(keys, self.pos0, r, self.spr[r], self.nkr[r], self.ids[r * idw ..][0..idw]);
        for (keys[0..n], 0..) |k, j| {
            for (0..hd) |d| {
                head.k[j * hd + d] = c.fromBf16(self.kc[(k * hk + kh) * hd + d]);
                head.v[j * hd + d] = c.fromBf16(self.vc[(k * hk + kh) * hd + d]);
            }
        }
        head.n = n;
    }

    pub fn replaced(self: *Union4) ![]const u8 {
        try self.glue.attnFused(self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.base_ao, self.dev[4], self.dev[5], self.dev[6], self.rows, heads_g8, self.pg);
        try self.glue.attnGate(self.rig.s, self.base_ao, self.dev[7], self.base_out, self.base_xs, self.rows, proj_w, qh, hd);
        const out_len = self.rows * qh * hd * 2;
        const xs_len = self.rows * qh * xs_groups * 4;
        const a = self.rig.gpu.gpa;
        try self.base_buf.resize(a, out_len + xs_len);
        @memcpy(self.base_buf.items[0..out_len], try self.rig.bytes(self.base_out, out_len));
        @memcpy(self.base_buf.items[out_len..], try self.rig.bytes(self.base_xs, xs_len));
        return self.base_buf.items;
    }

    pub fn check(self: *Union4, at: g.Gate) !?[]const u8 {
        const raw = try self.rig.outputBytes();
        if (self.isDefaultOff()) {
            const want = try self.replaced();
            if (!std.mem.eql(u8, raw, want)) {
                return try std.fmt.bufPrint(&self.msg, "default-off bytes differ from ordinary fn_attn_fused+fn_attn_gate at byte {d}", .{std.mem.indexOfDiff(u8, raw, want).?});
            }
            return null;
        }
        if (!self.isGated()) return self.r.?.check(self, self.rows * qh, scale, raw, at);
        return checkGated(self, raw, at);
    }

    /// Whole-op fused-gate check: BF16 OUT and FP32 XS vs float64 attention*sigmoid(g) and exact butterfly sum.
    fn checkGated(self: *Union4, raw: []const u8, at: g.Gate) !?[]const u8 {
        const out_bytes = self.rows * qh * hd * 2;
        const out_raw = raw[0..out_bytes];
        const xs_raw = raw[out_bytes..];
        const r = &self.r.?;
        var planted: usize = 0;
        const total = self.rows * qh * hd;
        for (0..self.rows * qh) |i| {
            const row = i / qh;
            const h = i % qh;
            try self.load(i, &r.head);
            core.attention_ref.head(r.head.q, r.head.k, r.head.v, r.keys[0..r.head.n], hd, scale, r.want, r.tol);
            const g_slice = self.proj[row * proj_w + h * 2 * hd + hd ..][0..hd];
            for (0..xs_groups) |grp| {
                var vals: [32]u16 = undefined;
                var want_xs: f64 = 0;
                var tol_xs: f64 = 0;
                for (0..32) |j| {
                    const e = grp * 32 + j;
                    const gv = c.fromBf16(g_slice[e]);
                    const sig = 1.0 / (1.0 + @exp(-gv));
                    const w = gateRef(r.want[e], gv);
                    const tl = r.tol[e] * @abs(sig) + @abs(w) * std.math.pow(f64, 2, -7) + 1e-5;
                    const got_u16 = std.mem.readInt(u16, out_raw[(i * hd + e) * 2 ..][0..2], .little);
                    vals[j] = got_u16;
                    const got = c.fromBf16(got_u16);
                    if (c.classOf(w) != .finite) planted += 1;
                    if (c.classOf(got) != c.classOf(w)) {
                        return try std.fmt.bufPrint(&self.msg, "gated head {d} elem {d}: {t} vs float64 {t}", .{ i, e, c.classOf(got), c.classOf(w) });
                    }
                    if (at != .nonfinite and std.math.isFinite(w) and !(@abs(got - w) <= tl)) {
                        return try std.fmt.bufPrint(&self.msg, "gated head {d} elem {d} = {e:.5} vs float64 {e:.5} ({d:.2}x bound)", .{ i, e, got, w, @abs(got - w) / tl });
                    }
                    want_xs += w;
                    tol_xs += tl;
                }
                const xs_idx = i * xs_groups + grp;
                const got_xs = @as(f32, @bitCast(std.mem.readInt(u32, xs_raw[xs_idx * 4 ..][0..4], .little)));
                const exact_xs = butterflySum32(vals);
                if (c.classOf(want_xs) != c.classOf(got_xs)) {
                    return try std.fmt.bufPrint(&self.msg, "XS head {d} grp {d}: {t} vs float64 {t}", .{ i, grp, c.classOf(got_xs), c.classOf(want_xs) });
                }
                if (std.math.isFinite(exact_xs) and @as(u32, @bitCast(got_xs)) != @as(u32, @bitCast(exact_xs))) {
                    return try std.fmt.bufPrint(&self.msg, "XS head {d} grp {d} differs from exact butterfly sum of OUT", .{ i, grp });
                }
                if (at != .nonfinite and std.math.isFinite(want_xs) and !(@abs(@as(f64, got_xs) - want_xs) <= tol_xs)) {
                    return try std.fmt.bufPrint(&self.msg, "XS head {d} grp {d} = {e:.5} vs float64 {e:.5}", .{ i, grp, got_xs, want_xs });
                }
            }
        }
        if (at == .nonfinite and (planted == 0 or planted == total)) {
            return try std.fmt.bufPrint(&self.msg, "planted nonfinite gated outputs = {d}/{d}: vacuous", .{ planted, total });
        }
        return null;
    }

    pub fn reference(self: *Union4, want: []f64, mag: []f64) !void {
        return self.r.?.reference(self, self.rows * qh, scale, want, mag);
    }

    pub fn simulate(self: *Union4, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.r.?.simulate(self, self.rows * qh, scale, acc, order, out);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    cases: [entries.len]Union4 = undefined,
    made: usize = 0,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, glue: *const flash.Glue, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a };
        errdefer for (self.cases[0..self.made]) |*item| item.deinit();
        for (&self.cases, entries) |*item, entry| {
            item.* = .init(gpu, s, glue, entry);
            self.made += 1;
            try kernels.append(a, item.kernel());
        }
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.made]) |*item| item.deinit();
        self.a.destroy(self);
    }
};
