//! Fused and batched DFlash2 drafter HIP kernels under the contract: batch gather/put, RMS, conv+RMS, QK-RoPE, chain.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const rows_ = contract.rows;
const draft = hip.launches.draft;

const hd = draft.head;
const heads = 32;
const kv_heads = 8;
const group = 16;
const block = 8;
const tap_rows = 2048 + 1024;
const ring_rows = 2048 + 16;
const eps: f32 = 1e-6;
const theta: f32 = 1_000_000.0;
const chain_vocab: usize = 512;
const chain_per: usize = block - 1;

fn none(_: c.Shape) usize {
    return 0;
}

fn rmsDepth(s: c.Shape) usize {
    return (s.k + 31) / 32 + 6;
}

pub const Case = enum { gather_batch, ring_put_batch, rms, dyn_conv_rms, dyn_conv_mask_rms, qk_rope, chain_probs };
pub const Reg = struct { case: Case, control: bool = false };

pub const registrations = blk: {
    const cases = std.meta.tags(Case);
    var out: [cases.len * 2]Reg = undefined;
    for (cases, 0..) |case, i| {
        out[i] = .{ .case = case };
        out[cases.len + i] = .{ .case = case, .control = true };
    }
    break :blk out;
};

const exact_nan = "output matches its exact fp32/bf16 steps (or status=1 for non-finite chain scores)";
const rms_why = "a 16-bit output follows ss^-1/2: bf16 sum error is a few output ulps; fp16 overflows";

/// Whether the wave32-only fused/batched draft kernels are served on `arch`.
pub fn servedOn(arch: []const u8) bool {
    return if (hip.Caps.of(arch)) |cap| cap.wave == 32 else false;
}

pub fn spec(reg: Reg) c.Spec {
    var s: c.Spec = switch (reg.case) {
        .gather_batch => .{ .name = "hip tf_draft_gather_batch", .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = exact_nan }, .served = &.{ .{ .rows = 12, .n = 5, .k = 256 }, .{ .rows = 30, .n = 5, .k = 1024 } } },
        .ring_put_batch => .{ .name = "hip tf_draft_ring_put_batch", .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = exact_nan }, .served = &.{ .{ .rows = 12, .n = kv_heads, .k = hd }, .{ .rows = 30, .n = kv_heads, .k = hd } } },
        .rms => .{ .name = "hip tf_draft_rms (bf16)", .accum = .f32, .depth = rmsDepth, .ops = 4, .out = .bf16, .tiles = .{ .{}, .{}, .{ .size = 2048, .step = 8, .min = 8 } }, .served = &.{ .{ .rows = 8, .n = 5120, .k = 5120 }, .{ .rows = 32, .n = 5120, .k = 5120 }, .{ .rows = 4, .n = 8192, .k = 8192 } }, .sums = .{ .f16 = 40, .bf16 = 0, .why = rms_why } },
        .dyn_conv_rms => .{ .name = "hip tf_draft_dyn_conv_rms (bf16)", .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = exact_nan }, .served = &.{ .{ .rows = 8, .n = 1, .k = 512 }, .{ .rows = 32, .n = 1, .k = 5120 } } },
        .dyn_conv_mask_rms => .{ .name = "hip tf_draft_dyn_conv_mask_rms (bf16)", .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = exact_nan }, .served = &.{ .{ .rows = 8, .n = 1, .k = 512 }, .{ .rows = 32, .n = 1, .k = 5120 } } },
        .qk_rope => .{ .name = "hip tf_draft_qk_rope (bf16 -> fp32)", .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = exact_nan }, .served = &.{ .{ .rows = 8, .n = heads, .k = hd }, .{ .rows = 32, .n = heads, .k = hd } } },
        .chain_probs => .{ .name = "hip tf_draft_chain_probs (bf16)", .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = exact_nan }, .served = &.{ .{ .rows = 2, .n = 256, .k = 16 }, .{ .rows = 2, .n = 8, .k = 8 } } },
    };
    if (reg.control) s.name = switch (reg.case) {
        .gather_batch => "control: tf_draft_gather_batch skips the ring wrap",
        .ring_put_batch => "control: tf_draft_ring_put_batch writes keys unrounded",
        .rms => "control: tf_draft_rms scales weights by half",
        .dyn_conv_rms => "control: tf_draft_dyn_conv_rms drops the residual",
        .dyn_conv_mask_rms => "control: tf_draft_dyn_conv_mask_rms drops the residual",
        .qk_rope => "control: tf_draft_qk_rope shifts positions by one",
        .chain_probs => "control: tf_draft_chain_probs starts from the wrong token",
    };
    return s;
}

pub const Fused = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    k: kit.Kind,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    in: [6]u64 = @splat(0),
    out: [3]u64 = @splat(0),
    rings: [3][]f64 = @splat(&.{}),
    ring_dev: [3]u64 = @splat(0),
    counts: [3]usize = @splat(0),
    starts: [3]usize = @splat(0),
    x: []f64 = &.{},
    y: []f64 = &.{},
    res: []f64 = &.{},
    w: []f32 = &.{},
    w2: []f32 = &.{},
    base: []f32 = &.{},
    pos: []i32 = &.{},
    frame_ids: []u32 = &.{},
    top_ids: []u32 = &.{},
    top_vals: []f64 = &.{},
    hp: []f64 = &.{},
    pred_book: []f64 = &.{},
    succ_book: []f64 = &.{},
    msg: [220]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, reg: Reg) Fused {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .reg = reg, .k = kit.act(), .arena = .init(a) };
    }

    pub fn deinit(self: *Fused) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Fused) g.Kernel {
        return .{ .spec = spec(self.reg), .ctx = self, .vt = if (self.reg.case == .rms) &vt_rms else &vt_raw, .control = if (self.reg.control) .shapes else null };
    }

    fn makeVt(comptime raw: bool) g.VTable {
        var v = g.hooks(Fused);
        if (raw) v.simulate = null else v.check = null;
        return v;
    }
    const vt_raw = makeVt(true);
    const vt_rms = makeVt(false);

    fn bf16Vals(self: *Fused, rng: std.Random, n: usize, lo: f64, hi: f64, fill: g.Fill, at: usize) !struct { []f64, u64 } {
        const v, const b = try kit.values(self.arena.allocator(), rng, .bf16, n, lo, hi);
        if (fill == .nonfinite) for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }, 0..) |p, i| {
            const j = (at + i * 2711) % n;
            v[j] = p;
            kit.put(.bf16, b, j, p);
        };
        return .{ v, try self.rig.input(b) };
    }

    fn split3(total: usize) [3]usize {
        return .{ @max(total / 4, 1), @max(total / 3, 1), total - @max(total / 4, 1) - @max(total / 3, 1) };
    }

    pub fn prepare(self: *Fused, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!draft.is_wave32) return false;
        const s = shape;
        switch (self.reg.case) {
            .gather_batch => if (s.rows < 3 or s.n == 0 or s.k == 0 or (s.n * s.k) % 2 != 0) return false,
            .ring_put_batch => if (s.rows < 3 or s.rows > ring_rows or s.n == 0 or s.k == 0) return false,
            .rms => if (s.rows == 0 or s.k == 0 or s.k > 8192 or s.k % 8 != 0) return false,
            .dyn_conv_rms, .dyn_conv_mask_rms => if (s.rows == 0 or s.rows % block != 0 or s.k == 0 or s.k > 8192 or s.k % group != 0) return false,
            .qk_rope => if (s.rows == 0 or s.n != heads or s.k != hd) return false,
            .chain_probs => if (s.rows < 2 or s.n == 0 or s.k == 0 or s.k > 20) return false,
        }
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = s;
        self.fill = fill;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        switch (self.reg.case) {
            .gather_batch => {
                const w = s.n * s.k;
                self.counts = split3(s.rows);
                self.starts = .{ 2 * tap_rows - 2, tap_rows + 5, 3 * tap_rows - 3 };
                const past: usize = if (self.reg.control) s.rows else 0;
                for (0..3) |i| {
                    const v, const b = try kit.values(a, rng, self.k, (tap_rows + past) * w, -4, 4);
                    if (fill == .nonfinite and i == 0) {
                        const j = (self.starts[0] % tap_rows) * w + 3;
                        v[j] = std.math.nan(f64);
                        kit.put(self.k, b, j, v[j]);
                    }
                    self.rings[i] = v;
                    self.ring_dev[i] = try self.rig.input(b);
                }
                self.out[0] = try self.rig.output(s.rows * w * 2);
            },
            .ring_put_batch => {
                const w = s.n * s.k;
                self.counts = split3(s.rows);
                self.starts = .{ 4 * ring_rows - 2, 17, 5 * ring_rows - 4 };
                const keys = try kit.floats(a, rng, s.rows * w, -3, 3);
                if (fill == .nonfinite) keys[s.rows * w / 2] = std.math.nan(f64);
                self.x = keys;
                const sent = if (self.reg.control) try truncated(self, keys) else keys;
                self.in[0] = try self.rig.input(try kit.f32Bytes(a, sent));
                const v, const vb = try kit.values(a, rng, self.k, s.rows * w, -2, 2);
                if (fill == .nonfinite) {
                    v[5] = std.math.inf(f64);
                    kit.put(self.k, vb, 5, v[5]);
                }
                self.y = v;
                self.in[1] = try self.rig.input(vb);
                for (0..3) |i| self.out[i] = try self.rig.output(2 * ring_rows * w * 2);
            },
            .rms => {
                const n = s.rows * s.k;
                self.x = try a.alloc(f64, n);
                self.w = try a.alloc(f32, s.k);
                for (self.w) |*v| v.* = @floatCast(0.75 + rng.float(f64) * 0.5);
                if (fill == .stress) {
                    var r = try rows_.Rows.init(a, .rms, .{ .rows = s.rows, .n = s.k, .k = s.k });
                    r.fill(.stress, seed);
                    for (self.x, r.x) |*v, b| v.* = c.fromBf16(b);
                } else {
                    for (self.x) |*v| v.* = kit.round(.bf16, rng.float(f64) * 4 - 2);
                    if (fill == .nonfinite) {
                        self.x[3] = std.math.nan(f64);
                        if (s.rows > 1) self.x[s.k + 5] = std.math.inf(f64);
                        if (s.rows > 2) self.x[2 * s.k + 1] = -std.math.inf(f64);
                    }
                }
                self.in[0] = try self.uploadBf16(self.x);
                const ws = try a.alloc(f32, s.k);
                for (ws, self.w) |*dst, src| dst.* = if (self.reg.control) src * 0.5 else src;
                self.in[1] = try self.rig.input(std.mem.sliceAsBytes(ws));
                self.out[0] = try self.rig.output(n * 2);
            },
            .dyn_conv_rms, .dyn_conv_mask_rms => {
                self.x, self.in[0] = try self.bf16Vals(rng, s.rows * s.k, -2, 2, fill, 2);
                self.y, self.in[1] = try self.bf16Vals(rng, s.rows * 4 * (s.k / group), -1, 1, .random, 0);
                self.res, self.in[2] = try self.bf16Vals(rng, s.rows * s.k, -4, 4, .random, 0);
                if (self.reg.control) {
                    const z = try a.alloc(u8, s.rows * s.k * 2);
                    @memset(z, 0);
                    self.in[2] = try self.rig.input(z);
                }
                self.base = try a.alloc(f32, 4 * s.k);
                for (self.base) |*b| b.* = @floatCast(rng.float(f64) - 0.5);
                self.in[3] = try self.rig.input(std.mem.sliceAsBytes(self.base));
                self.w = try a.alloc(f32, s.k);
                for (self.w) |*v| v.* = @floatCast(0.75 + rng.float(f64) * 0.5);
                self.in[4] = try self.rig.input(std.mem.sliceAsBytes(self.w));
                if (self.reg.case == .dyn_conv_rms) {
                    self.out[0] = try self.rig.output(s.rows * s.k * 2);
                    self.out[1] = try self.rig.output(s.rows * s.k * 2);
                } else self.out[0] = try self.rig.output((s.rows / block) * (block - 1) * s.k * 2);
            },
            .qk_rope => {
                self.x, self.in[0] = try self.bf16Vals(rng, s.rows * heads * hd, -2, 2, fill, 7);
                self.y, self.in[1] = try self.bf16Vals(rng, s.rows * kv_heads * hd, -2, 2, fill, 13);
                self.w = try a.alloc(f32, hd);
                self.w2 = try a.alloc(f32, hd);
                for (self.w, self.w2) |*u, *v| {
                    u.* = @floatCast(0.75 + rng.float(f64) * 0.5);
                    v.* = @floatCast(0.75 + rng.float(f64) * 0.5);
                }
                self.in[2] = try self.rig.input(std.mem.sliceAsBytes(self.w));
                self.in[3] = try self.rig.input(std.mem.sliceAsBytes(self.w2));
                self.pos = try a.alloc(i32, s.rows);
                const sp = try a.alloc(i32, s.rows);
                for (self.pos, sp, 0..) |*p, *q, r| {
                    p.* = @intCast(17 + r * 3);
                    q.* = p.* + @as(i32, @intFromBool(self.reg.control));
                }
                self.in[4] = try self.rig.input(std.mem.sliceAsBytes(sp));
                self.out[0] = try self.rig.output(s.rows * heads * hd * 4);
                self.out[1] = try self.rig.output(s.rows * kv_heads * hd * 4);
            },
            .chain_probs => {
                const total = s.rows * chain_per;
                self.frame_ids = try a.alloc(u32, s.rows * block);
                for (self.frame_ids) |*f| f.* = rng.uintLessThan(u32, chain_vocab);
                const sent = try a.dupe(u32, self.frame_ids);
                if (self.reg.control) sent[0] = (sent[0] + 1) % @as(u32, chain_vocab);
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(sent));
                self.top_ids = try a.alloc(u32, total * s.k);
                for (0..total) |row| for (0..s.k) |j| {
                    self.top_ids[row * s.k + j] = @intCast((row * 29 + j * 13 + 7) % chain_vocab);
                };
                self.in[1] = try self.rig.input(std.mem.sliceAsBytes(self.top_ids));
                self.top_vals, self.in[2] = try self.bf16Vals(rng, total * s.k, -2, 2, .random, 0);
                if (fill == .nonfinite) {
                    self.top_vals[0] = std.math.nan(f64);
                    if (s.rows > 1 and chain_per > 3) self.top_vals[(chain_per + 3) * s.k] = std.math.nan(f64);
                    self.in[2] = try self.uploadBf16(self.top_vals);
                }
                self.hp, self.in[3] = try self.bf16Vals(rng, total * s.n, -1, 1, .random, 0);
                self.pred_book, self.in[4] = try self.bf16Vals(rng, chain_vocab * s.n, -1, 1, .random, 0);
                self.succ_book, self.in[5] = try self.bf16Vals(rng, chain_vocab * s.n, -1, 1, .random, 0);
                if (fill == .random and !self.reg.control and s.n >= 8 and s.k >= 3) try self.plantChainWitness();
                self.out[0] = try self.rig.output(total * 4);
                self.out[1] = try self.rig.output(total * 8);
                self.out[2] = try self.rig.output(s.rows * 4);
            },
        }
        return true;
    }

    fn uploadBf16(self: *Fused, vals: []const f64) !u64 {
        const b = try self.arena.allocator().alloc(u8, vals.len * 2);
        for (vals, 0..) |v, i| kit.put(.bf16, b, i, v);
        return self.rig.input(b);
    }

    fn plantChainWitness(self: *Fused) !void {
        const s = self.shape;
        const row = chain_per; // stream 1, step 0: BF16 cancellation + tie witness ([0.5, 0, 0.5] -> picks 0)
        const pred = self.frame_ids[block];
        const cids = self.top_ids[row * s.k ..][0..3];
        for (0..s.k) |j| self.top_vals[row * s.k + j] = if (j == 0 or j == 2) 0.5 else if (j == 1) 0.0 else -8.0;
        @memset(self.hp[row * s.n ..][0..s.n], 1.0);
        @memset(self.pred_book[pred * s.n ..][0..s.n], 1.0);
        for (cids) |cid| @memset(self.succ_book[cid * s.n ..][0..s.n], 0.0);
        self.succ_book[cids[1] * s.n ..][0..3].* = .{ 16777216.0, 1.0, -16777216.0 };
        self.in[2] = try self.uploadBf16(self.top_vals);
        self.in[3] = try self.uploadBf16(self.hp);
        self.in[4] = try self.uploadBf16(self.pred_book);
        self.in[5] = try self.uploadBf16(self.succ_book);
    }

    fn truncated(self: *Fused, keys: []const f64) ![]f64 {
        const t = try self.arena.allocator().alloc(f64, keys.len);
        for (t, keys) |*o, v| {
            o.* = kit.round(self.k, v);
            if (!(@abs(o.*) > @abs(v))) continue;
            var b: [2]u8 = undefined;
            kit.put(self.k, &b, 0, o.*);
            std.mem.writeInt(u16, &b, std.mem.readInt(u16, &b, .little) - 1, .little);
            o.* = kit.get(self.k, &b, 0);
        }
        return t;
    }

    pub fn run(self: *Fused) !void {
        const s = self.shape;
        const st = self.rig.s.handle;
        switch (self.reg.case) {
            .gather_batch => {
                var gb: draft.GatherBatch = .{ .count = 3 };
                var off: usize = 0;
                const wrap = !self.reg.control;
                for (0..3) |i| {
                    gb.items[i] = .{ .ring = self.ring_dev[i], .start = @intCast(if (wrap) self.starts[i] else self.starts[i] % tap_rows), .r = @intCast(if (wrap) tap_rows else tap_rows + s.rows), .out_row = @intCast(off), .n = @intCast(self.counts[i]) };
                    off += self.counts[i];
                }
                try draft.gatherBatch(self.l, gb, s.rows, (s.n * s.k) / 2, self.out[0], st);
            },
            .ring_put_batch => {
                const half = ring_rows * (s.n * s.k) * 2;
                var rb: draft.RingPutBatch = .{ .count = 3 };
                var off: usize = 0;
                for (0..3) |i| {
                    rb.items[i] = .{ .rk = self.out[i], .rv = self.out[i] + half, .pos0 = @intCast(self.starts[i]), .in_row = @intCast(off), .n = @intCast(self.counts[i]) };
                    off += self.counts[i];
                }
                try draft.ringPutBatch(self.l, self.in[0], self.in[1], @backingInt(self.k), rb, s.rows, s.n * s.k, ring_rows, st);
            },
            .rms => try draft.rms(self.l, self.in[0], self.in[1], self.out[0], s.rows, s.k, eps, st),
            .dyn_conv_rms => try draft.dynConvRms(self.l, self.in[0], self.in[1], self.in[3], self.in[2], self.in[4], self.out[0], self.out[1], s.rows, s.k, group, block, eps, st),
            .dyn_conv_mask_rms => try draft.dynConvMaskRms(self.l, self.in[0], self.in[1], self.in[3], self.in[2], self.in[4], self.out[0], s.rows / block, s.k, group, block, eps, st),
            .qk_rope => try draft.qkRope(self.l, self.in[0], self.in[1], self.in[2], self.in[3], eps, s.rows, heads, kv_heads, theta, self.in[4], self.out[0], self.out[1], st),
            .chain_probs => try draft.chainProbs(self.l, self.in[0], self.in[1], self.in[2], self.in[3], self.in[4], self.in[5], s.rows, block, chain_per, s.k, s.n, chain_vocab, self.out[0], self.out[1], self.out[2], st),
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Fused) usize {
        return if (self.reg.case == .rms) self.shape.rows * self.shape.k else 1;
    }

    pub fn reference(self: *Fused, want: []f64, mag: []f64) !void {
        if (self.reg.case != .rms) {
            @memset(want, 0);
            @memset(mag, 0);
            return;
        }
        for (0..self.shape.rows) |r| {
            const row = self.x[r * self.shape.k ..][0..self.shape.k];
            var ss: f64 = 0;
            for (row) |v| ss += v * v;
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(self.shape.k)) + eps);
            for (row, 0..) |v, j| {
                const i = r * self.shape.k + j;
                want[i] = v * inv * self.w[j];
                mag[i] = @abs(want[i]) / 2.0;
            }
        }
    }

    pub fn simulate(self: *Fused, acc: c.Accum, order: g.Order, out: []f64) !void {
        const t = try self.rig.a.alloc(f64, self.shape.k);
        defer self.rig.a.free(t);
        for (0..self.shape.rows) |r| {
            const row = self.x[r * self.shape.k ..][0..self.shape.k];
            for (t, row) |*dst, v| dst.* = v * v;
            const inv = 1.0 / @sqrt(rows_.sumIn(acc, order, t) / @as(f64, @floatFromInt(self.shape.k)) + eps);
            for (row, 0..) |v, j| out[r * self.shape.k + j] = v * inv * self.w[j];
        }
    }

    fn bf16Step(v: f32) f32 {
        return @floatCast(kit.round(.bf16, v));
    }

    fn convVal(self: *const Fused, t: usize, ch: usize) f64 {
        const k = self.shape.k;
        const groups = k / group;
        var total: f32 = 0;
        for (0..2) |l| {
            if (t % block < l) continue;
            const x: f32 = @floatCast(self.x[(t - l) * k + ch]);
            const dyn: f32 = @floatCast(self.y[t * 4 * groups + (2 + l) * groups + ch / group]);
            total = bf16Step(total + bf16Step(self.base[(2 + l) * k + ch] * x));
            total = bf16Step(total + bf16Step(dyn * x));
        }
        return bf16Step(total + @as(f32, @floatCast(self.res[t * k + ch])));
    }

    fn checkSpecial(self: *Fused, got: f64, want: f64, label: []const u8, idx: usize) !?[]const u8 {
        if (std.math.isNan(want)) return if (std.math.isNan(got)) null else try std.fmt.bufPrint(&self.msg, "{s} {d}: want NaN", .{ label, idx });
        if (std.math.isInf(want)) return if (c.classOf(got) == c.classOf(want)) null else try std.fmt.bufPrint(&self.msg, "{s} {d}: inf mismatch", .{ label, idx });
        return null;
    }

    fn checkRmsRow(self: *Fused, got_bytes: []const u8, h_row: []const f64, row_idx: usize) !?[]const u8 {
        const k = self.shape.k;
        var ss: f64 = 0;
        for (h_row) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(k)) + eps);
        for (h_row, 0..) |hv, ch| {
            const got = kit.get(.bf16, got_bytes, row_idx * k + ch);
            const want = hv * inv * self.w[ch];
            if (!std.math.isFinite(want)) {
                if (try self.checkSpecial(got, want, "rms", row_idx * k + ch)) |e| return e;
                continue;
            }
            if (!(@abs(got - want) <= 2.0 * (0x1p-8 * @abs(want)) + 1e-6)) return try std.fmt.bufPrint(&self.msg, "row {d} col {d}: got {e}, want {e}", .{ row_idx, ch, got, want });
        }
        return null;
    }

    pub fn check(self: *Fused, _: g.Gate) !?[]const u8 {
        const s = self.shape;
        switch (self.reg.case) {
            .gather_batch => {
                const w = s.n * s.k;
                const got = try self.rig.bytes(self.out[0], s.rows * w * 2);
                var off: usize = 0;
                for (0..3) |item| {
                    for (0..self.counts[item]) |r| for (0..w) |col| {
                        const src = ((self.starts[item] + r) % tap_rows) * w + col;
                        if (try self.checkExact16(self.k, got, (off + r) * w + col, self.rings[item][src])) |e| return e;
                    };
                    off += self.counts[item];
                }
                return null;
            },
            .ring_put_batch => {
                const w = s.n * s.k;
                var off: usize = 0;
                for (0..3) |item| {
                    const got = try self.rig.bytes(self.out[item], 2 * ring_rows * w * 2);
                    for (0..2 * ring_rows * w) |i| {
                        const values = i >= ring_rows * w;
                        const j = i % (ring_rows * w);
                        const row = (j / w + ring_rows - self.starts[item] % ring_rows) % ring_rows;
                        const bits = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
                        if (row >= self.counts[item]) {
                            if (bits != 0xffff) return try std.fmt.bufPrint(&self.msg, "ring {d} unwritten {d}: 0x{x:0>4}", .{ item, i, bits });
                            continue;
                        }
                        const v = (if (values) self.y else self.x)[(off + row) * w + j % w];
                        if (try self.checkExact16(self.k, got, i, if (values) v else kit.round(self.k, v))) |e| return e;
                    }
                    off += self.counts[item];
                }
                return null;
            },
            .dyn_conv_rms => {
                const got_h = try self.arena.allocator().dupe(u8, try self.rig.bytes(self.out[0], s.rows * s.k * 2));
                const got_x = try self.rig.bytes(self.out[1], s.rows * s.k * 2);
                const h_row = try self.arena.allocator().alloc(f64, s.k);
                for (0..s.rows) |t| {
                    for (0..s.k) |ch| {
                        h_row[ch] = self.convVal(t, ch);
                        if (try self.checkExact16(.bf16, got_h, t * s.k + ch, h_row[ch])) |e| return e;
                    }
                    if (try self.checkRmsRow(got_x, h_row, t)) |e| return e;
                }
                return null;
            },
            .dyn_conv_mask_rms => {
                const out_rows = (s.rows / block) * (block - 1);
                const got_x = try self.rig.bytes(self.out[0], out_rows * s.k * 2);
                const h_row = try self.arena.allocator().alloc(f64, s.k);
                for (0..out_rows) |out_r| {
                    const t = (out_r / (block - 1)) * block + 1 + (out_r % (block - 1));
                    for (0..s.k) |ch| h_row[ch] = self.convVal(t, ch);
                    if (try self.checkRmsRow(got_x, h_row, out_r)) |e| return e;
                }
                return null;
            },
            .qk_rope => {
                if (try self.checkQk(try self.rig.bytes(self.out[0], s.rows * heads * hd * 4), self.x, self.w, heads)) |e| return e;
                return self.checkQk(try self.rig.bytes(self.out[1], s.rows * kv_heads * hd * 4), self.y, self.w2, kv_heads);
            },
            .chain_probs => return self.checkChain(),
            .rms => unreachable,
        }
    }

    fn checkExact16(self: *Fused, k: kit.Kind, got: []const u8, i: usize, want: f64) !?[]const u8 {
        const bits = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
        const v = kit.get(k, got, i);
        if (std.math.isNan(want) and std.math.isNan(v)) return null;
        var b: [2]u8 = undefined;
        kit.put(k, &b, 0, want);
        if (std.mem.readInt(u16, &b, .little) == bits) return null;
        return try std.fmt.bufPrint(&self.msg, "output {d} is {e} (0x{x:0>4}), want {e}", .{ i, v, bits, want });
    }

    fn checkQk(self: *Fused, got: []const u8, src: []const f64, w: []const f32, n_heads: usize) !?[]const u8 {
        var normed: [hd]f64 = undefined;
        for (0..self.shape.rows) |r| {
            const p: f64 = @floatFromInt(self.pos[r]);
            for (0..n_heads) |h| {
                const base = (r * n_heads + h) * hd;
                var ss: f64 = 0;
                for (0..hd) |j| ss += src[base + j] * src[base + j];
                const inv = 1.0 / @sqrt(ss / @as(f64, hd) + eps);
                for (0..hd) |j| normed[j] = kit.round(.bf16, src[base + j] * inv * w[j]);
                for (0..64) |j| {
                    const ang = p * (1.0 / std.math.pow(f64, @as(f64, theta), @as(f64, @floatFromInt(j)) / 64.0));
                    const sn = @sin(ang);
                    const cs = @cos(ang);
                    const x0 = normed[j];
                    const x2 = normed[j + 64];
                    for ([2]f64{ kit.round(.bf16, x0 * cs - x2 * sn), kit.round(.bf16, x0 * sn + x2 * cs) }, [2]usize{ base + j, base + j + 64 }) |want, idx| {
                        const gv: f64 = @as(f32, @bitCast(std.mem.readInt(u32, got[4 * idx ..][0..4], .little)));
                        if (!std.math.isFinite(want)) {
                            if (try self.checkSpecial(gv, want, "qk", idx)) |e| return e;
                            continue;
                        }
                        if (!(@abs(gv - want) <= 2.0 * (0x1p-8 * @abs(want)) + 1e-3 * (@abs(x0) + @abs(x2)) + 1e-5)) return try std.fmt.bufPrint(&self.msg, "qk {d}: got {e}, want {e}", .{ idx, gv, want });
                    }
                }
            }
        }
        return null;
    }

    fn checkChain(self: *Fused) !?[]const u8 {
        const s = self.shape;
        const total = s.rows * chain_per;
        const a = self.arena.allocator();
        const ids_b = try a.dupe(u8, try self.rig.bytes(self.out[0], total * 4));
        const probs_b = try a.dupe(u8, try self.rig.bytes(self.out[1], total * 8));
        const st_b = try self.rig.bytes(self.out[2], s.rows * 4);
        for (0..s.rows) |st_i| {
            const st = std.mem.readInt(u32, st_b[4 * st_i ..][0..4], .little);
            const fail_step: usize = if (self.fill == .nonfinite) (if (st_i == 0) 0 else if (st_i == 1 and chain_per > 3) 3 else chain_per) else chain_per;
            const want_st: u32 = if (fail_step < chain_per) @intCast(fail_step + 1) else 0;
            if (st != want_st) return try std.fmt.bufPrint(&self.msg, "chain stream {d} status {d}, want {d}", .{ st_i, st, want_st });
            var pred = self.frame_ids[st_i * block];
            for (0..fail_step) |r| {
                const row = st_i * chain_per + r;
                var scores: [20]f32 = undefined;
                var best = -std.math.inf(f32);
                var best_j: usize = 0;
                for (0..s.k) |j| {
                    const cid = self.top_ids[row * s.k + j];
                    var dot: f32 = 0;
                    for (0..s.n) |k| {
                        const ph: f32 = @as(f32, @floatCast(self.pred_book[pred * s.n + k])) * @as(f32, @floatCast(self.hp[row * s.n + k]));
                        dot += ph * @as(f32, @floatCast(self.succ_book[cid * s.n + k]));
                    }
                    scores[j] = @as(f32, @floatCast(self.top_vals[row * s.k + j])) + dot;
                    if (scores[j] > best) {
                        best = scores[j];
                        best_j = j;
                    }
                }
                var sum: f64 = 0;
                for (0..s.k) |j| sum += @exp(@as(f64, scores[j] - best));
                const want_id = self.top_ids[row * s.k + best_j];
                const got_id = std.mem.readInt(u32, ids_b[4 * row ..][0..4], .little);
                const got_p: f64 = @bitCast(std.mem.readInt(u64, probs_b[8 * row ..][0..8], .little));
                if (got_id != want_id) return try std.fmt.bufPrint(&self.msg, "chain row {d}: id {d}, want {d}", .{ row, got_id, want_id });
                if (!(@abs(got_p - 1.0 / sum) <= 1e-4)) return try std.fmt.bufPrint(&self.msg, "chain row {d}: prob {e}, want {e}", .{ row, got_p, 1.0 / sum });
                pred = want_id;
            }
        }
        return null;
    }
};

test "draft_fused servedOn admits wave32 RDNA and refuses wave64 gfx942" {
    try std.testing.expect(!servedOn("gfx942"));
    for ([_][]const u8{ "gfx1030", "gfx1100", "gfx1151", "gfx1201" }) |arch| try std.testing.expect(servedOn(arch));
}

test "draft_fused single-wave stride-32 RMS order preserves the D=256 witness sum" {
    var x: [256]f32 = @splat(0);
    x[0] = 1.0;
    x[32] = 0x1p-12;
    x[96] = 0x1p-12;
    var sum: f32 = 0;
    for (0..8) |k| sum += x[k * 32] * x[k * 32];
    try std.testing.expectEqual(@as(f32, 0x1.000000p+0), sum);
}
