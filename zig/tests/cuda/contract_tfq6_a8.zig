//! TFQ v6's A8 X ahead under the contract: the two prepasses and the batched A8 MoE kernels reading them.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const staged = @import("tfq6_a8_staged_tests.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const tfq6 = cuda.tfq6_format;
const moe = cuda.tfq6.moe_rt;

const experts = 12;
const ids = experts + 2; // the two past `experts` are picked as -1, a skipped rank's slots
const topk = 10;
const max_width = 16 * 128; // launchMoe runs the prepass at widths of at most 16 blocks

/// gate's and up's X and the gate/up kernel: rows, n inter, k dims; down's act and kernel swap n and k.
const up_side = [_]c.Shape{ .{ .rows = 7, .n = 2048, .k = 2048 }, .{ .rows = 1, .n = 384, .k = 2048 }, .{ .rows = 40, .n = 2048, .k = 256 }, .{ .rows = 1024, .n = 2048, .k = 2048 } };
const down_side = [_]c.Shape{ .{ .rows = 7, .n = 2048, .k = 2048 }, .{ .rows = 1, .n = 2048, .k = 384 }, .{ .rows = 40, .n = 256, .k = 2048 }, .{ .rows = 1024, .n = 2048, .k = 2048 } };
const blocks: c.Tile = .{ .size = 128, .step = 128, .min = 128 };

const xq_rule = "codes and scales are the host's to the byte: a NaN in a block gives codes 0 and scale 0, an infinity codes 0 and an infinite scale";
const ahead_rule = "the bytes of the same kernel with X quantized in its loop, an infinity in X making some outputs NaN";

/// gate's and up's X ahead, down's act ahead, and the two kernels reading them.
pub const Op = enum { pf, xq, gu, down };

fn noDepth(_: c.Shape) usize {
    return 0;
}

const names = [_][]const u8{
    "cuda tfq6 moe tf_tfq6_moe_prep_x_a8_pf gate's and up's X (bf16)",   "cuda tfq6 moe tf_tfq6_moe_prep_x_a8_pf gate's and up's X (f32)",
    "cuda tfq6 moe tf_tfq6_moe_a8_xq down's act (bf16)",                 "cuda tfq6 moe tf_tfq6_moe_a8_xq down's act (f32)",
    "cuda tfq6 moe tf_tfq6_moe_gu_swiglu_a8_batched, X ahead (bf16)",    "cuda tfq6 moe tf_tfq6_moe_gu_swiglu_a8_batched, X ahead (f32)",
    "cuda tfq6 moe tf_tfq6_moe_down_a8_batched, act ahead (bf16)",       "cuda tfq6 moe tf_tfq6_moe_down_a8_batched, act ahead (f32)",
    "control: tf_tfq6_moe_prep_x_a8_pf quantizes up's X with gate's su", "control: tf_tfq6_moe_a8_xq quantizes down's act without its su",
    "control: tfq6 moe gate/up reads its X's regions left unwritten",    "control: tfq6 moe down reads its act's regions left unwritten",
};

/// The prepasses: their codes and scales are the output, held to the host's.
fn ahead(op: Op) bool {
    return op == .pf or op == .xq;
}

pub fn spec(op: Op, f32_io: bool, control: bool) c.Spec {
    const i: usize = @backingInt(op);
    const served: []const c.Shape = if (op == .xq or op == .down) &down_side else &up_side;
    return .{
        .name = names[if (control) 8 + i else 2 * i + @intFromBool(f32_io)],
        .accum = .none,
        .depth = noDepth,
        .out = if (ahead(op)) .raw else if (f32_io) .f32 else .bf16,
        .replaces = switch (op) {
            .pf, .xq => null,
            .gu => "tf_tfq6_moe_gu_swiglu_a8_batched with X quantized in its loop",
            .down => "tf_tfq6_moe_down_a8_batched with act quantized in its loop",
        },
        .nan = .{ .stated = if (ahead(op)) xq_rule else ahead_rule },
        .tiles = if (control) .{ .{}, .{}, .{} } else .{ .{ .size = 16, .step = 1, .min = 1 }, blocks, blocks },
        .served = if (control) served[0..1] else served,
    };
}

/// One call on a random A8 shard of `experts` experts at top `topk`: the prepass's codes and scales, or act or ey.
pub const Case = struct {
    variant: Variant = .base,
    rig: rig_.Rig,
    k: *const cuda.tfq6.Kernels,
    op: Op,
    f32_io: bool,
    control: bool,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    pairs: u32 = 0,
    l: moe.MoeLayer = undefined,
    x: u64 = 0,
    picks: u64 = 0,
    batch: u64 = 0,
    out: u64 = 0,
    base: u64 = 0, // the replaced kernel's output
    q: [4]u64 = .{ 0, 0, 0, 0 }, // gate's codes and scales, then up's (down's act: the first two)
    act_mode: tfq6.MoeActMode = .swiglu_plain,
    p0: f32 = 0,
    p1: f32 = 0,
    host_x: []f32 = &.{},
    host_picks: []i32 = &.{},
    metas: []tfq6.ExpertMeta = &.{},
    susv: []u16 = &.{},
    msg: [192]u8 = undefined,

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        var description = spec(self.op, self.f32_io, self.control);
        if (self.variant != .base) {
            description.name = switch (self.variant) {
                .base => unreachable,
                .down32 => if (self.control) "control: tfq6 tile down, no act" else "cuda tfq6 moe tf_tfq6_moe_down_a8_32",
                .strip => if (self.downSide())
                    (if (self.control) "control: tfq6 strip down, no act" else "cuda tfq6 moe tf_tfq6_moe_down_a8_strip_32")
                else if (self.control) "control: tfq6 strip GU, no X" else "cuda tfq6 moe tf_tfq6_moe_gu_a8_strip_32",
            };
            if (self.downSide()) description.out = .f32;
            if (!self.control) description.tiles[0].size = 32;
        }
        return .{ .spec = description, .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    fn width(self: *const Case) usize {
        return self.shape.k;
    }

    fn downSide(self: *const Case) bool {
        return self.op == .xq or self.op == .down;
    }

    fn live(self: *const Case, p: usize) bool {
        return self.host_picks[p] >= 0 and self.host_picks[p] < experts;
    }

    fn elem(self: *const Case) usize {
        return if (self.f32_io or (self.variant != .base and self.downSide())) 4 else 2;
    }

    /// The prepass's regions: two (gate's and up's) for pf, one (down's) for xq.
    fn regions(self: *const Case) usize {
        return if (self.op == .pf) 2 else 1;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        const down = self.downSide();
        const dims: u32 = @intCast(if (down) shape.n else shape.k);
        const inter: u32 = @intCast(if (down) shape.k else shape.n);
        if (shape.rows == 0 or dims % 128 != 0 or inter % 128 != 0 or dims == 0 or inter == 0 or dims > max_width or inter > max_width) return false;
        const a = self.arena.allocator();
        const r = &self.rig;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const gpa = r.gpu.gpa;
        const bytes = try staged.shard(experts, gpa, rng, .{ .dims = dims, .inter = inter }, @intCast(3 + seed % 10), self.control or (seed >> 8) & 1 == 0);
        defer gpa.free(bytes);
        var comp = try moe.compactMoeSlice(gpa, try tfq6.validateTfp6Shard(bytes), experts, dims, inter, 0, experts);
        defer comp.deinit(gpa);
        self.metas = try a.dupe(tfq6.ExpertMeta, comp.metas);
        // the prepasses' controls run on metas of their own: up's su read at gate's (pf), down's su dropped (xq)
        const served = try a.dupe(tfq6.ExpertMeta, comp.metas);
        if (self.control) for (served) |*m| switch (self.op) {
            .pf => {
                m.up_su_off = m.gate_su_off;
                m.flags = (m.flags & ~@as(u32, 4)) | ((m.flags & 1) << 2);
            },
            .xq => m.flags &= ~@as(u32, 16),
            .gu, .down => {},
        };
        self.susv = try a.alloc(u16, comp.su_sv.len / 2);
        @memcpy(std.mem.sliceAsBytes(self.susv), comp.su_sv);
        self.l = .{ .words = try r.input(comp.words), .scales = try r.input(comp.scales), .su_sv = try r.input(comp.su_sv), .metas = try r.input(std.mem.sliceAsBytes(served)), .dims = dims, .inter = inter, .experts = experts, .total_experts = experts, .has_gate = comp.has_gate, .prefers_a8 = comp.prefers_a8 };
        if (!comp.prefers_a8) return error.Tfq6ShardNotA8;

        self.pairs = @intCast(shape.rows * topk);
        self.host_picks = try a.alloc(i32, self.pairs);
        for (0..shape.rows) |row| {
            const pick = self.host_picks[row * topk ..][0..topk];
            var n: usize = 0;
            while (n < topk) {
                const e: i32 = @intCast(rng.uintLessThan(u32, ids));
                if (std.mem.indexOfScalar(i32, pick[0..n], e) == null) {
                    pick[n] = e;
                    n += 1;
                }
            }
            for (pick) |*e| if (e.* >= experts) {
                e.* = -1;
            };
        }
        // X: token rows for gate and up, a pair's act row for down
        const xrows: usize = if (down) self.pairs else shape.rows;
        self.host_x = try a.alloc(f32, xrows * self.width());
        for (self.host_x) |*v| v.* = rng.float(f32) * 2 - 1;
        if (fill == .nonfinite) {
            const planted = [3]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
            var at: usize = 0;
            for (0..xrows) |row| if (at < 3 and (!down or self.live(row))) {
                self.host_x[row * self.width() + 3 + 2 * at] = planted[at];
                at += 1;
            };
        }
        if (self.f32_io) self.x = try r.input(std.mem.sliceAsBytes(self.host_x)) else {
            const h = try a.alloc(u16, self.host_x.len);
            for (h, self.host_x) |*o, *v| {
                o.* = c.toBf16(v.*);
                v.* = c.fromBf16(o.*);
            }
            self.x = try r.input(std.mem.sliceAsBytes(h));
        }
        self.picks = try r.input(std.mem.sliceAsBytes(self.host_picks));
        const nbc = self.width() / 128;
        if (ahead(self.op)) {
            for (0..2 * self.regions()) |i| self.q[i] = try r.output(if (i % 2 == 0) self.pairs * self.width() else self.pairs * nbc * 4);
            return true;
        }
        self.act_mode = @fromBackingInt(@intCast(@as(u32, @intCast(seed % 3))));
        self.p0 = if (self.act_mode == .swiglu_plain) 0 else if (self.act_mode == .swiglu_clamp) 6 else 4;
        self.p1 = if (self.act_mode == .swiglu_softcap) 25 else 0;
        self.batch = try r.scratch(try moe.batchScratchBytes(self.pairs));
        for (&self.q, 0..) |*v, i| v.* = try r.scratch(if (i % 2 == 0) self.pairs * self.width() else self.pairs * nbc * 4);
        self.out = try r.output(self.outLen());
        self.base = try r.scratch(self.outLen());
        return true;
    }

    fn outLen(self: *const Case) usize {
        return self.count() * self.elem();
    }

    pub fn count(self: *const Case) usize {
        return self.pairs * (if (ahead(self.op)) self.regions() * self.width() else self.shape.n);
    }

    fn flags(self: *const Case) u32 {
        if (self.variant != .base and self.downSide()) return 2;
        return if (self.f32_io) 7 else 0; // fp32 x, ey and act
    }

    /// The prepass alone: gate's and up's X (pf) or down's act (xq) into `q`'s regions.
    fn prepass(self: *Case, q: [4]u64) !void {
        const k = self.k;
        const s = self.rig.s;
        if (self.op == .pf or self.op == .gu)
            return moe.launchPrepXA8Pf(k, s, self.l, self.x, self.picks, q[0], q[1], q[2], q[3], self.shape.rows, topk, topk, self.width(), self.f32_io);
        try moe.launchA8Xq(k, s, self.l, self.x, self.f32_io, self.picks, topk, topk, q[0], q[1], self.pairs);
    }

    /// The bucketed call: with `do_ahead`, the prepass fills its regions first; `use` binds them to the kernel.
    fn call(self: *Case, out: u64, do_ahead: bool, use: bool) !void {
        const k = self.k;
        const s = self.rig.s;
        const l = self.l;
        const rows: u32 = @intCast(self.shape.rows);
        if (use and self.variant != .base) {
            const slots32 = self.batch + try moe.tilesRegionBytes(self.pairs);
            const b = try moe.tile.Batch.make(k, s, l, self.picks, rows, topk, topk, self.batch, slots32);
            if (do_ahead) try self.prepass(self.q);
            if (self.variant == .down32) return b.down(s, k.moe_down_a8_32, l, self.q[0], self.q[1], out, topk, topk, true);
            const f = try moe.tile.Functions.load(k);
            if (self.op == .gu) return b.gu(s, f.gu, l, self.q, out, self.act_mode, self.p0, self.p1);
            return b.down(s, f.down, l, self.q[0], self.q[1], out, topk, topk, true);
        }
        const mt = try moe.maxTiles(rows, topk, experts, moe.tile_bm_prefill);
        const slots = self.batch + try moe.tilesRegionBytes(self.pairs);
        try moe.launchBucketTokens(k, s, self.picks, self.batch, slots, rows, topk, topk, experts, moe.tile_bm_prefill, mt);
        const q: [4]u64 = if (use) self.q else .{ 0, 0, 0, 0 };
        if (do_ahead) try self.prepass(q);
        if (self.op == .gu) {
            var a: cuda.Args = .{};
            inline for (.{ l.words, l.scales, l.su_sv, l.metas, self.x, self.batch, slots, out }) |v| a.add(v);
            inline for (.{ l.dims, l.inter, l.experts, @as(u32, topk), l.dims, @as(u32, @backingInt(self.act_mode)) }) |v| a.add(@as(u32, v));
            a.add(self.p0);
            a.add(self.p1);
            a.add(self.flags());
            for (q) |v| a.add(v);
            return cuda.launch.launch(k.moe_gu_a8_batched, .{ .grid = .{ .x = mt, .y = l.inter >> 7 }, .block = .{ .x = 256 } }, s, &a);
        }
        var d: cuda.Args = .{};
        inline for (.{ l.words, l.scales, l.su_sv, l.metas, self.x, self.batch, slots, out }) |v| d.add(v);
        inline for (.{ l.dims, l.inter, l.experts, @as(u32, topk), @as(u32, topk), self.flags() }) |v| d.add(@as(u32, v));
        d.add(q[0]);
        d.add(q[1]);
        return cuda.launch.launch(k.moe_down_a8_batched, .{ .grid = .{ .x = mt, .y = l.dims >> 7 }, .block = .{ .x = 256 } }, s, &d);
    }

    /// Served order: the prepass alone (a control: planted metas), or it then the kernel (a control: no prepass).
    pub fn run(self: *Case) !void {
        if (ahead(self.op)) try self.prepass(self.q) else try self.call(self.out, !self.control, true);
        try self.rig.s.synchronize();
    }

    /// The same kernel on the same inputs with X quantized in its loop, into a poisoned output of its own.
    pub fn replaced(self: *Case) ![]const u8 {
        const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.base, .len = self.outLen() };
        try b.fill8(0xff, self.rig.s.handle);
        try self.call(self.base, false, false);
        return self.rig.bytes(self.base, self.outLen());
    }

    /// Bytes a region takes: its codes, then its scales.
    fn regionLen(self: *const Case) usize {
        return self.pairs * (self.width() + self.width() / 128 * 4);
    }

    /// Prepass regions matching tfq6_common.cuh per pair (own su or none); skipped pairs remain 0xff.
    fn expected(self: *Case) ![]u8 {
        const w = self.width();
        const nbc = w / 128;
        const per = self.regionLen();
        const want = try self.arena.allocator().alloc(u8, self.regions() * per);
        @memset(want, 0xff);
        const bits: []const u32 = if (self.op == .pf) &.{ 1, 4 } else &.{16};
        for (bits, 0..) |bit, j| {
            const at = want[j * per ..][0..per];
            for (0..self.pairs) |p| if (self.live(p)) {
                const m = self.metas[@intCast(self.host_picks[p])];
                const off = switch (bit) {
                    1 => m.gate_su_off,
                    4 => m.up_su_off,
                    else => m.down_su_off,
                };
                const row = if (self.op == .pf) p / topk else p;
                for (0..nbc) |bc| {
                    var v: [128]f32 = undefined;
                    for (&v, 0..) |*o, i| {
                        const col = bc * 128 + i;
                        const xv = self.host_x[row * w + col];
                        o.* = if (m.flags & bit != 0) xv * @as(f32, @floatCast(@as(f16, @bitCast(self.susv[off + col])))) else xv;
                    }
                    const sc = quantBlock(&v, at[p * w + bc * 128 ..][0..128]);
                    std.mem.writeInt(u32, at[self.pairs * w + (p * nbc + bc) * 4 ..][0..4], @bitCast(sc), .little);
                }
            };
        }
        return want;
    }

    /// Gates 1 and 3 (prepasses) and 1 (the kernels reading them): the bytes; at gate 1, a non-finite live output.
    pub fn check(self: *Case, at: g.Gate) !?[]const u8 {
        const gpa = self.rig.gpu.gpa;
        const got = try gpa.dupe(u8, try self.rig.outputBytes());
        defer gpa.free(got);
        const w = self.width();
        const nbc = w / 128;
        const per = self.regionLen();
        if (ahead(self.op)) {
            const want = try self.expected();
            if (std.mem.indexOfDiff(u8, got, want)) |i| {
                const what = if (self.op == .xq) "down's act" else if (i < per) "gate's X" else "up's X";
                const j = i % per;
                if (j < self.pairs * w) return std.fmt.bufPrint(&self.msg, "{s}: pair {d} code {d} is 0x{x:0>2}, the host gives 0x{x:0>2}", .{ what, j / w, j % w, got[i], want[i] }) catch "a code differs";
                const b = (j - self.pairs * w) / 4;
                return std.fmt.bufPrint(&self.msg, "{s}: pair {d} block {d}'s scale differs from the host's", .{ what, b / nbc, b % nbc }) catch "a scale differs";
            }
        } else if (std.mem.indexOfDiff(u8, got, try self.replaced())) |i|
            return std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from X quantized in the loop", .{ i, got.len }) catch "bytes differ";
        if (at != .nonfinite) return null;
        var seen = [2]usize{ 0, 0 }; // finite, non-finite among the live pairs' outputs (the prepasses: their scales)
        const out: c.Elem = if (self.elem() == 4) .f32 else .bf16;
        for (0..self.pairs) |p| if (self.live(p)) {
            if (ahead(self.op)) {
                for (0..self.regions()) |j| for (0..nbc) |i| {
                    const v: f32 = @bitCast(std.mem.readInt(u32, got[j * per + self.pairs * w + (p * nbc + i) * 4 ..][0..4], .little));
                    seen[@intFromBool(!std.math.isFinite(v))] += 1;
                };
            } else for (0..self.shape.n) |i| {
                seen[@intFromBool(!std.math.isFinite(c.read(out, got, p * self.shape.n + i)))] += 1;
            }
        };
        if (seen[0] == 0 or seen[1] == 0) return "the planted values give no mix of finite and non-finite outputs";
        return null;
    }

    /// Never asked: gates 1 and 3 compare bytes, and no sum is declared for gate 4.
    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.ExactByBytes;
    }
};

/// A block of 128, su applied, as tfq6_common.cuh's FWHT-128 and A8 quantization make its codes and scale.
pub fn quantBlock(v: *[128]f32, codes: *[128]u8) f32 {
    // the lanes' butterflies (element bits 4 to 64), then each lane's four (bits 1 and 2), then the scale
    for ([_]usize{ 4, 8, 16, 32, 64, 1, 2 }) |bit| for (0..128) |i| if (i & bit == 0) {
        const lo = v[i];
        v[i] = lo + v[i + bit];
        v[i + bit] = lo - v[i + bit];
    };
    // fmaxf's maximum drops a NaN; amax / 127 and its reciprocal round once each; a NaN product converts to 0
    var amax: f32 = std.math.nan(f32);
    for (v) |*x| {
        x.* *= 0.08838834764831845;
        if (!std.math.isNan(x.*)) amax = if (std.math.isNan(amax)) @abs(x.*) else @max(amax, @abs(x.*));
    }
    if (!(amax > 0)) {
        @memset(codes, 0);
        return 0;
    }
    const sc = amax / 127.0;
    const inv = 1.0 / sc;
    for (v, codes) |x, *q| {
        const p = x * inv;
        const r: f32 = if (std.math.isNan(p)) 0 else std.math.clamp(@as(f32, @floatCast(tfq6.rintF64(p))), -127, 127);
        q.* = @bitCast(@as(i8, @intFromFloat(r)));
    }
    return sc;
}

/// Each prepass and each kernel reading it in bf16 and fp32, then the four planted controls.
const cases = [_]struct { Op, bool, bool }{
    .{ .pf, false, false }, .{ .pf, true, false }, .{ .xq, false, false },   .{ .xq, true, false },
    .{ .gu, false, false }, .{ .gu, true, false }, .{ .down, false, false }, .{ .down, true, false },
    .{ .pf, false, true },  .{ .xq, true, true },  .{ .gu, true, true },     .{ .down, false, true },
};

const Variant = enum { base, strip, down32 };
const tiles = [_]struct { Op, Variant }{ .{ .gu, .strip }, .{ .down, .strip }, .{ .down, .down32 } };

pub const Set = struct {
    a: std.mem.Allocator,
    k: cuda.tfq6.Kernels,
    tests: [cases.len + 2 * tiles.len]Case,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.k = try cuda.tfq6.Kernels.load(gpu.d);
        errdefer self.k.unload();
        for (self.tests[0..cases.len], cases) |*t, x| t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &self.k, .op = x[0], .f32_io = x[1], .control = x[2], .arena = .init(a) };
        for (self.tests[cases.len..], 0..) |*t, i| t.* = .{
            .rig = .{ .gpu = gpu, .s = s },
            .k = &self.k,
            .op = tiles[i % tiles.len][0],
            .variant = tiles[i % tiles.len][1],
            .f32_io = false,
            .control = i >= tiles.len,
            .arena = .init(a),
        };
        errdefer for (&self.tests) |*t| t.deinit();
        for (&self.tests) |*t| try list.append(a, t.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.tests) |*t| t.deinit();
        self.k.unload();
        self.a.destroy(self);
    }
};
