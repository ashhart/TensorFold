//! NemoChonk DSA decode under the contract: direct MQA, split-K attend, and the merge.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const controls = @import("metal_nemochonk_dsa_controls.zig");
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");
const ref = contract.nemochonk_dsa_ref;

const D = ref.head_dim;
const H = ref.heads;
const Ctl = controls.Ctl;
/// A row's fused Q, K and V, as serving lays it out without the indexer's.
const qkv_stride = H * D + 2 * D;

pub const Probe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: rig_.Rig,
    kind: ref.Kind,
    ctl: Ctl,
    pipe: mtl.Pipeline,
    call: ref.Call,
    fill: g.Fill = .random,
    q: []f32 = &.{},
    kv: []f32 = &.{},
    q_ref: rig_.Ref = undefined,
    kv_ref: rig_.Ref = undefined,
    rows_ref: rig_.Ref = undefined,
    idx_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,
    partial_ref: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: ref.Kind, ctl: Ctl) !Probe {
        const text = try controls.source(a, kind, ctl);
        defer a.free(text);
        return .{
            .a = a,
            .arena = .init(a),
            .rig = .{ .a = a, .device = device, .queue = queue },
            .kind = kind,
            .ctl = ctl,
            .pipe = try rig_.pipeline(device, text, controls.symbol(kind)),
            .call = .{ .kind = kind, .rows = 1, .context = 1, .splits = 1 },
        };
    }

    pub fn deinit(self: *Probe) void {
        self.pipe.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = g.hooks(Probe);

    pub fn kernel(self: *Probe) g.Kernel {
        return .{ .ctx = self, .vt = &vt, .control = controls.gate(self.ctl), .spec = .{
            .name = controls.label(self.kind, self.ctl),
            .accum = .f32,
            .depth = if (self.kind == .merge) ref.mergeDepth else ref.depth,
            .ops = 8,
            .out = if (self.kind == .attend) .f32 else .bf16,
            .tiles = .{ .{ .size = 1 }, .{ .size = H * D, .step = H * D, .min = H * D }, .{ .size = ref.topk } },
            .served = served(self.kind),
        } };
    }

    pub fn count(self: *Probe) usize {
        return ref.count(self.call);
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!admitted(self.kind, shape)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.fill = fill;
        self.call = .{
            .kind = self.kind,
            .rows = shape.rows,
            .context = shape.k,
            .splits = if (self.kind == .direct) 1 else ref.splitCount(shape.k),
            .slots = if (fill == .nonfinite) shape.rows else @min(shape.rows, 2),
        };
        const a = self.arena.allocator();
        self.q = try a.alloc(f32, shape.rows * qkv_stride);
        self.kv = try a.alloc(f32, self.call.slots * shape.k * ref.kv_elems);
        if (fill == .stress) ref.stressAttention(self.q, self.kv) else {
            var prng = std.Random.DefaultPrng.init(seed);
            for ([_][]f32{ self.q, self.kv }) |buf| for (buf) |*v| {
                v.* = c.fromBf16(c.toBf16(prng.random().float(f32) * 4 - 2));
            };
        }
        if (self.kind == .merge) return self.prepareMerge(a);
        if (fill == .nonfinite) plantAttention(self.q, self.kv, shape.k);
        self.q_ref = try self.bf16Input(a, self.q);
        self.kv_ref = try self.bf16Input(a, self.kv);
        const meta = try a.alloc([2]u32, shape.rows);
        for (meta, 0..) |*m, r| m.* = .{ @intCast(r % self.call.slots), @intCast(shape.k - 1) };
        self.rows_ref = try self.rig.input(std.mem.sliceAsBytes(meta));
        const idx = try a.alloc(u32, shape.rows * ref.topk);
        for (idx, 0..) |*x, i| x.* = @intCast(ref.selected(shape.k, i / ref.topk, i % ref.topk));
        self.idx_ref = try self.rig.input(std.mem.sliceAsBytes(idx));
        self.out_ref = try self.rig.output(self.count() * c.size(if (self.kind == .attend) .f32 else .bf16));
        return true;
    }

    fn bf16Input(self: *Probe, a: std.mem.Allocator, values: []const f32) !rig_.Ref {
        const bits = try a.alloc(u16, values.len);
        for (bits, values) |*b, v| b.* = c.toBf16(v);
        return self.rig.input(std.mem.sliceAsBytes(bits));
    }

    /// The merge's input: the attend pass's own partials in fp32, or the fixture that tells the accumulators apart.
    fn prepareMerge(self: *Probe, a: std.mem.Allocator) !bool {
        const partial = try a.alloc(f32, self.call.rows * H * self.call.splits * ref.partial_stride);
        if (self.fill == .stress) ref.stressMerge(partial) else {
            var attend = self.call;
            attend.kind = .attend;
            var one: [ref.partial_stride]f64 = undefined;
            for (0..partial.len / ref.partial_stride) |i| {
                const head = i / self.call.splits;
                const range = ref.splitRange(attend, i % self.call.splits);
                ref.attendHead(self.q, self.kv, attend, head / H, head % H, range.beg, range.end, .f32, .strided, &one, null);
                for (partial[i * ref.partial_stride ..][0..ref.partial_stride], one) |*x, v| x.* = @floatCast(v);
            }
            if (self.fill == .nonfinite) plantMerge(partial, self.call.splits);
        }
        self.partial_ref = try self.rig.input(std.mem.sliceAsBytes(partial));
        self.out_ref = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *Probe) !void {
        const pass = self.rig.begin();
        const e = pass.e;
        const rows = self.call.rows;
        e.setPipeline(self.pipe);
        if (self.kind == .merge) {
            e.setBuffer(self.partial_ref.buf, self.partial_ref.off, 0);
            e.setBuffer(self.out_ref.buf, self.out_ref.off, 1);
            e.setValue(self.args(), 2);
        } else {
            for ([_]rig_.Ref{ self.q_ref, self.kv_ref, self.rows_ref, self.idx_ref, self.out_ref }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(self.args(), 5);
        }
        e.dispatchGroups(switch (self.kind) {
            .direct => .{ .width = rows, .height = 1, .depth = 1 },
            .attend => .{ .width = self.call.splits, .height = rows, .depth = 1 },
            .merge => .{ .width = H, .height = rows, .depth = 1 },
        }, .{ .width = 256, .height = 1, .depth = 1 });
        try self.rig.finish(pass);
    }

    fn args(self: *const Probe) Args {
        return .{ .rows = @intCast(self.call.rows), .slot_keys = @intCast(self.call.context), .splits = @intCast(self.call.splits) };
    }

    pub fn reference(self: *Probe, want: []f64, err: []f64) !void {
        try self.compute(.none, .sequential, want, err);
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.compute(acc, order, out, null);
    }

    /// The derived fp32 error plus the store's rounding; gate 4's inputs keep the exact-sum bound.
    pub fn bounds(self: *Probe, want: []const f64, err: []const f64, allow: []f64) !void {
        if (self.fill == .stress) return;
        const unit: f64 = if (self.kind == .attend) 0x1p-24 else 0x1p-8;
        const floor: f64 = if (self.kind == .attend) 0x1p-149 else 0x1p-133;
        for (allow, want, err) |*l, w, e| l.* = if (std.math.isFinite(w)) e + unit * (@abs(w) + e) + floor else floor;
    }

    fn compute(self: *Probe, acc: c.Accum, order: g.Order, want: []f64, err: ?[]f64) !void {
        const cl = self.call;
        const per: usize = if (self.kind == .attend) ref.partial_stride else D;
        const splits: usize = if (self.kind == .attend) cl.splits else 1;
        const held: []f64 = if (self.kind == .merge) try self.a.alloc(f64, cl.splits * ref.partial_stride) else &.{};
        defer self.a.free(held);
        for (0..cl.rows * H * splits) |i| {
            const head = i / splits;
            const out = want[i * per ..][0..per];
            const e = if (err) |x| x[i * per ..][0..per] else null;
            if (self.kind == .merge) {
                const raw = self.rig.bytes(self.partial_ref, (head + 1) * held.len * 4)[head * held.len * 4 ..];
                for (held, 0..) |*v, j| v.* = c.read(.f32, raw, j);
                ref.mergeHead(held, cl.splits, acc, order, out, e);
            } else {
                const range = ref.splitRange(cl, i % splits);
                ref.attendHead(self.q, self.kv, cl, head / H, head % H, range.beg, range.end, acc, order, out, e);
            }
        }
    }
};

/// NaN and both infinities, alone and mixed: row 0 in Q by head, rows 1 to 3 in their slot's K, row 4 in its slot's V.
fn plantAttention(q: []f32, kv: []f32, context: usize) void {
    const inf = std.math.inf(f32);
    q[0] = std.math.nan(f32);
    q[2 * D + 3] = inf;
    q[4 * D + 3] = -inf;
    q[6 * D + 3] = inf;
    q[6 * D + 9] = -inf;
    const slot = context * ref.kv_elems;
    const key = ref.kv_elems;
    kv[slot + key + 3] = inf;
    kv[2 * slot + key + 3] = -inf;
    kv[3 * slot + key + 3] = inf;
    kv[3 * slot + key + 9] = -inf;
    const v = kv[4 * slot + D ..];
    v[key + 5] = inf;
    v[2 * key + 6] = -inf;
    v[key + 7] = inf;
    v[2 * key + 7] = -inf;
}

/// Row 0's heads take one fault each: a value NaN, +inf, -inf or both infinities, then a maximum of +inf and of -inf.
fn plantMerge(partial: []f32, splits: usize) void {
    const inf = std.math.inf(f32);
    const head = splits * ref.partial_stride;
    partial[0] = std.math.nan(f32);
    partial[head + 1] = inf;
    partial[2 * head + 2] = -inf;
    partial[3 * head + 3] = inf;
    partial[3 * head + ref.partial_stride + 3] = -inf;
    partial[4 * head + D] = inf;
    partial[5 * head + D] = -inf;
}

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,
    long: ?*@import("metal_nemochonk_dsa_long.zig").Suite = null,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue, .kernels = kernels };
        errdefer s.destroy();
        for (std.enums.values(ref.Kind)) |kind| for (std.enums.values(Ctl)) |ctl| {
            if (controls.applies(kind, ctl)) try s.add(kind, ctl, only);
        };
        s.long = try @import("metal_nemochonk_dsa_long.zig").Suite.create(a, device, queue, kernels, only);
        return s;
    }

    pub fn destroy(s: *Suite) void {
        if (s.long) |l| l.destroy();
        for (s.probes.items) |probe| {
            probe.deinit();
            s.a.destroy(probe);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }

    fn add(s: *Suite, kind: ref.Kind, ctl: Ctl, only: ?[]const u8) !void {
        const name = controls.label(kind, ctl);
        if (only) |text| if (std.mem.indexOf(u8, name, text) == null) return;
        const probe = try s.a.create(Probe);
        errdefer s.a.destroy(probe);
        probe.* = try Probe.init(s.a, s.device, s.queue, kind, ctl);
        errdefer probe.deinit();
        try contract.register(s.a, &s.probes, s.kernels, probe, probe.kernel());
    }
};

fn shapeOf(rows: usize, context: usize) c.Shape {
    return .{ .rows = rows, .n = H * D, .k = context };
}

fn served(kind: ref.Kind) []const c.Shape {
    return switch (kind) {
        .direct => comptime &.{ shapeOf(8, 8), shapeOf(1, 1), shapeOf(1, 64), shapeOf(4, 32), shapeOf(1, 2048), shapeOf(2, 3000) },
        .attend, .merge => comptime &.{ shapeOf(8, 65), shapeOf(1, 65), shapeOf(2, 128), shapeOf(1, 256), shapeOf(1, 257), shapeOf(2, 3000) },
    };
}

fn admitted(kind: ref.Kind, shape: c.Shape) bool {
    if (shape.n != H * D or shape.rows == 0 or shape.k == 0) return false;
    return kind == .direct or shape.k > 64;
}

const Args = extern struct {
    rows: u32,
    slot_keys: u32,
    topk: u32 = ref.topk,
    use_sparse: u32 = 1,
    splits: u32,
    qkv_stride: u32 = qkv_stride,
    has_ix: u32 = 0,
    row_base: u32 = 0,
    scores_stride: u32 = 0,
    n_heads: u32 = H,
    ix_heads: u32 = 4,
    ix_w_scale: f32 = 0.04419417382415922,
};
