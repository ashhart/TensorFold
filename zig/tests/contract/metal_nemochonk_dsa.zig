//! NemoChonk DSA decode under the contract: direct MQA, split-K attend, and the merge.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("nemochonk_metal");
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");
const ref = contract.nemochonk_dsa_ref;

const D = ref.head_dim;
const H = ref.heads;

pub const Ctl = enum { none, nan_dropped, last_key_dropped, fp16_dots, write_past };

pub const Probe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: rig_.Rig,
    kind: ref.Kind,
    ctl: Ctl,
    pipe: mtl.Pipeline,
    merge_pipe: ?mtl.Pipeline = null,
    shape: c.Shape = .{ .rows = 1, .n = H * D, .k = 1 },
    sparse: bool = false,
    splits: usize = 1,
    q: []f32 = &.{},
    kv: []f32 = &.{},
    idx: []u32 = &.{},
    q_ref: rig_.Ref = undefined,
    kv_ref: rig_.Ref = undefined,
    rows_ref: rig_.Ref = undefined,
    idx_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,
    partial_ref: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: ref.Kind, ctl: Ctl) !Probe {
        const text = try sourceFor(a, kind, ctl);
        defer a.free(text);
        const name = symbol(kind);
        var p: Probe = .{
            .a = a,
            .arena = .init(a),
            .rig = .{ .a = a, .device = device, .queue = queue },
            .kind = kind,
            .ctl = ctl,
            .pipe = try rig_.pipeline(device, text, name),
        };
        if (kind == .merge) p.merge_pipe = p.pipe;
        return p;
    }

    pub fn deinit(self: *Probe) void {
        self.pipe.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = g.hooks(Probe);

    pub fn kernel(self: *Probe) g.Kernel {
        const control: ?g.Gate = switch (self.ctl) {
            .none => null,
            .nan_dropped => .nonfinite,
            .last_key_dropped => .shapes,
            .fp16_dots => .sums,
            .write_past => .repeat,
        };
        return .{ .ctx = self, .vt = &vt, .control = control, .spec = .{
            .name = label(self.kind, self.ctl),
            .accum = .f32,
            .depth = if (self.kind == .merge) ref.mergeDepth else ref.depth,
            .ops = 8,
            .out = if (self.kind == .attend) .f32 else .bf16,
            .tiles = .{ .{ .size = 1 }, .{ .size = H * D, .step = H * D, .min = H * D }, .{ .size = 1, .step = 1, .min = 1 } },
            .served = served(self.kind),
            .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "Q and KV are bf16, so the QK dots cannot prove an fp16 or bf16 miss" },
        } };
    }

    pub fn count(self: *Probe) usize {
        return ref.count(self.call());
    }

    fn call(self: *const Probe) ref.Call {
        return .{
            .kind = self.kind,
            .rows = self.shape.rows,
            .keys = self.shape.k,
            .splits = self.splits,
            .sparse = self.sparse,
            .qkv_stride = H * D + 2 * D,
        };
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!admitted(self.kind, shape)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.sparse = shape.k >= 2048;
        self.splits = if (self.kind == .direct) 1 else splitCount(shape.k);
        const alloc = self.arena.allocator();
        const stride = H * D + 2 * D;
        self.q = try alloc.alloc(f32, shape.rows * stride);
        self.kv = try alloc.alloc(f32, shape.k * ref.kv_elems);
        self.idx = try alloc.alloc(u32, shape.rows * @max(shape.k, 1));
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        fillBuf(self.q, fill, rng);
        fillBuf(self.kv, fill, rng);
        roundBf16(self.q);
        roundBf16(self.kv);
        if (fill == .nonfinite and self.q.len > 0) self.q[0] = std.math.nan(f32);
        for (0..shape.rows) |r| {
            for (0..shape.k) |i| {
                self.idx[r * shape.k + i] = if (self.sparse) @intCast((i * 3 + r) % shape.k) else @intCast(i);
            }
        }
        const q_bits = try alloc.alloc(u16, self.q.len);
        for (q_bits, self.q) |*b, v| b.* = c.toBf16(v);
        self.q_ref = try self.rig.input(std.mem.sliceAsBytes(q_bits));
        const kv_bits = try alloc.alloc(u16, self.kv.len);
        for (kv_bits, self.kv) |*b, v| b.* = c.toBf16(v);
        self.kv_ref = try self.rig.input(std.mem.sliceAsBytes(kv_bits));
        const rows_meta = try alloc.alloc(u32, shape.rows * 2);
        for (0..shape.rows) |r| {
            rows_meta[r * 2] = 0;
            rows_meta[r * 2 + 1] = @intCast(shape.k - 1);
        }
        self.rows_ref = try self.rig.input(std.mem.sliceAsBytes(rows_meta));
        self.idx_ref = try self.rig.input(std.mem.sliceAsBytes(self.idx));
        if (self.kind == .attend) {
            self.partial_ref = try self.rig.output(self.count() * 4);
            self.out_ref = self.partial_ref;
        } else if (self.kind == .merge) {
            const partial = try alloc.alloc(f32, shape.rows * H * self.splits * ref.partial_stride);
            try fillMergePartials(self, partial);
            if (fill == .nonfinite and partial.len > 0) {
                partial[0] = std.math.nan(f32);
                if (!(partial[D + 1] > 0)) partial[D + 1] = 1;
            }
            self.partial_ref = try self.rig.input(std.mem.sliceAsBytes(partial));
            self.out_ref = try self.rig.output(shape.rows * H * D * 2);
        } else {
            self.out_ref = try self.rig.output(shape.rows * H * D * 2);
        }
        return true;
    }

    pub fn run(self: *Probe) !void {
        const pass = self.rig.begin();
        const a = args(self);
        if (self.kind == .direct) {
            pass.e.setPipeline(self.pipe);
            pass.e.setBuffer(self.q_ref.buf, self.q_ref.off, 0);
            pass.e.setBuffer(self.kv_ref.buf, self.kv_ref.off, 1);
            pass.e.setBuffer(self.rows_ref.buf, self.rows_ref.off, 2);
            pass.e.setBuffer(self.idx_ref.buf, self.idx_ref.off, 3);
            pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 4);
            pass.e.setValue(a, 5);
            pass.e.dispatchGroups(.{ .width = self.shape.rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else if (self.kind == .attend) {
            pass.e.setPipeline(self.pipe);
            pass.e.setBuffer(self.q_ref.buf, self.q_ref.off, 0);
            pass.e.setBuffer(self.kv_ref.buf, self.kv_ref.off, 1);
            pass.e.setBuffer(self.rows_ref.buf, self.rows_ref.off, 2);
            pass.e.setBuffer(self.idx_ref.buf, self.idx_ref.off, 3);
            pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 4);
            pass.e.setValue(a, 5);
            pass.e.dispatchGroups(.{ .width = self.splits, .height = self.shape.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            pass.e.setPipeline(self.pipe);
            pass.e.setBuffer(self.partial_ref.buf, self.partial_ref.off, 0);
            pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 1);
            pass.e.setValue(a, 2);
            pass.e.dispatchGroups(.{ .width = H, .height = self.shape.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        try self.rig.finish(pass);
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        try self.writeRef(want, mag, .f32, .sequential);
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const mag = try self.a.alloc(f64, self.count());
        defer self.a.free(mag);
        try self.writeRef(out, mag, acc, order);
    }

    fn writeRef(self: *Probe, want: []f64, mag: []f64, acc: c.Accum, order: g.Order) !void {
        _ = order;
        const cl = self.call();
        if (self.kind == .merge) {
            const partial = try self.arena.allocator().alloc(f64, self.shape.rows * H * self.splits * ref.partial_stride);
            const raw = self.rig.bytes(self.partial_ref, partial.len * 4);
            for (partial, 0..) |*v, i| v.* = @as(f32, @bitCast(std.mem.readInt(u32, raw[4 * i ..][0..4], .little)));
            for (0..self.shape.rows) |r| {
                for (0..H) |h| {
                    const src = partial[(r * H + h) * self.splits * ref.partial_stride ..];
                    const dst = (r * H + h) * D;
                    ref.mergeHead(src, self.splits, want[dst..][0..D], mag[dst..][0..D]);
                }
            }
            return;
        }
        for (0..self.shape.rows) |r| {
            for (0..H) |h| {
                if (self.kind == .direct) {
                    const dst = (r * H + h) * D;
                    ref.attendHead(self.q, self.kv, self.idx, cl, r, h, 0, cl.keys, acc, want[dst..][0..D], mag[dst..][0..D]);
                } else {
                    for (0..self.splits) |s| {
                        const range = ref.splitRange(cl.keys, self.splits, s);
                        const dst = ((r * H + h) * self.splits + s) * ref.partial_stride;
                        var tmp: [ref.partial_stride]f64 = undefined;
                        var tmpm: [ref.partial_stride]f64 = undefined;
                        ref.attendHead(self.q, self.kv, self.idx, cl, r, h, range.beg, range.end, acc, &tmp, &tmpm);
                        @memcpy(want[dst..][0..ref.partial_stride], &tmp);
                        @memcpy(mag[dst..][0..ref.partial_stride], &tmpm);
                    }
                }
            }
        }
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue, .kernels = kernels };
        errdefer s.destroy();
        try s.collect(only);
        return s;
    }

    pub fn destroy(s: *Suite) void {
        s.deinit();
        s.a.destroy(s);
    }

    fn add(s: *Suite, kind: ref.Kind, ctl: Ctl, only: ?[]const u8) !void {
        const name = label(kind, ctl);
        if (only) |text| if (std.mem.indexOf(u8, name, text) == null) return;
        const probe = try s.a.create(Probe);
        errdefer s.a.destroy(probe);
        probe.* = try Probe.init(s.a, s.device, s.queue, kind, ctl);
        errdefer probe.deinit();
        try contract.register(s.a, &s.probes, s.kernels, probe, probe.kernel());
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for ([_]ref.Kind{ .direct, .attend, .merge }) |kind| {
            try s.add(kind, .none, only);
            try s.add(kind, .nan_dropped, only);
            try s.add(kind, .last_key_dropped, only);
            try s.add(kind, .fp16_dots, only);
            try s.add(kind, .write_past, only);
        }
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |probe| {
            probe.deinit();
            s.a.destroy(probe);
        }
        s.probes.deinit(s.a);
    }
};

fn symbol(kind: ref.Kind) []const u8 {
    return switch (kind) {
        .direct => "nc_dsa_mqa_direct",
        .attend => "nc_dsa_mqa_attend",
        .merge => "nc_dsa_mqa_merge",
    };
}

fn label(kind: ref.Kind, ctl: Ctl) []const u8 {
    return switch (kind) {
        .direct => switch (ctl) {
            .none => "metal nemochonk dsa direct nc_dsa_mqa_direct",
            .nan_dropped => "metal nemochonk dsa direct control: NaN scores dropped",
            .last_key_dropped => "metal nemochonk dsa direct control: the last key dropped",
            .fp16_dots => "metal nemochonk dsa direct control: QK dots in fp16",
            .write_past => "metal nemochonk dsa direct control: writes past its output",
        },
        .attend => switch (ctl) {
            .none => "metal nemochonk dsa attend nc_dsa_mqa_attend",
            .nan_dropped => "metal nemochonk dsa attend control: NaN scores dropped",
            .last_key_dropped => "metal nemochonk dsa attend control: the last key dropped",
            .fp16_dots => "metal nemochonk dsa attend control: QK dots in fp16",
            .write_past => "metal nemochonk dsa attend control: writes past its output",
        },
        .merge => switch (ctl) {
            .none => "metal nemochonk dsa merge nc_dsa_mqa_merge",
            .nan_dropped => "metal nemochonk dsa merge control: NaN partials dropped",
            .last_key_dropped => "metal nemochonk dsa merge control: the last split dropped",
            .fp16_dots => "metal nemochonk dsa merge control: merge sums in fp16",
            .write_past => "metal nemochonk dsa merge control: writes past its output",
        },
    };
}

fn served(kind: ref.Kind) []const c.Shape {
    return switch (kind) {
        .direct => &[_]c.Shape{
            .{ .rows = 8, .n = H * D, .k = 8 },
            .{ .rows = 1, .n = H * D, .k = 1 },
            .{ .rows = 1, .n = H * D, .k = 64 },
            .{ .rows = 4, .n = H * D, .k = 32 },
            .{ .rows = 1, .n = H * D, .k = 2048 },
        },
        .attend => &[_]c.Shape{
            .{ .rows = 8, .n = H * D, .k = 65 },
            .{ .rows = 1, .n = H * D, .k = 65 },
            .{ .rows = 1, .n = H * D, .k = 256 },
            .{ .rows = 1, .n = H * D, .k = 257 },
            .{ .rows = 2, .n = H * D, .k = 128 },
        },
        .merge => &[_]c.Shape{
            .{ .rows = 8, .n = H * D, .k = 65 },
            .{ .rows = 1, .n = H * D, .k = 65 },
            .{ .rows = 1, .n = H * D, .k = 257 },
            .{ .rows = 2, .n = H * D, .k = 128 },
        },
    };
}

fn admitted(kind: ref.Kind, shape: c.Shape) bool {
    if (shape.n != H * D or shape.rows == 0 or shape.k == 0) return false;
    if (kind == .direct) return true;
    return shape.k > 64;
}

fn splitCount(keys: usize) usize {
    if (keys <= 64) return 1;
    if (keys <= 256) return 4;
    return 16;
}

const Args = extern struct {
    rows: u32,
    slot_keys: u32,
    topk: u32,
    use_sparse: u32,
    splits: u32,
    qkv_stride: u32,
    has_ix: u32,
    row_base: u32 = 0,
    scores_stride: u32 = 0,
    n_heads: u32 = 16,
    ix_heads: u32 = 4,
    ix_w_scale: f32 = 0.04419417382415922,
};

fn args(self: *const Probe) Args {
    return .{
        .rows = @intCast(self.shape.rows),
        .slot_keys = @intCast(self.shape.k),
        .topk = if (self.sparse) @intCast(self.shape.k) else 2048,
        .use_sparse = @intFromBool(self.sparse),
        .splits = @intCast(self.splits),
        .qkv_stride = @intCast(H * D + 2 * D),
        .has_ix = 0,
        .n_heads = H,
    };
}

fn fillBuf(buf: []f32, fill: g.Fill, rng: std.Random) void {
    for (buf, 0..) |*v, i| {
        v.* = switch (fill) {
            .random, .nonfinite => rng.float(f32) * 0.5 - 0.25,
            .stress => @floatFromInt(@as(i32, @intCast((i % 17) * 64)) - 512),
        };
    }
}

fn roundBf16(buf: []f32) void {
    for (buf) |*v| v.* = c.fromBf16(c.toBf16(v.*));
}

fn fillMergePartials(self: *Probe, partial: []f32) !void {
    const cl = self.call();
    var want: [ref.partial_stride]f64 = undefined;
    for (0..self.shape.rows) |r| {
        for (0..H) |h| {
            for (0..self.splits) |s| {
                const range = ref.splitRange(cl.keys, self.splits, s);
                ref.attendHead(self.q, self.kv, self.idx, .{
                    .kind = .attend,
                    .rows = cl.rows,
                    .keys = cl.keys,
                    .splits = cl.splits,
                    .sparse = cl.sparse,
                    .qkv_stride = cl.qkv_stride,
                }, r, h, range.beg, range.end, .f32, &want, null);
                const dst = ((r * H + h) * self.splits + s) * ref.partial_stride;
                for (0..ref.partial_stride) |i| partial[dst + i] = @floatCast(want[i]);
            }
        }
    }
}

fn mergeStub(ctl: Ctl) []const u8 {
    return switch (ctl) {
        .nan_dropped =>
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct DsaArgs { uint rows; uint slot_keys; uint topk; uint use_sparse; uint splits; uint qkv_stride; uint has_ix; uint row_base; uint scores_stride; uint n_heads; uint ix_heads; float ix_w_scale; };
        \\kernel void nc_dsa_mqa_merge(device const float* partial [[buffer(0)]], device bfloat* out [[buffer(1)]], constant DsaArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
        \\  const uint h = tg.x, r = tg.y; if (h >= a.n_heads || r >= a.rows) return;
        \\  out[(ulong(r) * a.n_heads + h) * 256 + t] = bfloat(0);
        \\}
        ,
        .last_key_dropped, .fp16_dots =>
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct DsaArgs { uint rows; uint slot_keys; uint topk; uint use_sparse; uint splits; uint qkv_stride; uint has_ix; uint row_base; uint scores_stride; uint n_heads; uint ix_heads; float ix_w_scale; };
        \\kernel void nc_dsa_mqa_merge(device const float* partial [[buffer(0)]], device bfloat* out [[buffer(1)]], constant DsaArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
        \\  const uint h = tg.x, r = tg.y; if (h >= a.n_heads || r >= a.rows) return;
        \\  out[(ulong(r) * a.n_heads + h) * 256 + t] = bfloat(64);
        \\}
        ,
        else => unreachable,
    };
}

fn sourceFor(a: std.mem.Allocator, kind: ref.Kind, ctl: Ctl) ![]u8 {
    const base = sources.dsa;
    if (ctl == .none) return a.dupe(u8, base);
    if (kind == .merge and ctl != .write_past) {
        return a.dupe(u8, mergeStub(ctl));
    }
    if (kind == .merge) {
        const edited = try std.mem.replaceOwned(u8, a, base, "out[ulong(r) * (a.n_heads * HEAD_DIM) + h * HEAD_DIM + t] = bfloat(acc * (ltot > 0.0f ? (1.0f / ltot) : 0.0f));", "out[ulong(r) * (a.n_heads * HEAD_DIM) + h * HEAD_DIM + t] = bfloat(acc * (ltot > 0.0f ? (1.0f / ltot) : 0.0f)); if (t == 0) out[ulong(r) * (a.n_heads * HEAD_DIM) + h * HEAD_DIM + HEAD_DIM] = bfloat(0);");
        if (std.mem.eql(u8, edited, base)) return error.ControlNotPlanted;
        return edited;
    }
    const edited = switch (ctl) {
        .none => unreachable,
        .nan_dropped => try std.mem.replaceOwned(u8, a, base, "q0[i] = float(q_base[h0 * HEAD_DIM + d]) * MQA_SCALE;", "q0[i] = float(q_base[h0 * HEAD_DIM + d]) * MQA_SCALE; if (isnan(q0[i])) q0[i] = 0; "),
        .last_key_dropped => try std.mem.replaceOwned(u8, a, base, "const uint n_keys = sparse ? a.topk : c_end;", "uint n_keys = sparse ? a.topk : c_end; if (n_keys > 0) n_keys -= 1;"),
        .fp16_dots => try std.mem.replaceOwned(u8, a, base, "s0 = fma(q0[i], kd, s0);", "s0 = float(half(q0[i]) * half(kd) + half(s0));"),
        .write_past => if (kind == .direct)
            try std.mem.replaceOwned(u8, a, base, "y0[i] = bfloat(acc0[i] * inv0);", "y0[i] = bfloat(acc0[i] * inv0); if (r == 0 and h0 == 0 and i == 0) out[a.rows * a.n_heads * HEAD_DIM] = bfloat(0);")
        else
            try std.mem.replaceOwned(u8, a, base, "p0[lane * 8 + i] = acc0[i];", "p0[lane * 8 + i] = acc0[i]; if (i == 0) p0[HEAD_DIM + 2] = 0;"),
    };
    return edited;
}
