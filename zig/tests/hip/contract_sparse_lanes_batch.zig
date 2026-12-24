//! Flash Next's batched group-8 BF16 sparse_lanes under the contract on HIP: bit-exact to per-row scalar attention.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");

const fnx_dec = hip.launches.flashnext_decode;
const contract = core.contract;
const c = contract.spec;
const g = contract.gates;

const dims: usize = 256;
const group: usize = 8;
const ratio: usize = 4;
const parts: usize = 16;
const stride: usize = 512;
const max_streams: usize = 3;
const scale: f32 = 1.0 / 16.0;

/// Fp32 sums over a row's keys and the parts merge.
fn depth(s: c.Shape) usize {
    return s.k + 2 * parts;
}

/// Real launch or a planted control failing gate 1 (drop_nan) or gate 3 (half_scale, swap_slots).
pub const Fault = enum {
    none,
    half_scale,
    swap_slots,
    drop_nan,

    pub fn name(f: Fault) ?[]const u8 {
        return switch (f) {
            .none => null,
            .half_scale => "control: tf_fn_sparse_lanes8_batch_bf16 halves attention scale",
            .swap_slots => "control: tf_fn_sparse_lanes8_batch_bf16 swaps per-row FnSparseSlot descriptors",
            .drop_nan => "control: tf_fn_sparse_lanes8_batch_bf16 drops planted selected value NaN",
        };
    }

    pub fn gate(f: Fault) ?c.Gate {
        return switch (f) {
            .none => null,
            .half_scale, .swap_slots => .shapes,
            .drop_nan => .nonfinite,
        };
    }
};

const served = [_]c.Shape{
    .{ .rows = 6, .n = 16, .k = 1024 },
    .{ .rows = 17, .n = 8, .k = 1024 },
    .{ .rows = 8, .n = 16, .k = 4096 },
    .{ .rows = 1, .n = 16, .k = 4096 },
    .{ .rows = 2, .n = 16, .k = 4096 },
    .{ .rows = 3, .n = 16, .k = 4096 },
    .{ .rows = 4, .n = 16, .k = 4096 },
};
const rule = "unselected or padded-slot NaNs never leak; selected values reach their dim, selected keys zero the head";
const why = "the scalar kernel's fp32 sums in its order: a row's keys in 32-key tiles, a dim at a time";

pub fn spec() c.Spec {
    return .{
        .name = "hip tf_fn_sparse_lanes8_batch_bf16 and tf_fn_sparse_merge",
        .replaces = "per-row tf_fn_sparse_parts8 and tf_fn_sparse_merge",
        .accum = .f32,
        .depth = depth,
        .ops = 6,
        .out = .f32,
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = 4, .min = 1 }, .{}, .{} },
        .served = &served,
        .sums = .{ .f16 = 0, .bf16 = 0, .why = why, .exact = false },
    };
}

/// Trailing padded zero-count rows for bucketed launches: 2 for rows >= 6, 1 for rows >= 4, else 0.
fn paddedCount(rows: usize) usize {
    return if (rows >= 6) 2 else if (rows >= 4) 1 else 0;
}

/// Multi-stream batched group-8 BF16 sparse attention over heterogeneous per-row FnSparseSlot KV caches.
pub const SparseLanesBatch = struct {
    rig: rig_.Rig,
    l: hip.Launcher,
    fault: Fault = .none,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    heads: usize = 0,
    kv_heads: usize = 0,
    active: usize = 0,
    streams: usize = 0,
    stream_of: []usize = &.{},
    caps: [max_streams]usize = @splat(0),
    q: []f32 = &.{},
    kc: [max_streams][]f64 = @splat(&.{}),
    vc: [max_streams][]f64 = @splat(&.{}),
    ids: []i32 = &.{},
    counts: []i32 = &.{},
    sparse: []i32 = &.{},
    ends: []i32 = &.{},
    slots: []fnx_dec.FnSparseSlot = &.{},
    dev_q: u64 = 0,
    dev_slots: u64 = 0,
    dev_slots_swapped: u64 = 0,
    dev_ids: u64 = 0,
    dev_counts: u64 = 0,
    dev_sparse: u64 = 0,
    dev_po: u64 = 0,
    dev_pm: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, fault: Fault) SparseLanesBatch {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l.*, .fault = fault, .arena = .init(a) };
    }

    pub fn deinit(self: *SparseLanesBatch) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *SparseLanesBatch) g.Kernel {
        var s = spec();
        if (self.fault.name()) |name| s.name = name;
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = self.fault.gate() };
    }

    const vt = g.hooks(SparseLanesBatch);

    fn select(self: *SparseLanesBatch, a: std.mem.Allocator) !void {
        const n = self.shape.rows;
        self.ids = try a.alloc(i32, n * stride);
        @memset(self.ids, 0);
        self.counts = try a.alloc(i32, n);
        self.sparse = try a.alloc(i32, n);
        self.ends = try a.alloc(i32, n);
        self.stream_of = try a.alloc(usize, n);
        @memset(self.counts, 0);
        @memset(self.sparse, 0);
        @memset(self.ends, 0);
        @memset(self.stream_of, 0);
        for (0..self.active) |r| {
            self.stream_of[r] = r % self.streams;
            const end = self.shape.k - n * 12 + r * 12 + r % 4;
            self.ends[r] = @intCast(end);
            const nb = end / ratio;
            if (r == 0 and self.active > 1) {
                self.sparse[r] = 0;
                self.counts[r] = @intCast(end);
                continue;
            }
            self.sparse[r] = 1;
            const want = @min(if (r < 8) @as(usize, 5) else 120, nb - 8);
            const start = (r * 3) % (nb - want);
            var w: usize = 0;
            for (0..want * ratio) |i| {
                self.ids[r * stride + w] = @intCast(start * ratio + i);
                w += 1;
            }
            for (nb * ratio..end) |t| {
                self.ids[r * stride + w] = @intCast(t);
                w += 1;
            }
            self.counts[r] = @intCast(w);
        }
    }

    fn prepareHost(self: *SparseLanesBatch, shape: c.Shape, fill: g.Fill, seed: u64) !struct { [max_streams][]u8, [max_streams][]u8 } {
        const a = self.arena.allocator();
        self.shape = shape;
        self.heads = shape.n;
        self.kv_heads = shape.n / group;
        const padded = paddedCount(shape.rows);
        self.active = shape.rows - padded;
        self.streams = @min(self.active, max_streams);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stress = fill == .stress;
        self.q = try a.alloc(f32, shape.rows * shape.n * dims);
        for (self.q) |*x| x.* = if (stress) 0 else @floatCast(rng.float(f64) * 2 - 1);
        var kb: [max_streams][]u8 = @splat(&.{});
        var vb: [max_streams][]u8 = @splat(&.{});
        for (0..self.streams) |s| {
            // Distinct per-stream capacities prove the wrapper reads sl.cap per row rather than one shared cap.
            self.caps[s] = shape.k + s * 64;
            const cache = self.kv_heads * self.caps[s] * dims;
            self.kc[s], kb[s] = try kit.values(a, rng, .bf16, cache, -1, 1);
            self.vc[s], vb[s] = try kit.values(a, rng, .bf16, cache, -1, 1);
            if (stress) for (self.vc[s], 0..) |*x, i| {
                x.* = @floatFromInt(rng.intRangeAtMost(i32, -8, 8));
                kit.put(.bf16, vb[s], i, x.*);
            };
        }
        try self.select(a);
        if (fill == .nonfinite) self.plant(&kb, &vb);
        return .{ kb, vb };
    }

    /// Plants selected value/key/tail NaNs and unselected NaNs across distinct streams to verify isolation.
    fn plant(self: *SparseLanesBatch, kb: *[max_streams][]u8, vb: *[max_streams][]u8) void {
        const nan = std.math.nan(f64);
        // Stream 0: selected value NaN at block 10 dim 1 (rows 0 and 3); unselected key/value NaN past row 0's end.
        const s0_val = 10 * ratio * dims + 1;
        self.vc[0][s0_val] = nan;
        kit.put(.bf16, vb[0], s0_val, if (self.fault == .drop_nan) 0.0 else nan);
        const past_end: usize = @intCast(self.ends[0]);
        if (past_end < self.caps[0]) {
            const bad = past_end * dims + 2;
            self.kc[0][bad] = nan;
            self.vc[0][bad] = nan;
            kit.put(.bf16, kb[0], bad, nan);
            kit.put(.bf16, vb[0], bad, nan);
        }
        // Stream 1: selected key NaN at block 3 (row 1 zeroes kvh 0); unselected value NaN at key 0 on last kv head.
        if (self.streams > 1) {
            const s1_key = 3 * ratio * dims;
            self.kc[1][s1_key] = nan;
            kit.put(.bf16, kb[1], s1_key, nan);
            const kvh_last = self.kv_heads - 1;
            const s1_unselected = (kvh_last * self.caps[1] + 0) * dims + 3;
            self.vc[1][s1_unselected] = nan;
            kit.put(.bf16, vb[1], s1_unselected, nan);
        }
        // Stream 2: sparse row 2's tail value NaN at dim 5; unselected value NaN at key 0 on last kv head.
        if (self.streams > 2 and self.active > 2) {
            const tail: usize = @intCast(@divTrunc(self.ends[2], @as(i32, ratio)) * @as(i32, ratio));
            const s2_tail = tail * dims + 5;
            self.vc[2][s2_tail] = nan;
            kit.put(.bf16, vb[2], s2_tail, nan);
            const kvh_last = self.kv_heads - 1;
            const s2_unselected = (kvh_last * self.caps[2] + 0) * dims + 7;
            self.vc[2][s2_unselected] = nan;
            kit.put(.bf16, vb[2], s2_unselected, nan);
        }
    }

    pub fn prepare(self: *SparseLanesBatch, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows < 1 or shape.n == 0 or shape.n % group != 0 or shape.k < 12 * shape.rows + 64 or shape.k > 20000)
            return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const kb, const vb = try self.prepareHost(shape, fill, seed);
        var dev_k: [max_streams]u64 = @splat(0);
        var dev_v: [max_streams]u64 = @splat(0);
        for (0..self.streams) |s| {
            dev_k[s] = try self.rig.input(kb[s]);
            dev_v[s] = try self.rig.input(vb[s]);
        }
        self.slots = try a.alloc(fnx_dec.FnSparseSlot, shape.rows);
        @memset(self.slots, .{});
        for (0..self.active) |r| {
            const s = self.stream_of[r];
            self.slots[r] = .{ .kv_k = dev_k[s], .kv_v = dev_v[s], .cap = @intCast(self.caps[s]) };
        }
        // First padded zero-count row points to a NaN-filled KV sentinel; second padded row uses null pointers.
        if (shape.rows - self.active >= 2) {
            const pad_elems = self.kv_heads * shape.k * dims;
            const pad_nan = try a.alloc(u8, pad_elems * 2);
            for (0..pad_elems) |i| kit.put(.bf16, pad_nan, i, std.math.nan(f64));
            const pad_ptr = try self.rig.input(pad_nan);
            self.slots[self.active] = .{ .kv_k = pad_ptr, .kv_v = pad_ptr, .cap = @intCast(shape.k) };
        }
        const swapped = try a.dupe(fnx_dec.FnSparseSlot, self.slots);
        if (self.active >= 2) std.mem.swap(fnx_dec.FnSparseSlot, &swapped[0], &swapped[1]);
        self.dev_q = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.dev_slots = try self.rig.input(std.mem.sliceAsBytes(self.slots));
        self.dev_slots_swapped = try self.rig.input(std.mem.sliceAsBytes(swapped));
        self.dev_ids = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        self.dev_counts = try self.rig.input(std.mem.sliceAsBytes(self.counts));
        self.dev_sparse = try self.rig.input(std.mem.sliceAsBytes(self.sparse));
        self.dev_po = try self.rig.scratch(shape.rows * shape.n * parts * dims * 4);
        self.dev_pm = try self.rig.scratch(shape.rows * shape.n * parts * 2 * 4);
        self.out = try self.rig.output(shape.rows * shape.n * dims * 4);
        self.base = try self.rig.scratch(shape.rows * shape.n * dims * 4);
        return true;
    }

    pub fn run(self: *SparseLanesBatch) !void {
        const s = self.shape;
        const run_scale: f32 = if (self.fault == .half_scale) scale * 0.5 else scale;
        const run_slots = if (self.fault == .swap_slots) self.dev_slots_swapped else self.dev_slots;
        try fnx_dec.sparseAttentionLanesBatchBf16(
            &self.l,
            @ptrFromInt(self.dev_q),
            run_slots,
            @ptrFromInt(self.dev_ids),
            stride,
            @ptrFromInt(self.dev_counts),
            @ptrFromInt(self.dev_sparse),
            @ptrFromInt(self.dev_po),
            @ptrFromInt(self.dev_pm),
            @ptrFromInt(self.out),
            @intCast(s.rows),
            @intCast(s.n),
            @intCast(self.kv_heads),
            dims,
            run_scale,
            parts,
            self.rig.s.handle,
        );
        try self.rig.s.synchronize();
    }

    /// Per-row scalar tf_fn_sparse_parts8 + tf_fn_sparse_merge on each row's FnSparseSlot (zero for padded rows).
    pub fn replaced(self: *SparseLanesBatch) ![]const u8 {
        const s = self.shape;
        const row_bytes = s.n * dims * 4;
        for (0..s.rows) |r| {
            if (self.counts[r] == 0) {
                try hip.raw.fill8(.{ .r = self.rig.r, .ptr = @ptrFromInt(self.base + r * row_bytes), .len = row_bytes }, 0, self.rig.s.handle);
                continue;
            }
            const sl = self.slots[r];
            try self.l.fn_sparse_attention_scalar(
                @ptrFromInt(self.dev_q + r * row_bytes),
                @ptrFromInt(sl.kv_k),
                @ptrFromInt(sl.kv_v),
                @backingInt(kit.Kind.bf16),
                @ptrFromInt(self.dev_ids + r * stride * 4),
                stride,
                @ptrFromInt(self.dev_counts + r * 4),
                @ptrFromInt(self.dev_sparse + r * 4),
                @ptrFromInt(self.dev_po),
                @ptrFromInt(self.dev_pm),
                @ptrFromInt(self.base + r * row_bytes),
                1,
                @intCast(s.n),
                @intCast(self.kv_heads),
                dims,
                sl.cap,
                scale,
                parts,
                self.rig.s.handle,
            );
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, s.rows * row_bytes);
    }

    pub fn count(self: *SparseLanesBatch) usize {
        return self.shape.rows * self.shape.n * dims;
    }

    fn key(self: *const SparseLanesBatch, r: usize, j: usize) ?usize {
        const t: usize = if (self.sparse[r] != 0) @intCast(self.ids[r * stride + j]) else j;
        return if (t < self.ends[r]) t else null;
    }

    /// Independent fp64 attention per row over its own stream KV cache; zero-count rows give 0, NaN scores zero heads.
    pub fn reference(self: *SparseLanesBatch, want: []f64, mag: []f64) !void {
        const a = self.arena.allocator();
        const max_n: usize = @intCast(@max(1, std.mem.max(i32, self.counts)));
        const w = try a.alloc(f64, max_n);
        defer a.free(w);
        for (0..self.shape.rows) |r| {
            const n: usize = @intCast(self.counts[r]);
            if (n == 0) {
                for (0..self.heads) |h| for (0..dims) |d| {
                    const i = (r * self.heads + h) * dims + d;
                    want[i] = 0;
                    mag[i] = 0;
                };
                continue;
            }
            const s = self.stream_of[r];
            const cap = self.caps[s];
            const kc = self.kc[s];
            const vc = self.vc[s];
            for (0..self.heads) |h| {
                const kvh = h / group;
                var top = -std.math.inf(f64);
                var nan = false;
                for (0..n) |j| {
                    w[j] = std.math.nan(f64);
                    const t = self.key(r, j) orelse continue;
                    var sc: f64 = 0;
                    for (0..dims) |d| {
                        const kv = kc[(kvh * cap + t) * dims + d];
                        sc += @as(f64, self.q[(r * self.heads + h) * dims + d]) * scale * kv;
                    }
                    w[j] = sc;
                    nan = nan or std.math.isNan(sc);
                    top = @max(top, sc);
                }
                var total: f64 = 0;
                for (0..n) |j| {
                    if (self.key(r, j) == null) {
                        w[j] = 0;
                        continue;
                    }
                    w[j] = if (nan) 0 else @exp(w[j] - top);
                    total += w[j];
                }
                for (0..dims) |d| {
                    var acc: f64 = 0;
                    var m: f64 = 0;
                    const i = (r * self.heads + h) * dims + d;
                    if (nan) {
                        want[i] = 0;
                        mag[i] = 0;
                        continue;
                    }
                    for (0..n) |j| {
                        const t = self.key(r, j) orelse continue;
                        const v = vc[(kvh * cap + t) * dims + d];
                        acc += w[j] * v;
                        m += w[j] * @abs(v);
                    }
                    want[i] = acc / total;
                    mag[i] = m / total;
                }
            }
        }
    }

    /// Every sum is exact when q = 0 and values are integers, in any order and either accumulator.
    pub fn simulate(self: *SparseLanesBatch, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try self.arena.allocator().alloc(f64, out.len);
        defer self.arena.allocator().free(mag);
        try self.reference(out, mag);
    }
};

test "sparse lanes batch contract: nonfinite isolation, zero-count rows, and heterogeneous stream caps" {
    const a = std.testing.allocator;
    var p = SparseLanesBatch{ .rig = .{ .a = a, .r = undefined, .s = undefined }, .l = undefined, .arena = .init(a) };
    defer p.arena.deinit();
    _ = try p.prepareHost(.{ .rows = 6, .n = 16, .k = 1024 }, .nonfinite, 0x6b63);
    try std.testing.expectEqual(@as(usize, 4), p.active);
    try std.testing.expectEqual(@as(usize, 3), p.streams);
    try std.testing.expect(p.caps[0] < p.caps[1] and p.caps[1] < p.caps[2]);
    const n = p.count();
    const want = try a.alloc(f64, n);
    defer a.free(want);
    const mag = try a.alloc(f64, n);
    defer a.free(mag);
    try p.reference(want, mag);
    var nans: usize = 0;
    for (want) |v| if (std.math.isNan(v)) {
        nans += 1;
    };
    // Rows 0 and 3 get 8 NaNs each (dim 1, kvh 0), row 2 gets 8 NaNs (tail dim 5, kvh 0) -> 24 NaNs total.
    try std.testing.expectEqual(@as(usize, 24), nans);
    // Row 1 has selected key NaN on kvh 0 -> all kvh 0 heads zeroed while kvh 1 heads stay finite and nonzero.
    for (0..group) |h| for (0..dims) |d| {
        try std.testing.expectEqual(@as(f64, 0), want[(1 * p.heads + h) * dims + d]);
    };
    var kvh1_nonzero: usize = 0;
    for (group..p.heads) |h| for (0..dims) |d| {
        const v = want[(1 * p.heads + h) * dims + d];
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) kvh1_nonzero += 1;
    };
    try std.testing.expect(kvh1_nonzero > 0);
    // Padded zero-count rows 4 and 5 stay exact finite 0.0 across every head and dim.
    for ([_]usize{ 4, 5 }) |r| for (0..p.heads) |h| for (0..dims) |d| {
        try std.testing.expectEqual(@as(f64, 0), want[(r * p.heads + h) * dims + d]);
    };
}

test "sparse lanes batch contract: swapping stream slots changes reference outputs" {
    const a = std.testing.allocator;
    var p = SparseLanesBatch{ .rig = .{ .a = a, .r = undefined, .s = undefined }, .l = undefined, .arena = .init(a) };
    defer p.arena.deinit();
    _ = try p.prepareHost(.{ .rows = 6, .n = 16, .k = 1024 }, .random, 0x6b63);
    const n = p.count();
    const orig = try a.alloc(f64, n);
    defer a.free(orig);
    const swapped = try a.alloc(f64, n);
    defer a.free(swapped);
    const mag = try a.alloc(f64, n);
    defer a.free(mag);
    try p.reference(orig, mag);
    std.mem.swap(usize, &p.stream_of[0], &p.stream_of[1]);
    try p.reference(swapped, mag);
    var diffs: usize = 0;
    for (orig, swapped) |x, y| if (x != y) {
        diffs += 1;
    };
    try std.testing.expect(diffs > 0);
}
