//! Device numerical contracts for sampled DFlash2 walk and batched absorb, with predecessor checks and controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const check_ = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("contract_flashnext_dflash2_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const cfg = flash.cuda_dflash2_config;
const ops = flash.cuda_dflash2_ops;

pub const Kind = enum { walk_sampled, gather_taps, ctx_kv_batch };
pub const Entry = struct { kind: Kind, fault: bool = false };
pub const entries = [_]Entry{
    .{ .kind = .walk_sampled },
    .{ .kind = .gather_taps },
    .{ .kind = .ctx_kv_batch },
    .{ .kind = .walk_sampled, .fault = true },
    .{ .kind = .gather_taps, .fault = true },
    .{ .kind = .ctx_kv_batch, .fault = true },
};

const tap_elems: usize = cfg.taps_n * cfg.hidden;
const test_ring: u32 = 16;
const max_rows: usize = 64;
const max_lanes: usize = 8;

pub fn symbol(kind: Kind) []const u8 {
    return switch (kind) {
        .walk_sampled => "tf_fn_df2_walk_sampled",
        .gather_taps => "tf_fn_df2_gather_taps",
        .ctx_kv_batch => "tf_fn_df2_ctx_kv_batch",
    };
}

fn noSums(_: c.Shape) usize {
    return 0;
}

const walk_served = [_]c.Shape{
    .{ .rows = 7, .n = 64, .k = 1 },
    .{ .rows = 7, .n = 64, .k = 2 },
    .{ .rows = 7, .n = 64, .k = 0 },
};

const gather_served = [_]c.Shape{
    .{ .rows = 5, .n = tap_elems, .k = 0 },
    .{ .rows = 1, .n = tap_elems, .k = 0 },
    .{ .rows = 19, .n = tap_elems, .k = 0 },
    .{ .rows = 64, .n = tap_elems, .k = 0 },
};

const ctx_served = [_]c.Shape{
    .{ .rows = 5, .n = ref.KV, .k = 2 },
    .{ .rows = 1, .n = ref.KV, .k = 0 },
    .{ .rows = 19, .n = ref.KV, .k = 4 },
    .{ .rows = 32, .n = ref.KV, .k = 1 },
};

pub fn spec(entry: Entry) c.Spec {
    if (entry.fault) return switch (entry.kind) {
        .walk_sampled => .{ .name = "control: cuda flashnext_dflash2 tf_fn_df2_walk_sampled wrong sample_param", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "control drops sampling parameters on tf_fn_df2_walk_sampled" }, .served = &walk_served },
        .gather_taps => .{ .name = "control: cuda flashnext_dflash2 tf_fn_df2_gather_taps wrong row source", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "control swaps row 0 tap_src against per-row copy predecessor" }, .replaces = "per-row tap copies into the DFlash2 absorb buffer", .served = &gather_served },
        .ctx_kv_batch => .{ .name = "control: cuda flashnext_dflash2 tf_fn_df2_ctx_kv_batch wrong row pos", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "control perturbs row 0 pos against per-row tf_fn_df2_ctx_kv" }, .replaces = "per-row tf_fn_df2_ctx_kv into each lane's ring", .served = &ctx_served },
    };
    return switch (entry.kind) {
        .walk_sampled => .{ .name = "cuda flashnext_dflash2 tf_fn_df2_walk_sampled", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "sampled chain matches keyed SplitMix64 Gumbel reference and greedy fallback matches tf_fn_df2_walk bytes" }, .served = &walk_served },
        .gather_taps => .{ .name = "cuda flashnext_dflash2 tf_fn_df2_gather_taps", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "gathered tap rows bit-equal to per-row DtoD copies, non-finite bits included" }, .replaces = "per-row tap copies into the DFlash2 absorb buffer", .served = &gather_served },
        .ctx_kv_batch => .{ .name = "cuda flashnext_dflash2 tf_fn_df2_ctx_kv_batch", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "every lane's K/V ring bytes bit-equal to per-row tf_fn_df2_ctx_kv across lanes, layers, and wrap" }, .replaces = "per-row tf_fn_df2_ctx_kv into each lane's ring", .served = &ctx_served },
    };
}

pub fn sm64Mix(x_in: u64) u64 {
    var x = x_in;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// Keyed SplitMix64 24-bit uniform matching `core/lanes/gpu_rule.uniform24` and `dflash_uniform24`.
pub fn uniform24(seed: u64, position: u32, id: u32) f32 {
    const base = sm64Mix(sm64Mix(seed +% 0x9E3779B97F4A7C15) ^ (@as(u64, position) *% 0xD1B54A32D192ED03));
    const bits = sm64Mix(base ^ @as(u64, id));
    const top: u32 = @intCast(bits >> 40);
    const u: f32 = (@as(f32, @floatFromInt(top)) + 0.5) * (1.0 / 16777216.0);
    return @min(u, @as(f32, @bitCast(@as(u32, 0x3F7FFFFF))));
}

fn evalWalk(slots: usize, vocab: usize, softcap: f32, sp: ops.SampleParam, f: [4][]const f32, ui: []const u32, out: []u32) void {
    var prev: u32 = 2;
    out[0] = prev;
    for (0..slots) |e| {
        var best_id: u32 = 0xffffffff;
        if (prev < vocab) {
            var best: f32 = -std.math.inf(f32);
            for (0..ref.TOPK) |ci| {
                const cand = ui[e * ref.TOPK + ci];
                if (cand >= vocab) continue;
                var dot: f32 = 0;
                for (0..ref.RANK) |d| {
                    const ah = ref.bf(f[2][prev * ref.RANK + d] * f[1][e * ref.RANK + d]);
                    dot += ah * f[3][cand * ref.RANK + d];
                }
                var s = f[0][e * ref.TOPK + ci] + dot;
                if (softcap > 0) s = softcap * std.math.tanh(s / softcap);
                if (!std.math.isFinite(s)) continue;
                if (sp.active != 0) {
                    const u = uniform24(sp.seed, @intCast(sp.position + e), cand);
                    const gumbel: f32 = 0.7 * (-@log(-@log(u)));
                    s = s * sp.inv_temp + gumbel;
                }
                if (std.math.isFinite(s) and s > best) {
                    best = s;
                    best_id = cand;
                }
            }
        }
        out[1 + e] = best_id;
        prev = best_id;
    }
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, args: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, args);
}

pub const Probe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: Rig,
    kernels: *const ops.Kernels,
    entry: Entry,
    shape: c.Shape = undefined,
    f: [4][]f32 = @splat(&.{}),
    ui: []u32 = &.{},
    refs: [8]u64 = @splat(0),
    sample_param: ops.SampleParam = .{},
    absorb_rows: [max_rows]ops.AbsorbRow = @splat(.{}),
    n_lanes: usize = 0,
    out: u64 = 0,
    len: usize = 0,
    base: u64 = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Probe) void {
        self.seen.deinit(self.a);
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = g.hooks(Probe);
    pub fn kernel(self: *Probe) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.fault) .shapes else null };
    }

    fn floats(self: *Probe, n: usize, rng: std.Random, scale: f32) ![]f32 {
        const v = try self.arena.allocator().alloc(f32, n);
        for (v) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * scale;
        return v;
    }

    fn bfInput(self: *Probe, values: []const f32) !u64 {
        const bits = try self.arena.allocator().alloc(u16, values.len);
        for (bits, values) |*b, v| b.* = c.toBf16(v);
        return self.rig.input(std.mem.sliceAsBytes(bits));
    }

    fn admitted(self: *const Probe, shape: c.Shape) bool {
        return switch (self.entry.kind) {
            .walk_sampled => shape.rows >= 1 and shape.rows <= cfg.draft_rows and shape.n == 64 and shape.k <= 2,
            .gather_taps => shape.rows >= 1 and shape.rows <= max_rows and shape.n == tap_elems and shape.k == 0,
            .ctx_kv_batch => shape.rows >= 1 and shape.rows <= max_rows and shape.n == ref.KV and shape.k < cfg.layers_n,
        };
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!self.admitted(shape)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.f = @splat(&.{});
        self.ui = &.{};
        self.refs = @splat(0);
        self.n_lanes = 0;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x64663262);
        const rng = prng.random();
        const nf = fill == .nonfinite;
        const rows = shape.rows;
        switch (self.entry.kind) {
            .walk_sampled => {
                const vocab = shape.n;
                self.f[0] = try self.floats(rows * ref.TOPK, rng, 0.12);
                self.ui = try self.arena.allocator().alloc(u32, rows * ref.TOPK);
                self.f[1] = try self.floats(rows * ref.RANK, rng, 0.25);
                self.f[2] = try self.floats(vocab * ref.RANK, rng, 0.25);
                self.f[3] = try self.floats(vocab * ref.RANK, rng, 0.25);
                for (0..rows) |e| {
                    for (0..ref.TOPK) |ci| self.ui[e * ref.TOPK + ci] = @intCast((e * 7 + ci * 3 + 1) % vocab);
                }
                for (self.f[1..4]) |v| for (v) |*x| {
                    x.* = ref.bf(x.*);
                };
                if (nf) {
                    self.f[0][0] = std.math.nan(f32);
                    if (rows > 1) {
                        self.f[0][ref.TOPK + 1] = std.math.inf(f32);
                        self.f[0][ref.TOPK + 2] = -std.math.inf(f32);
                    }
                    if (rows > 2) for (0..ref.TOPK) |ci| {
                        self.ui[2 * ref.TOPK + ci] = 0xffffffff;
                        self.f[0][2 * ref.TOPK + ci] = -std.math.inf(f32);
                    };
                }
                const softcap: f32 = if (shape.k == 2) 0.0 else 30.0;
                self.sample_param = switch (shape.k) {
                    0 => .{},
                    1 => .{ .seed = 0x51a7_c0de_1234_5678 ^ seed, .position = 19, .inv_temp = 1.0 / 0.7, .active = 1 },
                    else => .{ .seed = 0x9e37_79b9_7f4a_7c15 ^ seed, .position = 107, .inv_temp = 1.0, .active = 1 },
                };
                // Ensure the active sampled chain genuinely diverges from greedy so dropping sampling is always caught.
                if (self.sample_param.active != 0 and !nf) {
                    var greedy_seq: [1 + cfg.draft_rows]u32 = undefined;
                    var sampled_seq: [1 + cfg.draft_rows]u32 = undefined;
                    const f_const = [4][]const f32{ self.f[0], self.f[1], self.f[2], self.f[3] };
                    evalWalk(rows, vocab, softcap, .{}, f_const, self.ui, greedy_seq[0 .. 1 + rows]);
                    for (0..16) |_| {
                        evalWalk(rows, vocab, softcap, self.sample_param, f_const, self.ui, sampled_seq[0 .. 1 + rows]);
                        if (!std.mem.eql(u32, greedy_seq[0 .. 1 + rows], sampled_seq[0 .. 1 + rows])) break;
                        self.sample_param.seed +%= 1;
                    }
                }
                const fault_sp: ops.SampleParam = if (self.sample_param.active != 0)
                    .{ .seed = self.sample_param.seed ^ 1, .position = self.sample_param.position + 1, .inv_temp = self.sample_param.inv_temp, .active = 0 }
                else
                    .{ .seed = 0xdead_beef_cafe_babe ^ seed, .position = 7, .inv_temp = 1.0, .active = 1 };
                self.refs[0] = try self.rig.input(std.mem.sliceAsBytes(self.f[0]));
                self.refs[1] = try self.rig.input(std.mem.sliceAsBytes(self.ui));
                self.refs[2] = try self.bfInput(self.f[1]);
                self.refs[3] = try self.bfInput(self.f[2]);
                self.refs[4] = try self.bfInput(self.f[3]);
                self.refs[5] = try self.rig.input(std.mem.asBytes(&self.sample_param));
                self.refs[6] = try self.rig.input(std.mem.asBytes(&fault_sp));
                self.len = (1 + rows) * 4;
                self.out = try self.rig.output(self.len);
                self.base = try self.rig.scratch(self.len);
                const seq_init = try self.arena.allocator().alloc(u32, 1 + rows);
                seq_init[0] = 2;
                for (seq_init[1..]) |*v| v.* = 0x12345678;
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.out, .len = self.len }).upload(0, std.mem.sliceAsBytes(seq_init));
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base, .len = self.len }).upload(0, std.mem.sliceAsBytes(seq_init));
            },
            .gather_taps => {
                const src_slots = @max(rows * 2, 2);
                const row_bytes = tap_elems * 2;
                const src = try self.arena.allocator().alloc(u16, src_slots * tap_elems);
                for (src) |*x| x.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
                if (nf) {
                    src[0] = c.toBf16(std.math.nan(f32));
                    src[tap_elems + 7] = c.toBf16(std.math.inf(f32));
                    src[tap_elems + 13] = c.toBf16(-std.math.inf(f32));
                }
                const src_dev = try self.rig.input(std.mem.sliceAsBytes(src));
                var fault_rows: [max_rows]ops.AbsorbRow = @splat(.{});
                for (0..rows) |r| {
                    const slot = (r * 3 + 1) % src_slots;
                    self.absorb_rows[r] = .{ .tap_src = src_dev + slot * row_bytes, .lane = @intCast(r % 4), .pos = @intCast(r) };
                    fault_rows[r] = self.absorb_rows[r];
                }
                fault_rows[0].tap_src = src_dev + (((1 + 1) % src_slots) * row_bytes);
                self.refs[0] = try self.rig.input(std.mem.sliceAsBytes(self.absorb_rows[0..rows]));
                self.refs[1] = try self.rig.input(std.mem.sliceAsBytes(fault_rows[0..rows]));
                self.len = rows * row_bytes;
                self.out = try self.rig.output(self.len);
                self.base = try self.rig.scratch(self.len);
            },
            .ctx_kv_batch => {
                const nl: usize = @min(rows, max_lanes);
                self.n_lanes = nl;
                const kr = try self.floats(rows * ref.KV, rng, 0.5);
                const vr = try self.floats(rows * ref.KV, rng, 0.5);
                const kw = try self.floats(ref.D, rng, 0.5);
                for (kw) |*w| w.* = 1.0 + w.*;
                if (nf) {
                    kr[0] = std.math.nan(f32);
                    vr[ref.D + 3] = std.math.inf(f32);
                    kw[7] = -std.math.inf(f32);
                }
                self.refs[0] = try self.bfInput(kr);
                self.refs[1] = try self.bfInput(vr);
                self.refs[2] = try self.bfInput(kw);
                const ring_bytes = @as(usize, test_ring) * ref.KV * 2;
                self.len = nl * 2 * ring_bytes;
                self.out = try self.rig.output(self.len);
                self.base = try self.rig.scratch(self.len);
                var counts: [max_lanes]u32 = @splat(0);
                var fault_rows: [max_rows]ops.AbsorbRow = @splat(.{});
                for (0..rows) |r| {
                    const lane: u32 = @intCast(r % nl);
                    const pos: u32 = 13 + lane * 3 + counts[lane];
                    counts[lane] += 1;
                    self.absorb_rows[r] = .{ .tap_src = 0, .lane = lane, .pos = pos };
                    fault_rows[r] = self.absorb_rows[r];
                }
                fault_rows[0].pos += 1;
                var rings: [max_lanes]ops.AbsorbRings = @splat(.{});
                for (0..nl) |l| {
                    rings[l].k[shape.k] = self.out + (2 * l) * ring_bytes;
                    rings[l].v[shape.k] = self.out + (2 * l + 1) * ring_bytes;
                }
                self.refs[3] = try self.rig.input(std.mem.sliceAsBytes(self.absorb_rows[0..rows]));
                self.refs[4] = try self.rig.input(std.mem.sliceAsBytes(fault_rows[0..rows]));
                self.refs[5] = try self.rig.input(std.mem.sliceAsBytes(rings[0..nl]));
            },
        }
        return true;
    }

    pub fn run(self: *Probe) !void {
        const k = self.kernels;
        const s = self.rig.s;
        switch (self.entry.kind) {
            .walk_sampled => {
                var a: cuda.Args = .{};
                for (self.refs[0..5]) |v| a.add(v);
                a.add(if (self.entry.fault) self.refs[6] else self.refs[5]);
                a.add(ops.WalkArgs{ .slots = @intCast(self.shape.rows), .rank = ref.RANK, .top = ref.TOPK, .vocab = @intCast(self.shape.n), .softcap = if (self.shape.k == 2) 0.0 else 30.0 });
                a.add(self.out);
                try go(k.walk_sampled_fn, s, .{ .x = 1 }, 256, &a);
            },
            .gather_taps => {
                var a: cuda.Args = .{};
                a.add(if (self.entry.fault) self.refs[1] else self.refs[0]);
                a.add(@as(u32, @intCast(self.shape.rows)));
                a.add(@as(u32, tap_elems));
                a.add(self.out);
                try go(k.gather_taps_fn, s, .{ .x = @intCast(self.shape.rows) }, 256, &a);
            },
            .ctx_kv_batch => {
                var a: cuda.Args = .{};
                a.add(self.refs[0]);
                a.add(self.refs[1]);
                a.add(self.refs[2]);
                a.add(if (self.entry.fault) self.refs[4] else self.refs[3]);
                a.add(self.refs[5]);
                a.add(ops.CtxBatchArgs{ .rows = @intCast(self.shape.rows), .layer = @intCast(self.shape.k), .ring = test_ring, .eps = ref.EPS, .theta = ref.THETA });
                try go(k.ctx_kv_batch_fn, s, .{ .x = ref.KVH, .y = @intCast(self.shape.rows) }, 32, &a);
            },
        }
        try s.synchronize();
    }

    fn baseline(self: *Probe) ![]const u8 {
        const ff = try self.a.alloc(u8, self.len);
        defer self.a.free(ff);
        @memset(ff, 0xff);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base, .len = self.len }).upload(0, ff);
        switch (self.entry.kind) {
            .gather_taps => {
                const row_bytes = tap_elems * 2;
                for (0..self.shape.rows) |r| {
                    const dst = cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base + r * row_bytes, .len = row_bytes };
                    try dst.copyFrom(0, self.absorb_rows[r].tap_src, row_bytes, self.rig.s.handle);
                }
            },
            .ctx_kv_batch => {
                const ring_bytes = @as(usize, test_ring) * ref.KV * 2;
                const kv_row_bytes = ref.KV * 2;
                for (0..self.shape.rows) |r| {
                    const ar = self.absorb_rows[r];
                    var a: cuda.Args = .{};
                    a.add(self.refs[0] + r * kv_row_bytes);
                    a.add(self.refs[1] + r * kv_row_bytes);
                    a.add(self.refs[2]);
                    a.add(ops.CtxArgs{ .rows = 1, .pos0 = ar.pos, .ring = test_ring, .eps = ref.EPS, .theta = ref.THETA });
                    a.add(self.base + (2 * ar.lane) * ring_bytes);
                    a.add(self.base + (2 * ar.lane + 1) * ring_bytes);
                    try go(self.kernels.ctx_kv_fn, self.rig.s, .{ .x = ref.KVH, .y = 1 }, 32, &a);
                }
            },
            .walk_sampled => unreachable,
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, self.len);
    }

    pub fn replaced(self: *Probe) ![]const u8 {
        return self.baseline();
    }

    pub fn check(self: *Probe, gate: g.Gate) !?[]const u8 {
        _ = gate;
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.a, try self.rig.outputBytes());
        if (self.entry.kind != .walk_sampled) {
            const want = try self.baseline();
            if (std.mem.eql(u8, self.seen.items, want)) return null;
            return try std.fmt.bufPrint(&self.msg, "bytes differ from predecessor from byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
        }
        const slots = self.shape.rows;
        const softcap: f32 = if (self.shape.k == 2) 0.0 else 30.0;
        var want_seq: [1 + cfg.draft_rows]u32 = undefined;
        const f_const = [4][]const f32{ self.f[0], self.f[1], self.f[2], self.f[3] };
        evalWalk(slots, self.shape.n, softcap, self.sample_param, f_const, self.ui, want_seq[0 .. 1 + slots]);
        for (0..1 + slots) |i| {
            const got = std.mem.readInt(u32, self.seen.items[i * 4 ..][0..4], .little);
            if (got != want_seq[i]) return try std.fmt.bufPrint(&self.msg, "walk_sampled seq[{d}] got {d}, want {d}", .{ i, got, want_seq[i] });
        }
        if (self.sample_param.active == 0) {
            var a: cuda.Args = .{};
            for (self.refs[0..5]) |v| a.add(v);
            a.add(ops.WalkArgs{ .slots = @intCast(slots), .rank = ref.RANK, .top = ref.TOPK, .vocab = @intCast(self.shape.n), .softcap = softcap });
            a.add(self.base);
            try go(self.kernels.walk_fn, self.rig.s, .{ .x = 1 }, 256, &a);
            try self.rig.s.synchronize();
            const greedy_bytes = try self.rig.bytes(self.base, self.len);
            if (!std.mem.eql(u8, self.seen.items, greedy_bytes)) return "walk_sampled active=0 differs from predecessor tf_fn_df2_walk bytes";
        }
        return null;
    }

    pub fn count(self: *Probe) usize {
        return self.len;
    }

    pub fn reference(_: *Probe, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    kernels: ops.Kernels,
    probes: [entries.len]Probe = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a, .kernels = try ops.Kernels.load(gpu.d) };
        errdefer self.kernels.unload();
        for (&self.probes, entries) |*probe, entry| probe.* = .{
            .a = a,
            .arena = .init(a),
            .rig = .{ .gpu = gpu, .s = s },
            .kernels = &self.kernels,
            .entry = entry,
        };
        errdefer for (&self.probes) |*probe| probe.deinit();
        for (&self.probes) |*probe| try list.append(a, probe.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.probes) |*probe| probe.deinit();
        self.kernels.unload();
        self.a.destroy(self);
    }
};

test "Flash Next CUDA DFlash2 sampled-walk and batched-absorb contract covers 3 kernels and 3 controls" {
    std.mem.doNotOptimizeAway(&Probe.vt);
    try std.testing.expectEqual(@as(usize, 6), entries.len);
    for (entries) |e| try std.testing.expect(std.mem.indexOf(u8, spec(e).name, symbol(e.kind)) != null);
    const u_val = uniform24(0x51a7_c0de_1234_5678, 19, 42);
    try std.testing.expect(u_val > 0.0 and u_val < 1.0);
    try std.testing.expectEqual(u_val, uniform24(0x51a7_c0de_1234_5678, 19, 42));
}

fn fp64ProposalScore(logit: f32, temp: f64, u: f32) f64 {
    return @as(f64, logit) / @max(temp, 1e-6) + 0.7 * (-@log(-@log(@as(f64, u))));
}

fn fp32SampledScore(logit: f32, temp: f64, u: f32) f32 {
    const inv_temp: f32 = @floatCast(1.0 / @max(temp, 1e-6));
    const gumbel: f32 = 0.7 * (-@log(-@log(u)));
    return logit * inv_temp + gumbel;
}

test "Flash Next CUDA DFlash2 sampled-walk FP32 reference matches FP64 proposal reference near ties" {
    const t = std.testing;
    const u_min: f32 = 0.5 * (1.0 / 16777216.0);
    const u_max: f32 = @bitCast(@as(u32, 0x3F7FFFFF));

    // 1. Score-level bound across ordinary + extreme temperatures and CDF uniform boundaries (u -> 0+, u -> 1-).
    for ([_]f64{ 1e-6, 0.05, 0.3, 0.7, 1.0, 2.0, 10.0 }) |temp| {
        const eff_t = @max(temp, 1e-6);
        for ([_]f32{ -20.0, -5.0, -0.1, 0.0, 0.1, 5.0, 20.0 }) |logit| {
            for ([_]f32{ u_min, 0.25, 0.5, 0.999, u_max }) |u| {
                const s32: f64 = fp32SampledScore(logit, temp, u);
                const s64: f64 = @as(f32, @floatCast(fp64ProposalScore(logit, temp, u)));
                const diff = @abs(s32 - s64);
                try t.expect(diff / @max(@abs(s64), 1.0) <= 5e-7);
                try t.expect(diff * eff_t <= 5e-6);
            }
        }
    }

    // 2. Near-tie chains match FP64 for margins >= 1e-5; any sub-ULP flip stays within 5e-6.
    const zeros_rank: [64 * ref.RANK]f32 = @splat(0);
    var ui: [cfg.draft_rows * ref.TOPK]u32 = undefined;
    var uv: [cfg.draft_rows * ref.TOPK]f32 = undefined;
    var got: [1 + cfg.draft_rows]u32 = undefined;
    var want64: [1 + cfg.draft_rows]u32 = undefined;

    for ([_]f64{ 0.05, 0.7, 1.0, 2.0 }) |temp| {
        for ([_]f64{ 1e-3, 1e-4, 1e-5, 1e-6 }) |delta| {
            for (0..32) |trial| {
                const seed: u64 = 0x1000 + trial * 17;
                const pos: u64 = 31 + trial * 5;
                want64[0] = 2;
                for (0..cfg.draft_rows) |e| {
                    for (0..ref.TOPK) |ci| {
                        const cand: u32 = @intCast((e * 11 + ci * 3 + trial) % 64);
                        ui[e * ref.TOPK + ci] = cand;
                        uv[e * ref.TOPK + ci] = -10.0;
                    }
                    const id_a = ui[e * ref.TOPK + 0];
                    const id_b = ui[e * ref.TOPK + 1];
                    const u_a = uniform24(seed, @intCast(pos + e), id_a);
                    const u_b = uniform24(seed, @intCast(pos + e), id_b);
                    const logit_a: f32 = 4.0;
                    const g_a = 0.7 * (-@log(-@log(@as(f64, u_a))));
                    const g_b = 0.7 * (-@log(-@log(@as(f64, u_b))));
                    const logit_b: f32 = @floatCast(@as(f64, logit_a) + temp * (g_a - g_b - delta));
                    uv[e * ref.TOPK + 0] = logit_a;
                    uv[e * ref.TOPK + 1] = logit_b;
                    const s64_a: f32 = @floatCast(fp64ProposalScore(logit_a, temp, u_a));
                    const s64_b: f32 = @floatCast(fp64ProposalScore(logit_b, temp, u_b));
                    want64[1 + e] = if (s64_b > s64_a) id_b else id_a;
                }
                const sp: ops.SampleParam = .{ .seed = seed, .position = pos, .inv_temp = @floatCast(1.0 / temp), .active = 1 };
                evalWalk(cfg.draft_rows, 64, 0.0, sp, .{ &uv, zeros_rank[0 .. cfg.draft_rows * ref.RANK], &zeros_rank, &zeros_rank }, &ui, &got);
                if (delta >= 1e-5) {
                    try t.expectEqualSlices(u32, &want64, &got);
                } else {
                    for (0..cfg.draft_rows) |e| {
                        if (got[1 + e] == want64[1 + e]) continue;
                        const id_a = ui[e * ref.TOPK + 0];
                        const id_b = ui[e * ref.TOPK + 1];
                        const sa = fp64ProposalScore(uv[e * ref.TOPK + 0], temp, uniform24(seed, @intCast(pos + e), id_a));
                        const sb = fp64ProposalScore(uv[e * ref.TOPK + 1], temp, uniform24(seed, @intCast(pos + e), id_b));
                        try t.expect(@abs(sa - sb) / @max(@abs(sa), 1.0) <= 5e-7 or @abs(sa - sb) <= 5e-6);
                    }
                }
            }
        }
    }
}
