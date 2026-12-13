//! Actual parallel-V recurrence, all states and both cuts, against the frozen two-thread CUDA predecessor.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const api = flash.gdn_vsplit_contract;
const rig_ = @import("contract_rig.zig");
const check_ = @import("check.zig");
const stress = @import("gdn_vsplit_stress.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const layout = api.layout;
const state_n = layout.nv * layout.dv * layout.dk;
const value_n = layout.nv * layout.dv;
const key_n = layout.nk * layout.dk;

pub fn cutRows(rows: usize, seam: usize) [2]usize {
    std.debug.assert(rows >= 2);
    return .{ @min(seam, rows - 1), @min(seam + 16, rows) };
}

pub const Fault = enum { none, swapped_keys, shifted_cut };
const served = [_]c.Shape{
    .{ .rows = 15, .n = value_n, .k = layout.dk },  .{ .rows = 16, .n = value_n, .k = layout.dk },
    .{ .rows = 17, .n = value_n, .k = layout.dk },  .{ .rows = 64, .n = value_n, .k = layout.dk },
    .{ .rows = 65, .n = value_n, .k = layout.dk },  .{ .rows = 129, .n = value_n, .k = layout.dk },
    .{ .rows = 257, .n = value_n, .k = layout.dk }, .{ .rows = 1024, .n = value_n, .k = layout.dk },
};
fn depth(_: c.Shape) usize {
    return layout.dk;
}

pub const Case = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    candidate: cuda.Function,
    baseline: cuda.Function,
    inplace: bool,
    seam: usize,
    fault: Fault = .none,
    rows: usize = 0,
    ins: [5]u64 = @splat(0),
    outs: [4]u64 = @splat(0),
    lengths: [4]usize = @splat(0),
    cuts: [2]api.Cut = .{ .{}, .{} },
    fresh: []f32 = &.{},
    base: u64 = 0,
    stress_fill: bool = false,
    seen: std.ArrayList(u8) = .empty,
    message: [160]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, candidate: cuda.Function, baseline: cuda.Function, inplace: bool, seam: usize, fault: Fault) Case {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .candidate = candidate, .baseline = baseline, .inplace = inplace, .seam = seam, .fault = fault };
    }
    pub fn deinit(self: *Case) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.arena.deinit();
        self.rig.deinit();
    }
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = .{
            .name = switch (self.fault) {
                .swapped_keys => "control: CUDA fn_gdn_chain_v8 swaps q and k",
                .shifted_cut => "control: CUDA fn_gdn_chain_v8 shifts the first snapshot row",
                .none => if (self.inplace) "cuda fn_gdn_chain_v8 in-place cut16" else if (self.seam == 15) "cuda fn_gdn_chain_v8 separate-state cut15" else "cuda fn_gdn_chain_v8 separate-state cut17",
            },
            .accum = .f32,
            .depth = depth,
            .out = .f32,
            .nan = .{ .stated = "all readout, final-state and cut bytes equal the frozen two-thread recurrence, including nonfinite inputs" },
            .replaces = "tf_ref_gdn_vsplit_chain: frozen single-rank two-thread recurrence",
            .in_place = self.inplace,
            .served = &served,
            .tiles = .{ .{ .size = 16, .min = 2 }, .{ .size = value_n, .min = value_n, .step = value_n }, .{ .size = layout.dk, .min = layout.dk, .step = layout.dk } },
        }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }
    const vt = g.hooks(Case);

    fn floats(self: *Case, n: usize, rng: std.Random, scale: f32) ![]f32 {
        const out = try self.arena.allocator().alloc(f32, n);
        for (out) |*v| v.* = (rng.float(f32) * 2 - 1) * scale;
        return out;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows < 2 or shape.rows > 2048 or shape.n != value_n or shape.k != layout.dk) return false;
        self.rows = shape.rows;
        self.stress_fill = fill == .stress;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const q = try self.floats(self.rows * key_n, rng, 0.0625);
        const k = try self.floats(self.rows * key_n, rng, 0.0625);
        const v = try self.floats(self.rows * value_n, rng, 1);
        const gb = try self.floats(self.rows * layout.nv * 2, rng, 1);
        self.fresh = try self.floats(state_n, rng, 0.125);
        for (0..self.rows * layout.nv) |i| {
            gb[2 * i] = 0.875 + rng.float(f32) * 0.125;
            gb[2 * i + 1] = rng.float(f32) * 0.25;
        }
        if (fill == .nonfinite) {
            q[3] = std.math.nan(f32);
            k[3 * layout.dk + 7] = std.math.inf(f32);
            v[5 * layout.dv + 17] = -std.math.inf(f32);
            gb[2 * 9 + 1] = std.math.nan(f32);
            self.fresh[11 * layout.dv * layout.dk + 7] = std.math.inf(f32);
        }
        if (fill == .stress) {
            @memset(q, 0);
            @memset(k, 0);
            @memset(v, 0);
            for (self.fresh, 0..) |*x, i| x.* = if (i % layout.dk == 0) 65536 else 1;
            @memset(k[0..key_n], 1);
            @memset(v[0..value_n], 66048);
            for (0..self.rows) |r| {
                for (0..layout.nk) |h| q[r * key_n + h * layout.dk] = 1;
                for (0..layout.nv) |h| {
                    gb[2 * (r * layout.nv + h)] = 1;
                    gb[2 * (r * layout.nv + h) + 1] = if (r == 0) 1 else 0;
                }
            }
        }
        for ([_][]const f32{ q, k, v, gb, self.fresh }, &self.ins) |values, *ptr| ptr.* = try self.rig.input(std.mem.sliceAsBytes(values));
        self.lengths = .{ self.rows * value_n * 4, state_n * 4, state_n * 4, state_n * 4 };
        var total: usize = 0;
        for (self.lengths, &self.outs) |len, *ptr| {
            ptr.* = try self.rig.output(len);
            total += len;
        }
        self.base = try self.rig.scratch(total);
        const cut = cutRows(self.rows, self.seam);
        self.cuts = .{ .{ .row = @intCast(cut[0]), .state = self.outs[2] }, .{ .row = @intCast(cut[1]), .state = self.outs[3] } };
        return true;
    }

    fn put(self: *Case, ptr: u64, bytes: []const u8) !void {
        const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = ptr, .len = bytes.len };
        try b.upload(0, bytes);
    }
    pub fn run(self: *Case) !void {
        if (self.inplace) try self.put(self.outs[1], std.mem.sliceAsBytes(self.fresh));
        var ks = struct { pdl: bool = false, gdn_vsplit: ?struct { chain_v8: cuda.Function } }{ .gdn_vsplit = .{ .chain_v8 = self.candidate } };
        var owner = .{ .k = &ks, .stream = self.rig.s };
        const swapped = self.fault == .swapped_keys;
        var cuts = self.cuts;
        if (self.fault == .shifted_cut) cuts[0].row += 1;
        try api.ops.vsplit(&owner, self.ins[@intFromBool(swapped)], self.ins[@intFromBool(!swapped)], self.ins[2], self.ins[3], if (self.inplace) self.outs[1] else self.ins[4], if (self.inplace) 0 else self.outs[1], self.rows, self.outs[0], cuts);
        try self.rig.s.synchronize();
    }
    fn frozen(self: *Case, rows: usize, state: u64, ys: u64) !void {
        var args: cuda.Args = .{};
        for (self.ins) |ptr| args.add(ptr);
        args.add(state);
        args.add(@as(c_int, @intCast(rows)));
        args.add(ys);
        try cuda.launch.launch(self.baseline, .{ .grid = .{ .x = layout.nv }, .block = .{ .x = 256 }, .shared = 49664 }, self.rig.s, &args);
    }
    pub fn replaced(self: *Case) ![]const u8 {
        const ys = self.base;
        const state = ys + self.lengths[0];
        const cut0 = state + self.lengths[1];
        const cut1 = cut0 + self.lengths[2];
        try self.frozen(self.rows, state, ys);
        try self.frozen(self.cuts[0].row, cut0, ys);
        try self.frozen(self.cuts[1].row, cut1, ys);
        return self.rig.bytes(self.base, self.count() * 4);
    }
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.replaced();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.message, "complete readout/state/cut bytes differ at{d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }
    pub fn count(self: *Case) usize {
        var n: usize = 0;
        for (self.lengths) |len| n += len / 4;
        return n;
    }
    fn stressOutput(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (!self.stress_fill) return error.InvalidWitness;
        const y_count = self.rows * value_n;
        @memset(out[0..y_count], stress.readout(acc, order));
        const first = stress.state(acc, order, 0);
        const rest = stress.state(acc, order, 1);
        for (out[y_count..], 0..) |*x, i| x.* = if (i % layout.dk == 0) first else rest;
    }
    pub fn reference(self: *Case, out: []f64, mag: []f64) !void {
        try self.stressOutput(.none, .sequential, out);
        for (mag, out) |*m, v| m.* = @abs(v);
    }
    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.stressOutput(acc, order, out);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    image: cuda.Module,
    cases: [5]Case = undefined,
    made: usize = 0,
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel), controls: cuda.Module) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a, .image = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_gdn_vsplit) };
        errdefer self.image.unload();
        const candidate = try self.image.function(layout.symbol);
        try candidate.allowDynamicShared(layout.smem_bytes);
        const baseline = try controls.function("tf_ref_gdn_vsplit_chain");
        try baseline.allowDynamicShared(49664);
        errdefer for (self.cases[0..self.made]) |*item| item.deinit();
        for (&self.cases, 0..) |*item, i| {
            const fault: Fault = if (i < 3) .none else if (i == 3) .swapped_keys else .shifted_cut;
            item.* = .init(gpu, s, candidate, baseline, i == 1, if (i < 3) 15 + i else 15, fault);
            self.made += 1;
            try kernels.append(a, item.kernel());
        }
        return self;
    }
    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.made]) |*item| item.deinit();
        self.image.unload();
        self.a.destroy(self);
    }
};
