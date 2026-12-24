//! Actual CUDA recur and multi-slab pipeline contracts for fn_gdn_wy with red controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const api = flash.gdn_wy_contract;
const prep = @import("contract_gdn_wy_prep.zig");
const rig_ = @import("contract_rig.zig");
const check_ = @import("check.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const wy = api.layout;

const state_n = prep.state_n;
const value_n = prep.value_n;
const slab_rows = prep.slab_rows;

const pipe_served = [_]c.Shape{
    .{ .rows = 64, .n = value_n, .k = wy.dk },   .{ .rows = 65, .n = value_n, .k = wy.dk },
    .{ .rows = 129, .n = value_n, .k = wy.dk },  .{ .rows = 257, .n = value_n, .k = wy.dk },
    .{ .rows = 1024, .n = value_n, .k = wy.dk }, .{ .rows = 1025, .n = value_n, .k = wy.dk },
};
const pipe_inplace_served = [_]c.Shape{
    .{ .rows = 64, .n = value_n, .k = wy.dk },  .{ .rows = 65, .n = value_n, .k = wy.dk },
    .{ .rows = 129, .n = value_n, .k = wy.dk }, .{ .rows = 1025, .n = value_n, .k = wy.dk },
};

pub const RecurFault = enum { none, swapped_wu };

pub const RecurCase = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    recur_fn: cuda.Function,
    inplace: bool,
    fault: RecurFault = .none,
    rows: usize = 0,
    nc: u32 = 0,
    stress_fill: bool = false,
    ins: [8]u64 = @splat(0),
    outs: [2]u64 = @splat(0),
    lens: [2]usize = @splat(0),
    q_h: []f32 = &.{},
    k_h: []f32 = &.{},
    w_h: []f32 = &.{},
    u_h: []f32 = &.{},
    m_h: []f32 = &.{},
    g_h: []f32 = &.{},
    ge_h: []f32 = &.{},
    fresh: []f32 = &.{},

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, recur_fn: cuda.Function, inplace: bool, fault: RecurFault) RecurCase {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .recur_fn = recur_fn, .inplace = inplace, .fault = fault };
    }
    pub fn deinit(self: *RecurCase) void {
        self.arena.deinit();
        self.rig.deinit();
    }
    pub fn kernel(self: *RecurCase) g.Kernel {
        return .{ .spec = .{
            .name = if (self.fault == .swapped_wu) "control: CUDA fn_gdn_wy_recur swaps W and U" else if (self.inplace) "cuda fn_gdn_wy_recur in-place" else "cuda fn_gdn_wy_recur separate-state",
            .accum = .f32,
            .depth = prep.depth,
            .out = .f32,
            .in_place = self.inplace,
            .served = &prep.prep_served,
            .tiles = .{ .{ .size = wy.chunk, .min = 1 }, .{ .size = value_n, .min = value_n, .step = value_n }, .{ .size = wy.dk, .min = wy.dk, .step = wy.dk } },
        }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }
    const vt = g.hooks(RecurCase);

    pub fn prepare(self: *RecurCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows < 1 or shape.rows > slab_rows or shape.n != value_n or shape.k != wy.dk) return false;
        self.rows = shape.rows;
        self.nc = wy.nChunks(shape.rows);
        self.stress_fill = fill == .stress;
        const a = self.arena.allocator();
        const data = try prep.allocNormalized(a, shape.rows, seed, shape.rows >= 64);
        self.q_h = data.q;
        self.k_h = data.k;
        self.fresh = data.st;
        if (fill == .stress) prep.fillRecurStress(self.q_h, self.k_h, data.v, data.gb, self.fresh, shape.rows);
        const hdr: usize = @as(usize, self.nc) * wy.nv;
        self.w_h = try a.alloc(f32, hdr * wy.chunk * wy.dk);
        self.u_h = try a.alloc(f32, hdr * wy.chunk * wy.dv);
        self.m_h = try a.alloc(f32, hdr * wy.chunk * wy.chunk);
        self.g_h = try a.alloc(f32, hdr * wy.chunk);
        self.ge_h = try a.alloc(f32, hdr);
        wy.prepRef(f32, self.q_h, self.k_h, data.v, data.gb, shape.rows, self.w_h, self.u_h, self.m_h, self.g_h, self.ge_h);
        if (fill == .nonfinite) {
            for ([_]usize{ 0, 1, 2, 3 }) |hk| {
                for (0..shape.rows) |r| {
                    @memset(self.q_h[(r * wy.nk + hk) * wy.dk ..][0..wy.dk], 1);
                    @memset(self.k_h[(r * wy.nk + hk) * wy.dk ..][0..wy.dk], 0);
                }
            }
            for (0..8) |hv| {
                for (0..self.nc) |ci| {
                    const chv = ci * wy.nv + hv;
                    @memset(self.w_h[chv * wy.chunk * wy.dk ..][0 .. wy.chunk * wy.dk], 0);
                    @memset(self.u_h[chv * wy.chunk * wy.dv ..][0 .. wy.chunk * wy.dv], 0);
                    @memset(self.m_h[chv * wy.chunk * wy.chunk ..][0 .. wy.chunk * wy.chunk], 0);
                    @memset(self.g_h[chv * wy.chunk ..][0..wy.chunk], 0);
                    self.ge_h[chv] = 0;
                }
                @memset(self.fresh[hv * wy.dv * wy.dk ..][0 .. wy.dv * wy.dk], 1);
            }
            self.q_h[(1 * wy.nk + 0) * wy.dk] = std.math.nan(f32);
            self.fresh[2 * wy.dv * wy.dk] = std.math.nan(f32);
            self.q_h[(0 * wy.nk + 2) * wy.dk] = std.math.inf(f32);
            @memset(self.q_h[(0 * wy.nk + 3) * wy.dk ..][0..wy.dk], -1);
            self.q_h[(0 * wy.nk + 3) * wy.dk] = -std.math.inf(f32);
        }
        self.ins[0] = try self.rig.input(std.mem.sliceAsBytes(self.q_h));
        self.ins[1] = try self.rig.input(std.mem.sliceAsBytes(self.k_h));
        self.ins[2] = try self.rig.input(std.mem.sliceAsBytes(self.g_h));
        self.ins[3] = try self.rig.input(std.mem.sliceAsBytes(self.ge_h));
        self.ins[4] = try self.rig.input(std.mem.sliceAsBytes(self.w_h));
        self.ins[5] = try self.rig.input(std.mem.sliceAsBytes(self.u_h));
        self.ins[6] = try self.rig.input(std.mem.sliceAsBytes(self.m_h));
        self.ins[7] = if (self.inplace) 0 else try self.rig.input(std.mem.sliceAsBytes(self.fresh));
        self.lens = .{ shape.rows * value_n, state_n };
        self.outs[0] = try self.rig.output(self.lens[0] * 4);
        self.outs[1] = try self.rig.output(self.lens[1] * 4);
        return true;
    }

    pub fn run(self: *RecurCase) !void {
        if (self.inplace) {
            const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.outs[1], .len = self.lens[1] * 4 };
            try b.upload(0, std.mem.sliceAsBytes(self.fresh));
        }
        const swapped = self.fault == .swapped_wu;
        var rc: cuda.Args = .{};
        rc.add(self.ins[0]);
        rc.add(self.ins[1]);
        rc.add(self.ins[2]);
        rc.add(self.ins[3]);
        rc.add(if (swapped) self.ins[5] else self.ins[4]);
        rc.add(if (swapped) self.ins[4] else self.ins[5]);
        rc.add(self.ins[6]);
        rc.add(if (self.inplace) self.outs[1] else self.ins[7]);
        rc.add(self.outs[0]);
        rc.add(self.outs[1]);
        rc.add(@as(c_int, @intCast(self.nc)));
        rc.add(@as(c_int, @intCast(self.rows)));
        try cuda.launch.launch(self.recur_fn, .{ .grid = .{ .x = wy.nv, .y = wy.dv / wy.dv_tile }, .block = .{ .x = 64 } }, self.rig.s, &rc);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *RecurCase) usize {
        return self.lens[0] + self.lens[1];
    }

    pub fn reference(self: *RecurCase, want: []f64, mag: []f64) !void {
        if (self.stress_fill) {
            prep.fillStressOut(self.rows, .none, .sequential, want);
            for (mag, want) |*m, w| m.* = @abs(w);
            return;
        }
        const a = self.arena.allocator();
        const q64 = try a.alloc(f64, self.q_h.len);
        const k64 = try a.alloc(f64, self.k_h.len);
        const w64 = try a.alloc(f64, self.w_h.len);
        const u64s = try a.alloc(f64, self.u_h.len);
        const m64 = try a.alloc(f64, self.m_h.len);
        const g64 = try a.alloc(f64, self.g_h.len);
        const ge64 = try a.alloc(f64, self.ge_h.len);
        const st64 = try a.alloc(f64, self.fresh.len);
        for (q64, self.q_h) |*d, s| d.* = s;
        for (k64, self.k_h) |*d, s| d.* = s;
        for (w64, self.w_h) |*d, s| d.* = s;
        for (u64s, self.u_h) |*d, s| d.* = s;
        for (m64, self.m_h) |*d, s| d.* = s;
        for (g64, self.g_h) |*d, s| d.* = s;
        for (ge64, self.ge_h) |*d, s| d.* = s;
        for (st64, self.fresh) |*d, s| d.* = s;
        wy.recurRef(f64, false, q64, k64, w64, u64s, m64, g64, ge64, st64, self.rows, want[self.lens[0]..], want[0..self.lens[0]]);
        for (mag, want) |*m, w| m.* = @abs(w) + 1.0;
    }

    pub fn bounds(self: *RecurCase, want: []const f64, _: []const f64, allow: []f64) !void {
        if (self.stress_fill) return;
        for (allow, want, 0..) |*l, w, i| {
            const base = if (i < self.lens[0]) 4e-3 + 8e-3 * @abs(w) else 2e-3 + 4e-3 * @abs(w);
            l.* = @max(l.*, base);
        }
    }

    pub fn simulate(self: *RecurCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (!self.stress_fill) return error.InvalidWitness;
        prep.fillStressOut(self.rows, acc, order, out);
    }
};

pub const PipeFault = enum { none, swapped_keys, dropped_tail };

pub const PipelineCase = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    prep_fn: cuda.Function,
    recur_fn: cuda.Function,
    baseline: cuda.Function,
    inplace: bool,
    fault: PipeFault = .none,
    rows: usize = 0,
    stress_fill: bool = false,
    ins: [5]u64 = @splat(0),
    outs: [2]u64 = @splat(0),
    lens: [2]usize = @splat(0),
    scratch: u64 = 0,
    base_ys: u64 = 0,
    base_st: u64 = 0,
    fresh: []f32 = &.{},
    seen: std.ArrayList(u8) = .empty,
    message: [160]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, prep_fn: cuda.Function, recur_fn: cuda.Function, baseline: cuda.Function, inplace: bool, fault: PipeFault) PipelineCase {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .prep_fn = prep_fn, .recur_fn = recur_fn, .baseline = baseline, .inplace = inplace, .fault = fault };
    }
    pub fn deinit(self: *PipelineCase) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.arena.deinit();
        self.rig.deinit();
    }
    pub fn kernel(self: *PipelineCase) g.Kernel {
        return .{ .spec = .{
            .name = switch (self.fault) {
                .swapped_keys => "control: CUDA fn_gdn_wy pipeline swaps q and k",
                .dropped_tail => "control: CUDA fn_gdn_wy pipeline drops tail row",
                .none => if (self.inplace) "cuda fn_gdn_wy pipeline in-place" else "cuda fn_gdn_wy pipeline separate-state",
            },
            .accum = .f32,
            .depth = prep.depth,
            .out = .f32,
            .nan = .{ .stated = "nonfinite inputs propagate as nonfinite in affected heads while unaffected heads match fn_gdn_rows_to" },
            .in_place = self.inplace,
            .served = if (self.inplace) &pipe_inplace_served else &pipe_served,
            .tiles = .{ .{ .size = wy.chunk, .min = 1 }, .{ .size = value_n, .min = value_n, .step = value_n }, .{ .size = wy.dk, .min = wy.dk, .step = wy.dk } },
        }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }
    const vt = g.hooks(PipelineCase);

    pub fn prepare(self: *PipelineCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows < 1 or shape.rows > 2048 or shape.n != value_n or shape.k != wy.dk) return false;
        self.rows = shape.rows;
        self.stress_fill = fill == .stress;
        const data = try prep.allocNormalized(self.arena.allocator(), shape.rows, seed, shape.rows >= 64);
        self.fresh = data.st;
        if (fill == .stress) prep.fillRecurStress(data.q, data.k, data.v, data.gb, self.fresh, shape.rows);
        if (fill == .nonfinite) {
            data.q[(1 * wy.nk + 0) * wy.dk] = std.math.nan(f32);
            data.k[(2 * wy.nk + 1) * wy.dk + 3] = std.math.inf(f32);
            data.v[(0 * wy.nv + 4) * wy.dv] = -std.math.inf(f32);
            data.gb[(3 * wy.nv + 5) * 2 + 1] = std.math.nan(f32);
            self.fresh[6 * wy.dv * wy.dk] = std.math.nan(f32);
        }
        self.ins[0] = try self.rig.input(std.mem.sliceAsBytes(data.q));
        self.ins[1] = try self.rig.input(std.mem.sliceAsBytes(data.k));
        self.ins[2] = try self.rig.input(std.mem.sliceAsBytes(data.v));
        self.ins[3] = try self.rig.input(std.mem.sliceAsBytes(data.gb));
        self.ins[4] = try self.rig.input(std.mem.sliceAsBytes(self.fresh));
        self.lens = .{ shape.rows * value_n, state_n };
        self.outs[0] = try self.rig.output(self.lens[0] * 4);
        self.outs[1] = try self.rig.output(self.lens[1] * 4);
        self.scratch = try self.rig.scratch(wy.scratchBytes(@min(shape.rows, slab_rows)));
        self.base_ys = try self.rig.scratch(self.lens[0] * 4);
        self.base_st = try self.rig.scratch(self.lens[1] * 4);
        return true;
    }

    pub fn run(self: *PipelineCase) !void {
        if (self.inplace) {
            const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.outs[1], .len = self.lens[1] * 4 };
            try b.upload(0, std.mem.sliceAsBytes(self.fresh));
        }
        const WyStub = struct { prep: cuda.Function, recur: cuda.Function, scratch: struct { ptr: u64 }, max_chunks: u32 };
        var ks = struct { pdl: bool = false, gdn_wy: ?WyStub }{ .gdn_wy = .{
            .prep = self.prep_fn,
            .recur = self.recur_fn,
            .scratch = .{ .ptr = self.scratch },
            .max_chunks = wy.nChunks(slab_rows),
        } };
        var owner = .{ .k = &ks, .stream = self.rig.s };
        const swapped = self.fault == .swapped_keys;
        const rows = if (self.fault == .dropped_tail) @max(self.rows - 1, 1) else self.rows;
        try api.ops.wy(&owner, self.ins[@intFromBool(swapped)], self.ins[@intFromBool(!swapped)], self.ins[2], self.ins[3], if (self.inplace) self.outs[1] else self.ins[4], if (self.inplace) 0 else self.outs[1], rows, self.outs[0]);
        try self.rig.s.synchronize();
    }

    fn f32At(bytes: []const u8, i: usize) f32 {
        return @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
    }

    fn runBaseline(self: *PipelineCase) !struct { ys: []const u8, st: []const u8 } {
        var a: cuda.Args = .{};
        for (self.ins) |ptr| a.add(ptr);
        a.add(self.base_st);
        a.add(@as(c_int, @intCast(self.rows)));
        a.add(self.base_ys);
        try cuda.launch.launch(self.baseline, .{ .grid = .{ .x = wy.nv, .y = wy.dv / 16 }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
        const ys_b = try self.arena.allocator().dupe(u8, try self.rig.bytes(self.base_ys, self.lens[0] * 4));
        const st_b = try self.arena.allocator().dupe(u8, try self.rig.bytes(self.base_st, self.lens[1] * 4));
        return .{ .ys = ys_b, .st = st_b };
    }

    pub fn check(self: *PipelineCase, gate: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const ys_bytes = self.seen.items[0 .. self.lens[0] * 4];
        const st_bytes = self.seen.items[self.lens[0] * 4 ..];
        const base = try self.runBaseline();
        if (gate == .nonfinite) {
            var bad_heads: usize = 0;
            for (0..self.rows) |r| {
                for (0..wy.nv) |hv| {
                    for (0..wy.dv) |dv| {
                        const idx = (r * wy.nv + hv) * wy.dv + dv;
                        const gval = f32At(ys_bytes, idx);
                        if (hv >= 8) {
                            if (!std.math.isFinite(gval)) return try std.fmt.bufPrint(&self.message, "unaffected head {d} leaked nonfinite readout", .{hv});
                        } else if (!std.math.isFinite(gval)) bad_heads += 1;
                    }
                }
            }
            for (8..wy.nv) |hv| {
                for (0..wy.dv * wy.dk) |i| {
                    if (!std.math.isFinite(f32At(st_bytes, hv * wy.dv * wy.dk + i))) return try std.fmt.bufPrint(&self.message, "unaffected head {d} leaked nonfinite state", .{hv});
                }
            }
            if (bad_heads == 0) return "planted nonfinite inputs produced no nonfinite outputs";
            return null;
        }
        for (0..self.lens[0]) |i| {
            const gval = f32At(ys_bytes, i);
            const bval = f32At(base.ys, i);
            if (!std.math.isFinite(gval)) return try std.fmt.bufPrint(&self.message, "nonfinite readout at {d}", .{i});
            const bits: u32 = @bitCast(gval);
            if ((bits & 0xFFFF) != 0) return try std.fmt.bufPrint(&self.message, "readout {d} is not BF16-rounded", .{i});
            const diff = @abs(gval - bval);
            if (diff > 4e-3 + 8e-3 * @abs(bval)) return try std.fmt.bufPrint(&self.message, "readout {d} differs by {e:.4} from fn_gdn_rows_to", .{ i, diff });
        }
        for (0..self.lens[1]) |i| {
            const gval = f32At(st_bytes, i);
            const bval = f32At(base.st, i);
            if (!std.math.isFinite(gval)) return try std.fmt.bufPrint(&self.message, "nonfinite state at {d}", .{i});
            const diff = @abs(gval - bval);
            if (diff > 4e-3 + 4e-3 * @abs(bval)) return try std.fmt.bufPrint(&self.message, "state {d} differs by {e:.4} from fn_gdn_rows_to", .{ i, diff });
        }
        return null;
    }

    pub fn count(self: *PipelineCase) usize {
        return self.lens[0] + self.lens[1];
    }

    pub fn reference(self: *PipelineCase, want: []f64, mag: []f64) !void {
        if (!self.stress_fill) return error.InvalidWitness;
        prep.fillStressOut(self.rows, .none, .sequential, want);
        for (mag, want) |*m, w| m.* = @abs(w);
    }

    pub fn simulate(self: *PipelineCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (!self.stress_fill) return error.InvalidWitness;
        prep.fillStressOut(self.rows, acc, order, out);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    active: bool = false,
    image: cuda.Module = undefined,
    preps: [2]prep.PrepCase = undefined,
    recurs: [3]RecurCase = undefined,
    pipes: [4]PipelineCase = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel), baseline: cuda.Function) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a };
        if (try gpu.ctx.capability() < 80) return self;
        self.image = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_gdn_wy);
        errdefer self.image.unload();
        const prep_fn = try self.image.function(wy.prep_symbol);
        const recur_fn = try self.image.function(wy.recur_symbol);
        self.preps = .{ .init(gpu, s, prep_fn, .none), .init(gpu, s, prep_fn, .swapped_keys) };
        self.recurs = .{ .init(gpu, s, recur_fn, false, .none), .init(gpu, s, recur_fn, true, .none), .init(gpu, s, recur_fn, false, .swapped_wu) };
        self.pipes = .{
            .init(gpu, s, prep_fn, recur_fn, baseline, false, .none),
            .init(gpu, s, prep_fn, recur_fn, baseline, true, .none),
            .init(gpu, s, prep_fn, recur_fn, baseline, false, .swapped_keys),
            .init(gpu, s, prep_fn, recur_fn, baseline, false, .dropped_tail),
        };
        self.active = true;
        errdefer self.deinitCases();
        for (&self.preps) |*item| try kernels.append(a, item.kernel());
        for (&self.recurs) |*item| try kernels.append(a, item.kernel());
        for (&self.pipes) |*item| try kernels.append(a, item.kernel());
        return self;
    }

    fn deinitCases(self: *Set) void {
        for (&self.preps) |*item| item.deinit();
        for (&self.recurs) |*item| item.deinit();
        for (&self.pipes) |*item| item.deinit();
    }

    pub fn deinit(self: *Set) void {
        if (self.active) {
            self.deinitCases();
            self.image.unload();
        }
        self.a.destroy(self);
    }
};
