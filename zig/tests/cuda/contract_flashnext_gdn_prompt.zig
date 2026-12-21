//! High-occupancy prompt GDN chain fn_gdn_rows_prompt under the contract: bit-equal to fn_gdn_rows_to.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const check_ = @import("check.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const nk = 16;
const nv = 48;
const dk = 128;
const dv = 128;
const key_n = nk * dk;
const value_n = nv * dv;
const state_len = nv * dv * dk * 4;

fn noSums(_: c.Shape) usize {
    return 0;
}

const served = [_]c.Shape{
    .{ .rows = 1, .n = value_n, .k = dk },
    .{ .rows = 15, .n = value_n, .k = dk },
    .{ .rows = 16, .n = value_n, .k = dk },
    .{ .rows = 17, .n = value_n, .k = dk },
    .{ .rows = 64, .n = value_n, .k = dk },
    .{ .rows = 129, .n = value_n, .k = dk },
};

pub const Mode = enum { separate, in_place, swapped_keys };

pub const Case = struct {
    rig: rig_.Rig,
    candidate: cuda.Function,
    baseline: cuda.Function,
    mode: Mode,
    rows: usize = 0,
    ins: [5]u64 = @splat(0),
    outs: [2]u64 = @splat(0),
    lens: [2]usize = @splat(0),
    base: u64 = 0,
    fresh: ?[]u8 = null,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Case) void {
        if (self.fresh) |f| self.rig.gpu.gpa.free(f);
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{
            .ctx = self,
            .vt = &vt,
            .control = if (self.mode == .swapped_keys) .shapes else null,
            .spec = .{
                .name = switch (self.mode) {
                    .separate => "cuda flashnext DeltaNet prompt chain fn_gdn_rows_prompt separate-state",
                    .in_place => "cuda flashnext DeltaNet prompt chain fn_gdn_rows_prompt in-place",
                    .swapped_keys => "control: cuda flashnext fn_gdn_rows_prompt swaps q and k",
                },
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "ys and final state bit-equal to fn_gdn_rows_to, non-finite inputs included" },
                .replaces = "fn_gdn_rows_to",
                .in_place = self.mode == .in_place,
                .tiles = .{ .{ .size = 16 }, .{}, .{} },
                .served = &served,
            },
        };
    }

    const vt = g.hooks(Case);

    fn f32s(self: *Case, n: usize, r: std.Random, lo: f32, hi: f32) ![]f32 {
        const v = try self.rig.gpu.gpa.alloc(f32, n);
        for (v) |*x| x.* = lo + r.float(f32) * (hi - lo);
        return v;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        if (self.fresh) |f| a.free(f);
        self.fresh = null;
        if (shape.rows == 0 or shape.rows > 256 or shape.n != value_n or shape.k != dk) return false;
        self.rows = shape.rows;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x70726d70);
        const r = prng.random();
        const qn = try self.f32s(self.rows * key_n, r, -0.1, 0.1);
        defer a.free(qn);
        const kn = try self.f32s(self.rows * key_n, r, -0.1, 0.1);
        defer a.free(kn);
        const v = try self.f32s(self.rows * value_n, r, -1, 1);
        defer a.free(v);
        const gb = try self.f32s(self.rows * nv * 2, r, 0.5, 1.0);
        defer a.free(gb);
        const st = try self.f32s(nv * dv * dk, r, -0.5, 0.5);
        defer a.free(st);
        if (fill == .nonfinite) {
            qn[3] = std.math.nan(f32);
            kn[7] = std.math.inf(f32);
            v[11] = -std.math.inf(f32);
            gb[1] = std.math.nan(f32);
            st[dv * dk + 5] = std.math.inf(f32);
        }
        for ([_][]const f32{ qn, kn, v, gb, st }, &self.ins) |buf, *dst| {
            dst.* = try self.rig.input(std.mem.sliceAsBytes(buf));
        }
        self.lens = .{ self.rows * value_n * 4, state_len };
        for (self.lens, &self.outs) |len, *dst| dst.* = try self.rig.output(len);
        self.base = try self.rig.scratch(self.lens[0] + self.lens[1]);
        if (self.mode == .in_place) self.fresh = try a.dupe(u8, std.mem.sliceAsBytes(st));
        return true;
    }

    pub fn run(self: *Case) !void {
        if (self.fresh) |f| {
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.outs[1], .len = f.len }).upload(0, f);
        }
        const swapped = self.mode == .swapped_keys;
        var a: cuda.Args = .{};
        a.add(self.ins[@intFromBool(swapped)]);
        a.add(self.ins[@intFromBool(!swapped)]);
        a.add(self.ins[2]);
        a.add(self.ins[3]);
        a.add(if (self.mode == .in_place) self.outs[1] else self.ins[4]);
        a.add(self.outs[1]);
        a.add(@as(c_int, @intCast(self.rows)));
        a.add(self.outs[0]);
        try cuda.launch.launch(self.candidate, .{ .grid = .{ .x = nv, .y = dv / 32 }, .block = .{ .x = 512 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        var a: cuda.Args = .{};
        for (self.ins) |ptr| a.add(ptr);
        a.add(self.base + self.lens[0]);
        a.add(@as(c_int, @intCast(self.rows)));
        a.add(self.base);
        try cuda.launch.launch(self.baseline, .{ .grid = .{ .x = nv, .y = dv / 16 }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, self.count());
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.replaced();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "bytes differ from fn_gdn_rows_to from byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *Case) usize {
        return self.lens[0] + self.lens[1];
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

pub const WyCase = struct {
    const wy_recur_smem: u32 = 3 * 32 * 132 * 4 + 2 * 32 * 36 * 4 + 32 * 4;
    rig: rig_.Rig,
    prep: cuda.Function,
    recur: cuda.Function,
    baseline: cuda.Function,
    mode: Mode,
    rows: usize = 0,
    nonfinite: bool = false,
    ins: [5]u64 = @splat(0),
    outs: [2]u64 = @splat(0),
    lens: [2]usize = @splat(0),
    w_buf: u64 = 0,
    u_buf: u64 = 0,
    g_buf: u64 = 0,
    base: u64 = 0,
    fresh: ?[]u8 = null,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *WyCase) void {
        if (self.fresh) |f| self.rig.gpu.gpa.free(f);
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    pub fn kernel(self: *WyCase) g.Kernel {
        return .{
            .ctx = self,
            .vt = &vt,
            .control = if (self.mode == .swapped_keys) .shapes else null,
            .spec = .{
                .name = switch (self.mode) {
                    .separate => "cuda flashnext DeltaNet chunkwise WY fn_gdn_wy_prep + fn_gdn_wy_recur separate-state",
                    .in_place => "cuda flashnext DeltaNet chunkwise WY fn_gdn_wy_prep + fn_gdn_wy_recur in-place",
                    .swapped_keys => "control: cuda flashnext fn_gdn_wy_prep + fn_gdn_wy_recur swaps q and k",
                },
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "lossy TF32/logf/expf chunkwise WY matches fn_gdn_rows_to within TF32 tolerance and propagates non-finite inputs" },
                .in_place = self.mode == .in_place,
                .tiles = .{ .{ .size = 32 }, .{}, .{} },
                .served = &served,
            },
        };
    }

    const vt = g.hooks(WyCase);

    fn f32s(self: *WyCase, n: usize, r: std.Random, lo: f32, hi: f32) ![]f32 {
        const v = try self.rig.gpu.gpa.alloc(f32, n);
        for (v) |*x| x.* = lo + r.float(f32) * (hi - lo);
        return v;
    }

    pub fn prepare(self: *WyCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        if (self.fresh) |f| a.free(f);
        self.fresh = null;
        if (shape.rows == 0 or shape.rows > 256 or shape.n != value_n or shape.k != dk) return false;
        self.rows = shape.rows;
        self.nonfinite = fill == .nonfinite;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x77797072);
        const r = prng.random();
        const qn = try self.f32s(self.rows * key_n, r, -0.05, 0.05);
        defer a.free(qn);
        const kn = try self.f32s(self.rows * key_n, r, -0.05, 0.05);
        defer a.free(kn);
        const v = try self.f32s(self.rows * value_n, r, -0.5, 0.5);
        defer a.free(v);
        const gb = try self.f32s(self.rows * nv * 2, r, 0.5, 0.99);
        defer a.free(gb);
        const st = try self.f32s(nv * dv * dk, r, -0.25, 0.25);
        defer a.free(st);
        if (self.nonfinite) {
            qn[3] = std.math.nan(f32);
            kn[7] = std.math.inf(f32);
            v[11] = -std.math.inf(f32);
            gb[1] = std.math.nan(f32);
            st[dv * dk + 5] = std.math.inf(f32);
        }
        for ([_][]const f32{ qn, kn, v, gb, st }, &self.ins) |buf, *dst| {
            dst.* = try self.rig.input(std.mem.sliceAsBytes(buf));
        }
        self.lens = .{ self.rows * value_n * 4, state_len };
        for (self.lens, &self.outs) |len, *dst| dst.* = try self.rig.output(len);
        self.w_buf = try self.rig.scratch(self.rows * value_n * 4);
        self.u_buf = try self.rig.scratch(self.rows * value_n * 4);
        self.g_buf = try self.rig.scratch(self.rows * nv * 4);
        self.base = try self.rig.scratch(self.lens[0] + self.lens[1]);
        if (self.mode == .in_place) self.fresh = try a.dupe(u8, std.mem.sliceAsBytes(st));
        return true;
    }

    pub fn run(self: *WyCase) !void {
        if (self.fresh) |f| {
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.outs[1], .len = f.len }).upload(0, f);
        }
        const swapped = self.mode == .swapped_keys;
        const q_ptr = self.ins[@intFromBool(swapped)];
        const k_ptr = self.ins[@intFromBool(!swapped)];
        var pa: cuda.Args = .{};
        for ([_]u64{ k_ptr, self.ins[2], self.ins[3] }) |ptr| pa.add(ptr);
        pa.add(@as(c_int, @intCast(self.rows)));
        for ([_]u64{ self.w_buf, self.u_buf, self.g_buf }) |ptr| pa.add(ptr);
        try cuda.launch.launch(self.prep, .{ .grid = .{ .x = @intCast((self.rows + 31) / 32), .y = nv }, .block = .{ .x = 256 } }, self.rig.s, &pa);
        var ra: cuda.Args = .{};
        for ([_]u64{ q_ptr, k_ptr, self.w_buf, self.u_buf, self.g_buf, if (self.mode == .in_place) self.outs[1] else self.ins[4], self.outs[1] }) |ptr| ra.add(ptr);
        ra.add(@as(c_int, @intCast(self.rows)));
        ra.add(self.outs[0]);
        try cuda.launch.launch(self.recur, .{ .grid = .{ .x = nv, .y = 4 }, .block = .{ .x = 256 }, .shared = wy_recur_smem }, self.rig.s, &ra);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *WyCase, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        if (self.nonfinite) {
            var bad: usize = 0;
            var off: usize = 0;
            while (off + 4 <= self.seen.items.len) : (off += 4) {
                const v: f32 = @bitCast(std.mem.readInt(u32, self.seen.items[off..][0..4], .little));
                if (!std.math.isFinite(v)) bad += 1;
            }
            if (bad == 0) return "WY kernels failed to propagate non-finite inputs";
            return null;
        }
        var a: cuda.Args = .{};
        for (self.ins) |ptr| a.add(ptr);
        a.add(self.base + self.lens[0]);
        a.add(@as(c_int, @intCast(self.rows)));
        a.add(self.base);
        try cuda.launch.launch(self.baseline, .{ .grid = .{ .x = nv, .y = dv / 16 }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
        const want = try self.rig.bytes(self.base, self.count());
        var max_err: f64 = 0;
        var off: usize = 0;
        while (off + 4 <= want.len) : (off += 4) {
            const got: f32 = @bitCast(std.mem.readInt(u32, self.seen.items[off..][0..4], .little));
            const ref_v: f32 = @bitCast(std.mem.readInt(u32, want[off..][0..4], .little));
            if (!std.math.isFinite(got)) return "WY output produced non-finite value on finite inputs";
            const err = @abs(@as(f64, got) - @as(f64, ref_v));
            if (err > max_err) max_err = err;
            const lim = @max(5e-3, 5e-2 * @abs(@as(f64, ref_v)));
            if (err > lim) return try std.fmt.bufPrint(&self.msg, "WY differs from fn_gdn_rows_to at elem {d}: err={e:.3} lim={e:.3}", .{ off / 4, err, lim });
        }
        return null;
    }

    pub fn count(self: *WyCase) usize {
        return self.lens[0] + self.lens[1];
    }

    pub fn reference(_: *WyCase, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    cases: [3]Case = undefined,
    wy_cases: [3]WyCase = undefined,
    made: usize = 0,
    wy_made: usize = 0,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, batch: *const cuda.Module, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a };
        const candidate = try batch.function("fn_gdn_rows_prompt");
        const baseline = try batch.function("fn_gdn_rows_to");
        const wy_prep = try batch.function("fn_gdn_wy_prep");
        const wy_recur = try batch.function("fn_gdn_wy_recur");
        try wy_recur.allowDynamicShared(WyCase.wy_recur_smem);
        errdefer {
            for (self.cases[0..self.made]) |*item| item.deinit();
            for (self.wy_cases[0..self.wy_made]) |*item| item.deinit();
        }
        for (std.enums.values(Mode), &self.cases) |mode, *item| {
            item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .candidate = candidate, .baseline = baseline, .mode = mode };
            self.made += 1;
            try kernels.append(a, item.kernel());
        }
        for (std.enums.values(Mode), &self.wy_cases) |mode, *item| {
            item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .prep = wy_prep, .recur = wy_recur, .baseline = baseline, .mode = mode };
            self.wy_made += 1;
            try kernels.append(a, item.kernel());
        }
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.made]) |*item| item.deinit();
        for (self.wy_cases[0..self.wy_made]) |*item| item.deinit();
        self.a.destroy(self);
    }
};
