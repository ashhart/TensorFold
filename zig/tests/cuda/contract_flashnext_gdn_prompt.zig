//! High-occupancy prompt GDN chain fn_gdn_rows_prompt under the contract: bit-equal to fn_gdn_rows_to.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const check_ = @import("check.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const nk = 16;
const dk = 128;
const dv = 128;
const key_n = nk * dk;
const max_rows: usize = 3072;

fn noSums(_: c.Shape) usize {
    return 0;
}

fn servedFor(comptime n_v: usize) [9]c.Shape {
    const vn = n_v * dv;
    return .{
        .{ .rows = 1, .n = vn, .k = dk },
        .{ .rows = 15, .n = vn, .k = dk },
        .{ .rows = 16, .n = vn, .k = dk },
        .{ .rows = 17, .n = vn, .k = dk },
        .{ .rows = 64, .n = vn, .k = dk },
        .{ .rows = 129, .n = vn, .k = dk },
        .{ .rows = 257, .n = vn, .k = dk },
        .{ .rows = 1024, .n = vn, .k = dk },
        .{ .rows = max_rows, .n = vn, .k = dk },
    };
}

const served_48 = servedFor(48);
const served_32 = servedFor(32);

pub const Mode = enum { separate, in_place, swapped_keys };

pub const Case = struct {
    rig: rig_.Rig,
    candidate: cuda.Function,
    baseline: cuda.Function,
    nv: usize,
    mode: Mode,
    rows: usize = 0,
    ins: [5]u64 = @splat(0),
    outs: [2]u64 = @splat(0),
    lens: [2]usize = @splat(0),
    base: u64 = 0,
    fresh: ?[]u8 = null,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    fn valueN(self: *const Case) usize {
        return self.nv * dv;
    }

    fn stateLen(self: *const Case) usize {
        return self.nv * dv * dk * 4;
    }

    pub fn deinit(self: *Case) void {
        if (self.fresh) |f| self.rig.gpu.gpa.free(f);
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    pub fn kernel(self: *Case) g.Kernel {
        const is_qwen4 = self.nv == 32;
        return .{
            .ctx = self,
            .vt = &vt,
            .control = if (self.mode == .swapped_keys) .shapes else null,
            .spec = .{
                .name = switch (self.mode) {
                    .separate => if (is_qwen4) "cuda flashnext DeltaNet prompt chain fn_gdn_rows_prompt nv32 separate-state" else "cuda flashnext DeltaNet prompt chain fn_gdn_rows_prompt separate-state",
                    .in_place => if (is_qwen4) "cuda flashnext DeltaNet prompt chain fn_gdn_rows_prompt nv32 in-place" else "cuda flashnext DeltaNet prompt chain fn_gdn_rows_prompt in-place",
                    .swapped_keys => if (is_qwen4) "control: cuda flashnext fn_gdn_rows_prompt nv32 swaps q and k" else "control: cuda flashnext fn_gdn_rows_prompt swaps q and k",
                },
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "ys and final state bit-equal to fn_gdn_rows_to, non-finite inputs included" },
                .replaces = "fn_gdn_rows_to",
                .in_place = self.mode == .in_place,
                .tiles = .{ .{ .size = 16 }, .{}, .{} },
                .served = if (is_qwen4) &served_32 else &served_48,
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
        const vn = self.valueN();
        if (shape.rows == 0 or shape.rows > max_rows or shape.n != vn or shape.k != dk) return false;
        self.rows = shape.rows;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x70726d70);
        const r = prng.random();
        const qn = try self.f32s(self.rows * key_n, r, -0.1, 0.1);
        defer a.free(qn);
        const kn = try self.f32s(self.rows * key_n, r, -0.1, 0.1);
        defer a.free(kn);
        const v = try self.f32s(self.rows * vn, r, -1, 1);
        defer a.free(v);
        const gb = try self.f32s(self.rows * self.nv * 2, r, 0.5, 1.0);
        defer a.free(gb);
        const st = try self.f32s(self.nv * dv * dk, r, -0.5, 0.5);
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
        self.lens = .{ self.rows * vn * 4, self.stateLen() };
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
        try cuda.launch.launch(self.candidate, .{ .grid = .{ .x = @intCast(self.nv), .y = dv / 32 }, .block = .{ .x = 512 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        var a: cuda.Args = .{};
        for (self.ins) |ptr| a.add(ptr);
        a.add(self.base + self.lens[0]);
        a.add(@as(c_int, @intCast(self.rows)));
        a.add(self.base);
        try cuda.launch.launch(self.baseline, .{ .grid = .{ .x = @intCast(self.nv), .y = dv / 16 }, .block = .{ .x = 128 } }, self.rig.s, &a);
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

pub const Set = struct {
    a: std.mem.Allocator,
    batch_qwen4: cuda.Module,
    cases: [6]Case = undefined,
    made: usize = 0,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, batch: *const cuda.Module, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.made = 0;
        self.batch_qwen4 = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_batch_qwen4);
        errdefer self.batch_qwen4.unload();
        const groups = [_]struct { nv: usize, mod: *const cuda.Module }{
            .{ .nv = 48, .mod = batch },
            .{ .nv = 32, .mod = &self.batch_qwen4 },
        };
        errdefer {
            for (self.cases[0..self.made]) |*item| item.deinit();
        }
        for (groups) |grp| {
            const candidate = try grp.mod.function("fn_gdn_rows_prompt");
            const baseline = try grp.mod.function("fn_gdn_rows_to");
            for (std.enums.values(Mode)) |mode| {
                const item = &self.cases[self.made];
                item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .candidate = candidate, .baseline = baseline, .nv = grp.nv, .mode = mode };
                self.made += 1;
                try kernels.append(a, item.kernel());
            }
        }
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.made]) |*item| item.deinit();
        self.batch_qwen4.unload();
        self.a.destroy(self);
    }
};
