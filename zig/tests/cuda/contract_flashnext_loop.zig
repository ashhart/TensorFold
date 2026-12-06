//! The looped overlay's kernels (flashnext_loop.cu) under the contract, and planted controls that must go red.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("contract_flashnext_loop_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

pub const Kind = ref.Kind;
pub const Fault = ref.Fault;
const streams = ref.streams;
const eps = ref.eps;

/// One registration: a kernel of flashnext_loop at a mode, or a planted fault of one.
pub const Loop = struct {
    rig: Rig,
    kind: Kind,
    fault: Fault = .none,
    f: cuda.Function,
    host: ref.Host = .{},
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    ins: [7]u64 = @splat(0),
    outs: [2]u64 = @splat(0),
    const vt = g.hooks(Loop);

    pub fn deinit(self: *Loop) void {
        self.host.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    pub fn kernel(self: *Loop) g.Kernel {
        return .{ .ctx = self, .vt = &vt, .spec = ref.spec(self.kind, self.fault), .control = ref.controlGate(self.fault) };
    }

    pub fn prepare(self: *Loop, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        if (!ref.admits(self.kind, shape)) return false;
        try self.host.build(self.rig.gpu.gpa, self.kind, shape, fill, seed);
        const h = &self.host;
        for (ref.inputs(self.kind), 0..) |src, n| self.ins[n] = try self.rig.input(h.bytes(src));
        const sizes = ref.outBytes(self.kind, shape);
        for (sizes, &self.outs) |len, *o| o.* = if (len.bytes == 0) 0 else if (len.kept) try self.rig.output(len.bytes) else try self.rig.scratch(len.bytes);
        // the fp32 add's first rows: each run starts from them again, except the planted stale-rows control's
        if (self.kind == .up_add) try self.put(self.outs[0], std.mem.sliceAsBytes(h.f[2].items));
        if (self.kind == .cd or self.kind == .cd_group or self.kind == .cd_plain) try self.put(self.outs[0], std.mem.sliceAsBytes(h.b16[0].items));
        return true;
    }

    fn put(self: *Loop, ptr: u64, bytes: []const u8) !void {
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = ptr, .len = bytes.len }).upload(0, bytes);
    }

    fn go(self: *Loop, grid: cuda.launch.Dim3, a: *cuda.Args) !void {
        try cuda.launch.launch(self.f, .{ .grid = grid, .block = .{ .x = 256 } }, self.rig.s, a);
    }

    pub fn run(self: *Loop) !void {
        const s = self.shape;
        const h = &self.host;
        const i = self.ins;
        const o = self.outs;
        const rows: u32 = @intCast(s.rows);
        var a: cuda.Args = .{};
        switch (self.kind) {
            .rms => {
                const hh = if (self.fault == .rms_divisor) s.k - 1 else s.k;
                a.add(i[0]);
                a.add(@as(i64, @intCast(streams * s.k)));
                a.add(i[1]);
                a.add(o[0]);
                a.add(@as(i64, @intCast(streams * s.k)));
                a.add(@as(i32, 0));
                a.add(o[1]);
                a.add(@as(i32, @intCast(hh)));
                a.add(eps);
                try self.go(.{ .x = rows, .y = streams }, &a);
            },
            .down_bf16, .down_f32 => {
                a.add(i[0]);
                a.add(@as(i64, @intCast(s.k)));
                a.add(i[1]);
                a.add(o[0]);
                a.add(@as(i32, @intCast(if (self.fault == .short_k) s.k - 1 else s.k)));
                try self.go(.{ .x = rows, .y = @intCast(s.n) }, &a);
            },
            .up_bf16, .up_add, .up_set => {
                if (self.kind == .up_bf16) try self.put(o[0], std.mem.sliceAsBytes(h.b16[0].items));
                if (self.kind == .up_add and self.fault != .stale_y) try self.put(o[0], std.mem.sliceAsBytes(h.f[2].items));
                const rank = if (self.fault == .short_rank) s.k - 1 else s.k;
                a.add(i[0]);
                a.add(i[1]);
                a.add(o[0]);
                a.add(@as(i64, @intCast(s.n)));
                a.add(@as(i32, @intCast(s.n)));
                a.add(@as(i32, @intCast(rank)));
                if (self.kind != .up_bf16) a.add(@as(i32, @intFromBool(self.kind == .up_add)));
                try self.go(.{ .x = rows, .y = @intCast((s.n + 255) / 256) }, &a);
            },
            .entry => {
                for (0..6) |k| a.add(i[k]);
                a.add(o[0]);
                a.add(@as(i32, @intCast(s.n)));
                a.add(@as(i32, @intCast(s.n / streams)));
                try self.go(.{ .x = rows, .y = @intCast(s.n / 256) }, &a);
            },
            .mixer => {
                try self.put(o[0], std.mem.sliceAsBytes(h.b16[0].items));
                a.add(o[0]);
                for (0..3) |k| a.add(i[k]);
                a.add(@as(i32, @intCast(s.n)));
                try self.go(.{ .x = rows, .y = @intCast(s.n / 256) }, &a);
            },
            .swiglu_act, .swiglu_sums => {
                a.add(i[0]);
                a.add(i[1]);
                a.add(o[0]);
                a.add(o[1]);
                a.add(@as(i32, @intCast(s.n)));
                try self.go(.{ .x = rows }, &a);
            },
            .widen => {
                a.add(i[0]);
                a.add(o[0]);
                a.add(@as(i32, @intCast(s.n)));
                try self.go(.{ .x = rows, .y = @intCast((s.n + 255) / 256) }, &a);
            },
            .cd, .cd_group, .cd_plain => {
                // each run starts from the same rows, except the planted stale-rows control's
                if (self.fault != .stale_m) try self.put(o[0], std.mem.sliceAsBytes(h.b16[0].items));
                a.add(o[0]);
                a.add(if (self.fault == .ref_is_m) o[0] else i[0]);
                a.add(h.omega);
                a.add(@as(i32, @intFromBool(self.kind != .cd_plain)));
                a.add(@as(i32, @intCast(if (self.fault == .short_h) s.k - 1 else s.k)));
                a.add(eps);
                try self.go(.{ .x = rows, .y = @intCast(s.n) }, &a);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Loop) usize {
        return ref.count(self.kind, self.shape);
    }

    pub fn reference(self: *Loop, want: []f64, mag: []f64) !void {
        try self.host.reference(self.rig.gpu.gpa, self.kind, self.shape, want, mag);
    }

    pub fn bounds(self: *Loop, _: []const f64, _: []const f64, allow: []f64) !void {
        for (allow, self.host.extra.items) |*l, x| l.* += x;
    }

    pub fn simulate(self: *Loop, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.host.simulate(self.rig.gpu.gpa, self.kind, self.shape, acc, order, out);
    }
};

/// Every loop kernel at each served mode, then the planted controls, appended to the contract's list.
pub const Set = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    list: [ref.registrations.len]Loop,

    pub fn init(gpu: tc.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_loop);
        errdefer self.mod.unload();
        for (ref.registrations, &self.list) |r, *x| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .kind = r.kind, .fault = r.fault, .f = try self.mod.function(ref.symbol(r.kind)) };
        for (&self.list) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.list) |*x| x.deinit();
        self.mod.unload();
        self.a.destroy(self);
    }
};
