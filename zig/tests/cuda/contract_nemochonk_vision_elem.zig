//! CUDA contract cases for NemoChonk vision copy, residual add, SwiGLU, patch merge, and GELU kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const ScatterArgs = extern struct { count: u32, D: u32, dst_off: u32, src_off: u32 };
const AddArgs = extern struct { rows: u32, D: u32 };
const SwigluArgs = extern struct { N: u32, I: u32 };
const MergeArgs = extern struct { gh: u32, gw: u32, D: u32 };
const GeluArgs = extern struct { total4: u32 };

pub const Op = enum { scatter, add_inplace, swiglu, patch_merge, gelu_tanh };
pub const Fault = enum { none, omit_block, drop_nan };

pub const Desc = struct {
    op: Op,
    fault: Fault = .none,
};

pub const descs = [_]Desc{
    .{ .op = .scatter },
    .{ .op = .scatter, .fault = .omit_block },
    .{ .op = .scatter, .fault = .drop_nan },
    .{ .op = .add_inplace },
    .{ .op = .add_inplace, .fault = .omit_block },
    .{ .op = .swiglu },
    .{ .op = .swiglu, .fault = .omit_block },
    .{ .op = .swiglu, .fault = .drop_nan },
    .{ .op = .patch_merge },
    .{ .op = .patch_merge, .fault = .omit_block },
    .{ .op = .gelu_tanh },
    .{ .op = .gelu_tanh, .fault = .omit_block },
    .{ .op = .gelu_tanh, .fault = .drop_nan },
};

fn flatDepth(_: c.Shape) usize {
    return 1;
}

pub const Case = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    func: cuda.Function,
    desc: Desc,
    shape: c.Shape = undefined,
    src_off: u32 = 0,
    x: []u16 = &.{},
    upd: []u16 = &.{},
    p_x: u64 = 0,
    p_upd: u64 = 0,
    p_out: u64 = 0,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, mod: cuda.Module, ctl: cuda.Module, desc: Desc) !Case {
        const sym: [:0]const u8 = switch (desc.fault) {
            .drop_nan => switch (desc.op) {
                .scatter => "tf_ctl_nc_vis_scatter_zero_nan",
                .swiglu => "tf_ctl_nc_vis_swiglu_drop_nan",
                .gelu_tanh => "tf_ctl_nc_vis_gelu_zero_nan",
                else => unreachable,
            },
            else => switch (desc.op) {
                .scatter => "nc_scatter_vis_wide",
                .add_inplace => "nc_vis_add_inplace",
                .swiglu => "nc_vis_swiglu",
                .patch_merge => "nc_vis_patch_merge",
                .gelu_tanh => "nc_vis_gelu_tanh",
            },
        };
        const m = if (desc.fault == .drop_nan) ctl else mod;
        return .{
            .rig = .{ .gpu = gpu, .s = s },
            .arena = .init(gpu.gpa),
            .func = try m.function(sym),
            .desc = desc,
        };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.desc.op) {
            .scatter => switch (self.desc.fault) {
                .none => "nc_vision nc_scatter_vis_wide",
                .omit_block => "control nc_vision nc_scatter_vis_wide omits final block",
                .drop_nan => "control nc_vision nc_scatter_vis_wide zeroes nonfinite",
            },
            .add_inplace => switch (self.desc.fault) {
                .none => "nc_vision nc_vis_add_inplace",
                .omit_block => "control nc_vision nc_vis_add_inplace omits final block",
                .drop_nan => unreachable,
            },
            .swiglu => switch (self.desc.fault) {
                .none => "nc_vision nc_vis_swiglu",
                .omit_block => "control nc_vision nc_vis_swiglu omits final block",
                .drop_nan => "control nc_vision nc_vis_swiglu drops nonfinite",
            },
            .patch_merge => switch (self.desc.fault) {
                .none => "nc_vision nc_vis_patch_merge",
                .omit_block => "control nc_vision nc_vis_patch_merge omits final block",
                .drop_nan => unreachable,
            },
            .gelu_tanh => switch (self.desc.fault) {
                .none => "nc_vision nc_vis_gelu_tanh",
                .omit_block => "control nc_vision nc_vis_gelu_tanh omits final block",
                .drop_nan => "control nc_vision nc_vis_gelu_tanh zeroes nonfinite",
            },
        };
        return switch (self.desc.op) {
            .scatter => .{
                .name = name,
                .accum = .none,
                .depth = flatDepth,
                .out = .bf16,
                .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 2048, .step = 8, .min = 8 }, .{} },
                .served = &.{
                    .{ .rows = 16, .n = 3072, .k = 1 },
                    .{ .rows = 64, .n = 5632, .k = 1 },
                    .{ .rows = 55, .n = 8192, .k = 1 },
                    .{ .rows = 2048, .n = 5632, .k = 1 },
                    .{ .rows = 3025, .n = 3072, .k = 1 },
                },
            },
            .add_inplace => .{
                .name = name,
                .accum = .none,
                .depth = flatDepth,
                .ops = 2,
                .out = .bf16,
                .in_place = true,
                .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 1024, .step = 8, .min = 8 }, .{} },
                .served = &.{
                    .{ .rows = 16, .n = 2048, .k = 1 },
                    .{ .rows = 220, .n = 2048, .k = 1 },
                    .{ .rows = 5724, .n = 2048, .k = 1 },
                    .{ .rows = 12100, .n = 2048, .k = 1 },
                    .{ .rows = 220, .n = 8192, .k = 1 },
                },
            },
            .swiglu => .{
                .name = name,
                .accum = .none,
                .depth = flatDepth,
                .ops = 12,
                .out = .bf16,
                .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 1024, .step = 8, .min = 8 }, .{} },
                .served = &.{
                    .{ .rows = 16, .n = 6144, .k = 1 },
                    .{ .rows = 220, .n = 6144, .k = 1 },
                    .{ .rows = 12100, .n = 6144, .k = 1 },
                    .{ .rows = 64, .n = 8192, .k = 1 },
                },
            },
            .patch_merge => .{
                .name = name,
                .accum = .none,
                .depth = flatDepth,
                .out = .bf16,
                .tiles = .{ .{ .size = 4, .step = 2, .min = 2 }, .{ .size = 4, .step = 2, .min = 2 }, .{ .size = 64, .step = 8, .min = 8 } },
                .served = &.{
                    .{ .rows = 8, .n = 8, .k = 2048 },
                    .{ .rows = 110, .n = 2, .k = 2048 },
                    .{ .rows = 2, .n = 110, .k = 2048 },
                    .{ .rows = 106, .n = 54, .k = 2048 },
                    .{ .rows = 110, .n = 110, .k = 2048 },
                    .{ .rows = 14, .n = 14, .k = 8192 },
                },
            },
            .gelu_tanh => .{
                .name = name,
                .accum = .none,
                .depth = flatDepth,
                .ops = 16,
                .out = .bf16,
                .in_place = true,
                .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 1024, .step = 8, .min = 8 }, .{} },
                .served = &.{
                    .{ .rows = 16, .n = 3072, .k = 1 },
                    .{ .rows = 55, .n = 5632, .k = 1 },
                    .{ .rows = 3025, .n = 3072, .k = 1 },
                    .{ .rows = 3025, .n = 5632, .k = 1 },
                    .{ .rows = 256, .n = 8192, .k = 1 },
                },
            },
        };
    }

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        const ctl_gate: ?g.Gate = switch (self.desc.fault) {
            .none => null,
            .omit_block => .shapes,
            .drop_nan => .nonfinite,
        };
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = ctl_gate };
    }

    pub fn count(self: *Case) usize {
        return switch (self.desc.op) {
            .scatter => self.shape.rows * 3 * self.shape.n,
            .add_inplace, .swiglu, .gelu_tanh => self.shape.rows * self.shape.n,
            .patch_merge => self.shape.rows * self.shape.n * self.shape.k,
        };
    }

    pub fn prepare(self: *Case, sh: c.Shape, fill: g.Fill, seed: u64) !bool {
        switch (self.desc.op) {
            .scatter => if (sh.rows == 0 or sh.n == 0 or (sh.n % 8) != 0) return false,
            .add_inplace, .swiglu, .gelu_tanh => if (sh.rows == 0 or sh.n == 0 or (sh.n % 4) != 0) return false,
            .patch_merge => if (sh.rows < 2 or sh.n < 2 or (sh.rows & 1) != 0 or (sh.n & 1) != 0 or sh.k == 0) return false,
        }
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        self.shape = sh;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.src_off = if (self.desc.op == .scatter) 3 else 0;
        const x_len: usize = switch (self.desc.op) {
            .scatter => (sh.rows + self.src_off) * sh.n,
            .add_inplace, .gelu_tanh => sh.rows * sh.n,
            .swiglu => sh.rows * 2 * sh.n,
            .patch_merge => sh.rows * sh.n * sh.k,
        };
        self.x = try a.alloc(u16, x_len);
        const span: f32 = if (self.desc.op == .gelu_tanh) 12.0 else 8.0;
        const bias: f32 = span * 0.5;
        for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * span - bias);

        if (self.desc.op == .add_inplace) {
            self.upd = try a.alloc(u16, sh.rows * sh.n);
            for (self.upd) |*v| v.* = c.toBf16(rng.float(f32) * 4.0 - 2.0);
        } else {
            self.upd = &.{};
        }

        if (fill == .nonfinite) {
            const nan = c.toBf16(std.math.nan(f32));
            const pinf = c.toBf16(std.math.inf(f32));
            const ninf = c.toBf16(-std.math.inf(f32));
            switch (self.desc.op) {
                .scatter => {
                    const base = @as(usize, self.src_off) * sh.n;
                    self.x[base + 0] = nan;
                    self.x[base + 1] = pinf;
                    self.x[base + 2] = ninf;
                },
                .add_inplace => {
                    self.x[0] = nan;
                    self.x[1] = pinf;
                    self.x[2] = ninf;
                    self.x[3] = pinf;
                    self.upd[3] = ninf;
                },
                .swiglu => {
                    const i_w = sh.n;
                    self.x[0] = nan;
                    self.x[1] = pinf;
                    self.x[i_w + 1] = c.toBf16(1.5);
                    self.x[2] = pinf;
                    self.x[i_w + 2] = c.toBf16(-1.5);
                    self.x[3] = ninf;
                    self.x[i_w + 3] = c.toBf16(1.0);
                    if (sh.rows > 1) {
                        self.x[2 * i_w + 0] = c.toBf16(2.0);
                        self.x[3 * i_w + 0] = pinf;
                        self.x[2 * i_w + 1] = c.toBf16(2.0);
                        self.x[3 * i_w + 1] = ninf;
                    }
                },
                .patch_merge => {
                    self.x[0] = nan;
                    self.x[sh.k] = pinf;
                    self.x[sh.n * sh.k] = ninf;
                },
                .gelu_tanh => {
                    self.x[0] = nan;
                    self.x[1] = pinf;
                    self.x[2] = ninf;
                },
            }
        }
        self.p_x = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.p_upd = if (self.upd.len > 0) try self.rig.input(std.mem.sliceAsBytes(self.upd)) else 0;
        self.p_out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *Case) !void {
        const omit = (self.desc.fault == .omit_block);
        var args = cuda.Args{};
        switch (self.desc.op) {
            .scatter => {
                const count_u: u32 = @intCast(self.shape.rows);
                const d_u: u32 = @intCast(self.shape.n);
                var gx: u32 = ((d_u >> 3) + 255) / 256;
                var gy: u32 = count_u;
                if (omit) {
                    if (gx > 1) gx -= 1 else gy -= 1;
                }
                args.add(self.p_x);
                args.add(self.p_out);
                args.add(ScatterArgs{ .count = count_u, .D = d_u, .dst_off = 0, .src_off = self.src_off });
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 256 } }, self.rig.s, &args);
            },
            .add_inplace => {
                const nbytes = self.count() * 2;
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.p_out, .len = nbytes }).copyFrom(0, self.p_x, nbytes, self.rig.s.handle);
                const rows_u: u32 = @intCast(self.shape.rows);
                const d_u: u32 = @intCast(self.shape.n);
                var gx: u32 = ((d_u >> 2) + 255) / 256;
                var gy: u32 = rows_u;
                if (omit) {
                    if (gx > 1) gx -= 1 else gy -= 1;
                }
                args.add(self.p_out);
                args.add(self.p_upd);
                args.add(AddArgs{ .rows = rows_u, .D = d_u });
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 256 } }, self.rig.s, &args);
            },
            .swiglu => {
                const n_u: u32 = @intCast(self.shape.rows);
                const i_u: u32 = @intCast(self.shape.n);
                var gx: u32 = ((i_u >> 2) + 255) / 256;
                var gy: u32 = n_u;
                if (omit) {
                    if (gx > 1) gx -= 1 else gy -= 1;
                }
                args.add(self.p_x);
                args.add(self.p_out);
                args.add(SwigluArgs{ .N = n_u, .I = i_u });
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 256 } }, self.rig.s, &args);
            },
            .patch_merge => {
                const gh: u32 = @intCast(self.shape.rows);
                const gw: u32 = @intCast(self.shape.n);
                const d_u: u32 = @intCast(self.shape.k);
                var gx: u32 = (d_u * 4 + 255) / 256;
                var gy: u32 = (gh / 2) * (gw / 2);
                if (omit) {
                    if (gx > 1) gx -= 1 else gy -= 1;
                }
                args.add(self.p_x);
                args.add(self.p_out);
                args.add(MergeArgs{ .gh = gh, .gw = gw, .D = d_u });
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 256 } }, self.rig.s, &args);
            },
            .gelu_tanh => {
                const nbytes = self.count() * 2;
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.p_out, .len = nbytes }).copyFrom(0, self.p_x, nbytes, self.rig.s.handle);
                const total4: u32 = @intCast(self.count() / 4);
                var gx: u32 = (total4 + 255) / 256;
                if (omit and gx > 1) gx -= 1;
                args.add(self.p_out);
                args.add(GeluArgs{ .total4 = total4 });
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = gx }, .block = .{ .x = 256 } }, self.rig.s, &args);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        switch (self.desc.op) {
            .scatter => {
                const d = self.shape.n;
                for (0..self.shape.rows) |r| {
                    const sbase = (@as(usize, self.src_off) + r) * d;
                    const dbase = r * 3 * d;
                    for (0..d) |col| {
                        const v: f64 = c.fromBf16(self.x[sbase + col]);
                        want[dbase + col] = v;
                        want[dbase + d + col] = v;
                        want[dbase + 2 * d + col] = v;
                    }
                }
            },
            .add_inplace => {
                for (want, 0..) |*w, i| w.* = @as(f64, c.fromBf16(self.x[i])) + @as(f64, c.fromBf16(self.upd[i]));
            },
            .swiglu => {
                const iw = self.shape.n;
                for (0..self.shape.rows) |r| {
                    const sb = r * 2 * iw;
                    for (0..iw) |col| {
                        const gv: f64 = c.fromBf16(self.x[sb + col]);
                        const uv: f64 = c.fromBf16(self.x[sb + iw + col]);
                        want[r * iw + col] = (gv / (1.0 + @exp(-gv))) * uv;
                    }
                }
            },
            .patch_merge => {
                const mh = self.shape.rows / 2;
                const mw = self.shape.n / 2;
                const d = self.shape.k;
                const per = d * 4;
                for (0..mh * mw) |tok| {
                    for (0..per) |within| {
                        const ch = within >> 2;
                        const lane = within & 3;
                        const row = (tok / mw) * 2 + (lane >> 1);
                        const col = (tok % mw) * 2 + (lane & 1);
                        want[tok * per + within] = c.fromBf16(self.x[(row * self.shape.n + col) * d + ch]);
                    }
                }
            },
            .gelu_tanh => {
                for (want, 0..) |*w, i| {
                    const z: f64 = c.fromBf16(self.x[i]);
                    const inner = 0.7978845608028654 * (z + 0.044715 * z * z * z);
                    w.* = 0.5 * z * (1.0 + std.math.tanh(inner));
                }
            },
        }
    }

    pub fn bounds(self: *Case, _: []const f64, _: []const f64, allow: []f64) !void {
        if (self.desc.op == .gelu_tanh) {
            // FP32 tanhf has ~2 ULPs of error near +-1, contributing 0.5 * |z| * 2^-22 to gelu(z).
            for (allow, self.x) |*lim, xb| {
                const z: f64 = c.fromBf16(xb);
                if (std.math.isFinite(z)) lim.* += 0.5 * @abs(z) * 0x1p-22;
            }
        }
    }
};
