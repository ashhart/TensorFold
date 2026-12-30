//! Contract cases and planted controls for Hy4-flash CUDA FITQ 2.0 (`fitq2.cu`) and TP expert rows (`rows.cu`).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;

pub const moe = @import("contract_hy4_fitq2_moe.zig");
pub const MoeStage = moe.MoeStage;
pub const MoeFault = moe.MoeFault;
pub const MoeCase = moe.MoeCase;

pub const ExpertDesc = extern struct {
    gate_w: u64 = 0,
    gate_s: u64 = 0,
    gate_os: u64 = 0,
    up_w: u64 = 0,
    up_s: u64 = 0,
    up_os: u64 = 0,
    down_w: u64 = 0,
    down_s: u64 = 0,
    down_os: u64 = 0,
    unit_g: f32 = 1.0,
    unit_u: f32 = 1.0,
    unit_d: f32 = 1.0,
    codes_g_u_d: u32 = 0,
    rot_log2: u32 = 0,
    pair_offset: u32 = 0,
    count: u32 = 0,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(ExpertDesc) != 104) @compileError("ExpertDesc ABI size mismatch");
}

fn zeroDepth(_: c.Shape) usize {
    return 0;
}

fn sumDepth(s: c.Shape) usize {
    return s.k + 32;
}

pub fn randBf16(rng: std.Random) u16 {
    return c.toBf16(rng.float(f32) * 2.0 - 1.0);
}

pub fn fwhtF64(buf: []f64) void {
    var h: usize = 1;
    while (h < buf.len) : (h <<= 1) {
        var i: usize = 0;
        while (i < buf.len) : (i += 2 * h) {
            for (0..h) |j| {
                const a = buf[i + j];
                const b = buf[i + j + h];
                buf[i + j] = a + b;
                buf[i + j + h] = a - b;
            }
        }
    }
}

pub fn signBit(bytes: []const u8, idx: usize) bool {
    return ((bytes[idx >> 3] >> @intCast(idx & 7)) & 1) != 0;
}

const picks_shapes = [_]c.Shape{ .{ .rows = 1, .n = 64, .k = 1 }, .{ .rows = 16, .n = 256, .k = 1 } };

pub const LocalPicksCase = struct {
    rig: rig_.Rig,
    fn_main: cuda.Function,
    fn_ctl: ?cuda.Function = null,
    shape: c.Shape = undefined,
    e_lo: i32 = 128,
    local_experts: i32 = 128,
    dev_in: u64 = 0,
    dev_out: u64 = 0,
    want: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *LocalPicksCase) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }
    pub fn kernel(self: *LocalPicksCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.fn_ctl == null) "cuda hy4_rows hy4_rows_local_picks" else "control: hy4_rows local_picks omits -1 clamp",
                .accum = .none,
                .depth = zeroDepth,
                .out = .raw,
                .replaces = "host exact reference",
                .nan = .{ .stated = "exact int32 local expert mapping" },
                .served = &picks_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fn_ctl != null) .shapes else null,
        };
    }
    const vt = g.hooks(LocalPicksCase);
    pub fn prepare(self: *LocalPicksCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const total = shape.rows * shape.n;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x10ca1);
        const rng = prng.random();
        const src = try a.alloc(i32, total);
        defer a.free(src);
        try self.want.resize(a, total * 4);
        const dst = std.mem.bytesAsSlice(i32, self.want.items);
        for (src, dst, 0..) |*s, *d, i| {
            s.* = if (i == 0) self.e_lo - 3 else if (i == 1) self.e_lo + self.local_experts + 5 else @intCast(rng.uintLessThan(u32, 512));
            const e = s.* - self.e_lo;
            d.* = if (e >= 0 and e < self.local_experts) e else -1;
        }
        self.dev_in = try self.rig.input(std.mem.sliceAsBytes(src));
        self.dev_out = try self.rig.output(total * 4);
        return true;
    }
    pub fn run(self: *LocalPicksCase) !void {
        const total = self.shape.rows * self.shape.n;
        var args: cuda.Args = .{};
        args.add(self.dev_in);
        args.add(self.dev_out);
        args.add(@as(i32, @intCast(total)));
        args.add(self.e_lo);
        args.add(self.local_experts);
        const f = self.fn_ctl orelse self.fn_main;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }
    pub fn count(self: *const LocalPicksCase) usize {
        return self.want.items.len;
    }
    pub fn reference(_: *LocalPicksCase, _: []f64, _: []f64) !void {}
    pub fn replaced(self: *LocalPicksCase) ![]const u8 {
        return self.want.items;
    }
    pub fn check(self: *LocalPicksCase, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, self.want.items)) return "hy4_rows_local_picks bytes differ from exact reference";
        if (!try self.rig.intact()) return "hy4_rows_local_picks overwrote guard region";
        return null;
    }
};

const combine_shapes = [_]c.Shape{ .{ .rows = 4, .n = 128, .k = 16 }, .{ .rows = 1, .n = 3072, .k = 16 } };

pub const CombineLocalCase = struct {
    rig: rig_.Rig,
    fn_main: cuda.Function,
    fn_ctl: ?cuda.Function = null,
    shape: c.Shape = undefined,
    e_lo: i32 = 128,
    e_hi: i32 = 256,
    dev: [3]u64 = @splat(0),
    dev_out: u64 = 0,
    h_y: std.ArrayList(f32) = .empty,
    h_pick: std.ArrayList(i32) = .empty,
    h_wts: std.ArrayList(f32) = .empty,

    pub fn deinit(self: *CombineLocalCase) void {
        const a = self.rig.gpu.gpa;
        self.h_y.deinit(a);
        self.h_pick.deinit(a);
        self.h_wts.deinit(a);
        self.rig.deinit();
    }
    pub fn kernel(self: *CombineLocalCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.fn_ctl == null) "cuda hy4_rows hy4_rows_combine_local_f32" else "control: hy4_rows combine_local ignores rank range",
                .accum = .f32,
                .depth = sumDepth,
                .ops = 2,
                .out = .bf16,
                .served = &combine_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fn_ctl != null) .shapes else null,
        };
    }
    const vt = g.hooks(CombineLocalCase);
    pub fn prepare(self: *CombineLocalCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const pairs = shape.rows * shape.k;
        var prng = std.Random.DefaultPrng.init(seed ^ 0xc0ab1);
        const rng = prng.random();
        try self.h_y.resize(a, pairs * shape.n);
        try self.h_pick.resize(a, pairs);
        try self.h_wts.resize(a, pairs);
        for (self.h_y.items) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
        for (self.h_pick.items, 0..) |*p, i| p.* = if ((i & 1) == 0) self.e_lo + @as(i32, @intCast(i % 64)) else 5;
        for (self.h_wts.items) |*w| w.* = 0.25 + rng.float(f32);
        if (fill == .stress) {
            for (0..pairs) |p| self.h_pick.items[p] = self.e_lo + @as(i32, @intCast(p % 32));
            for (self.h_wts.items) |*w| w.* = 1.0;
            const half = shape.k / 2;
            for (0..shape.rows) |r| for (0..shape.n) |col| {
                self.h_y.items[(r * shape.k) * shape.n + col] = 64.0;
                self.h_y.items[(r * shape.k + half) * shape.n + col] = 0.0;
                for (1..half) |k| {
                    const v: f32 = @floatFromInt(65536 + 1024 * rng.uintLessThan(u32, 32));
                    self.h_y.items[(r * shape.k + k) * shape.n + col] = v;
                    self.h_y.items[(r * shape.k + half + k) * shape.n + col] = -v;
                }
            };
        } else if (fill == .nonfinite) {
            self.h_y.items[0] = std.math.nan(f32);
            self.h_y.items[1] = std.math.inf(f32);
            self.h_y.items[2] = -std.math.inf(f32);
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.h_y.items));
        self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(self.h_pick.items));
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(self.h_wts.items));
        self.dev_out = try self.rig.output(shape.rows * shape.n * 2);
        return true;
    }
    pub fn run(self: *CombineLocalCase) !void {
        var args: cuda.Args = .{};
        args.add(self.dev[0]);
        args.add(self.dev[1]);
        args.add(self.dev[2]);
        args.add(self.dev_out);
        args.add(@as(i32, @intCast(self.shape.rows)));
        args.add(@as(i32, @intCast(self.shape.n)));
        args.add(@as(i32, @intCast(self.shape.k)));
        args.add(self.e_lo);
        args.add(self.e_hi);
        const f = self.fn_ctl orelse self.fn_main;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast((self.shape.n + 255) / 256), .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }
    pub fn count(self: *const CombineLocalCase) usize {
        return self.shape.rows * self.shape.n;
    }
    pub fn reference(self: *CombineLocalCase, want: []f64, mag: []f64) !void {
        const d = self.shape.n;
        const tk = self.shape.k;
        for (0..self.shape.rows) |r| for (0..d) |col| {
            var acc: f64 = 0;
            var abs: f64 = 0;
            for (0..tk) |k| {
                const p = r * tk + k;
                const ep = self.h_pick.items[p];
                if (ep >= self.e_lo and ep < self.e_hi) {
                    const pr = @as(f64, self.h_wts.items[p]) * @as(f64, self.h_y.items[p * d + col]);
                    acc += pr;
                    abs += @abs(pr);
                }
            }
            want[r * d + col] = acc;
            mag[r * d + col] = abs;
        };
    }
    pub fn simulate(self: *CombineLocalCase, acc_t: c.Accum, order: g.Order, out: []f64) !void {
        const d = self.shape.n;
        const tk = self.shape.k;
        const terms = try self.rig.gpu.gpa.alloc(f64, tk);
        defer self.rig.gpu.gpa.free(terms);
        for (0..self.shape.rows) |r| for (0..d) |col| {
            var m: usize = 0;
            for (0..tk) |k| {
                const p = r * tk + k;
                const ep = self.h_pick.items[p];
                if (ep >= self.e_lo and ep < self.e_hi) {
                    terms[m] = @as(f64, self.h_wts.items[p]) * @as(f64, self.h_y.items[p * d + col]);
                    m += 1;
                }
            }
            out[r * d + col] = core.contract.rows.sumIn(acc_t, order, terms[0..m]);
        };
    }
};

const rot_shapes = [_]c.Shape{ .{ .rows = 2, .n = 256, .k = 128 }, .{ .rows = 3, .n = 512, .k = 256 } };

pub const RotInCase = struct {
    rig: rig_.Rig,
    fn_main: cuda.Function,
    fn_ctl: ?cuda.Function = null,
    shape: c.Shape = undefined,
    dev: [2]u64 = @splat(0),
    dev_out: u64 = 0,
    h_x: std.ArrayList(u16) = .empty,
    h_sign: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *RotInCase) void {
        const a = self.rig.gpu.gpa;
        self.h_x.deinit(a);
        self.h_sign.deinit(a);
        self.rig.deinit();
    }
    pub fn kernel(self: *RotInCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.fn_ctl == null) "cuda hy4_fitq2 tf_hy4_fitq2_rot_in" else "control: hy4_fitq2 rot_in skips FWHT and sign_in",
                .accum = .f32,
                .depth = sumDepth,
                .ops = 16,
                .out = .f32,
                .served = &rot_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fn_ctl != null) .shapes else null,
        };
    }
    const vt = g.hooks(RotInCase);
    pub fn prepare(self: *RotInCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or (shape.n % shape.k) != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0xf1702);
        const rng = prng.random();
        try self.h_x.resize(a, shape.rows * shape.n);
        try self.h_sign.resize(a, ((shape.n + 31) / 32) * 4);
        for (self.h_x.items) |*v| v.* = randBf16(rng);
        rng.bytes(self.h_sign.items);
        if (fill == .stress) {
            @memset(self.h_sign.items, 0);
            const half = shape.k / 2;
            for (0..shape.rows) |r| {
                var blk: usize = 0;
                while (blk < shape.n) : (blk += shape.k) {
                    self.h_x.items[r * shape.n + blk] = c.toBf16(64.0);
                    self.h_x.items[r * shape.n + blk + half] = c.toBf16(0.0);
                    for (1..half) |i| {
                        const v: f32 = @floatFromInt(65536 + 1024 * rng.uintLessThan(u32, 32));
                        self.h_x.items[r * shape.n + blk + i] = c.toBf16(v);
                        self.h_x.items[r * shape.n + blk + half + i] = c.toBf16(-v);
                    }
                }
            }
        } else if (fill == .nonfinite) {
            self.h_x.items[0] = c.toBf16(std.math.nan(f32));
            if (shape.rows >= 2) self.h_x.items[shape.n + 1] = c.toBf16(std.math.inf(f32));
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.h_x.items));
        self.dev[1] = try self.rig.input(self.h_sign.items);
        self.dev_out = try self.rig.output(shape.rows * shape.n * 4);
        return true;
    }
    pub fn run(self: *RotInCase) !void {
        var args: cuda.Args = .{};
        args.add(self.dev[0]);
        args.add(@as(i32, @intCast(self.shape.n)));
        args.add(self.dev[1]);
        args.add(self.dev_out);
        args.add(@as(i32, @intCast(self.shape.rows)));
        args.add(@as(i32, @intCast(self.shape.n)));
        args.add(@as(i32, @intCast(self.shape.k)));
        const gx: u32 = @intCast(self.shape.n / self.shape.k);
        const f = self.fn_ctl orelse self.fn_main;
        try cuda.launch.launch(f, .{ .grid = .{ .x = gx, .y = @intCast(self.shape.rows), .z = 1 }, .block = .{ .x = 128 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }
    pub fn count(self: *const RotInCase) usize {
        return self.shape.rows * self.shape.n;
    }
    pub fn reference(self: *RotInCase, want: []f64, mag: []f64) !void {
        const blk_sz = self.shape.k;
        const inv_r = 1.0 / @sqrt(@as(f64, @floatFromInt(blk_sz)));
        const tmp = try self.rig.gpu.gpa.alloc(f64, blk_sz);
        defer self.rig.gpu.gpa.free(tmp);
        for (0..self.shape.rows) |r| {
            var b0: usize = 0;
            while (b0 < self.shape.n) : (b0 += blk_sz) {
                var abs_sum: f64 = 0;
                for (0..blk_sz) |j| {
                    var v = c.fromBf16(self.h_x.items[r * self.shape.n + b0 + j]);
                    if (signBit(self.h_sign.items, b0 + j)) v = -v;
                    tmp[j] = v;
                    abs_sum += @abs(v);
                }
                fwhtF64(tmp);
                for (0..blk_sz) |j| {
                    want[r * self.shape.n + b0 + j] = tmp[j] * inv_r;
                    mag[r * self.shape.n + b0 + j] = abs_sum * inv_r;
                }
            }
        }
    }
    pub fn simulate(self: *RotInCase, acc_t: c.Accum, order: g.Order, out: []f64) !void {
        const blk_sz = self.shape.k;
        const inv_r = 1.0 / @sqrt(@as(f64, @floatFromInt(blk_sz)));
        const terms = try self.rig.gpu.gpa.alloc(f64, blk_sz);
        defer self.rig.gpu.gpa.free(terms);
        for (0..self.shape.rows) |r| {
            var b0: usize = 0;
            while (b0 < self.shape.n) : (b0 += blk_sz) for (0..blk_sz) |j| {
                for (0..blk_sz) |i| {
                    var v = c.fromBf16(self.h_x.items[r * self.shape.n + b0 + i]);
                    if (signBit(self.h_sign.items, b0 + i)) v = -v;
                    const parity = @popCount(i & j) & 1;
                    terms[i] = if (parity != 0) -v else v;
                }
                out[r * self.shape.n + b0 + j] = core.contract.rows.sumIn(acc_t, order, terms) * inv_r;
            };
        }
    }
};

const pack_shapes = [_]c.Shape{ .{ .rows = 2, .n = 8, .k = 16 }, .{ .rows = 6, .n = 16, .k = 32 } };

pub const PackCase = struct {
    rig: rig_.Rig,
    fn_main: cuda.Function,
    wrong_elo: bool = false,
    shape: c.Shape = undefined,
    e_lo: i32 = 128,
    local_experts: i32 = 300,
    dev: [2]u64 = @splat(0),
    dev_out: u64 = 0,
    want: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *PackCase) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }
    pub fn kernel(self: *PackCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (!self.wrong_elo) "cuda hy4_fitq2 tf_hy4_fitq2_moe_pack" else "control: hy4_fitq2 moe_pack wrong e_lo offset",
                .accum = .none,
                .depth = zeroDepth,
                .out = .raw,
                .replaces = "host exact reference",
                .nan = .{ .stated = "exact packed ExpertDesc and uint2 pairs" },
                .served = &pack_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.wrong_elo) .shapes else null,
        };
    }
    const vt = g.hooks(PackCase);
    pub fn prepare(self: *PackCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const total = shape.rows * shape.n;
        const max_act = shape.k;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x9ac1c);
        const rng = prng.random();
        const picks = try a.alloc(i32, total);
        defer a.free(picks);
        for (picks, 0..) |*p, i| {
            p.* = if ((i % 3) == 0) 5 else self.e_lo + @as(i32, @intCast(if ((i % 5) == 0) 270 else (i * 7) % 12));
        }
        const pinned = try a.alloc(ExpertDesc, @intCast(self.local_experts));
        defer a.free(pinned);
        for (pinned, 0..) |*d, e| d.* = .{ .gate_w = 0x1000 + e * 64, .codes_g_u_d = @intCast(e & 0xff) };
        const jobs_bytes = max_act * @sizeOf(ExpertDesc);
        const pairs_bytes = total * 8;
        try self.want.resize(a, jobs_bytes + pairs_bytes);
        @memset(self.want.items, 0);
        const w_jobs = std.mem.bytesAsSlice(ExpertDesc, self.want.items[0..jobs_bytes]);
        const w_pairs = std.mem.bytesAsSlice([2]u32, self.want.items[jobs_bytes..][0..pairs_bytes]);
        var ji: usize = 0;
        var po: usize = 0;
        for (0..@intCast(self.local_experts)) |e| {
            var cnt: usize = 0;
            for (picks, 0..) |pk, p| {
                if (pk - self.e_lo == @as(i32, @intCast(e))) {
                    w_pairs[po + cnt] = .{ @intCast(p / shape.n), @intCast(p) };
                    cnt += 1;
                }
            }
            if (cnt > 0 and ji < max_act) {
                var jb = pinned[e];
                jb.pair_offset = @intCast(po);
                jb.count = @intCast(cnt);
                w_jobs[ji] = jb;
                ji += 1;
                po += cnt;
            }
        }
        _ = rng;
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(picks));
        self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(pinned));
        self.dev_out = try self.rig.output(jobs_bytes + pairs_bytes);
        return true;
    }
    pub fn run(self: *PackCase) !void {
        const jobs_bytes = self.shape.k * @sizeOf(ExpertDesc);
        const out_view: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.dev_out, .len = self.want.items.len };
        try out_view.fill8(0, self.rig.s.handle);
        var args: cuda.Args = .{};
        args.add(self.dev[0]);
        args.add(self.dev[1]);
        args.add(self.dev_out);
        args.add(self.dev_out + jobs_bytes);
        args.add(@as(i32, @intCast(self.shape.rows)));
        args.add(@as(i32, @intCast(self.shape.n)));
        args.add(if (self.wrong_elo) @as(i32, 0) else self.e_lo);
        args.add(self.local_experts);
        args.add(@as(i32, @intCast(self.shape.k)));
        try cuda.launch.launch(self.fn_main, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }
    pub fn count(self: *const PackCase) usize {
        return self.want.items.len;
    }
    pub fn reference(_: *PackCase, _: []f64, _: []f64) !void {}
    pub fn replaced(self: *PackCase) ![]const u8 {
        return self.want.items;
    }
    pub fn check(self: *PackCase, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, self.want.items)) return "tf_hy4_fitq2_moe_pack bytes differ from exact reference";
        if (!try self.rig.intact()) return "tf_hy4_fitq2_moe_pack overwrote guard region";
        return null;
    }
};
