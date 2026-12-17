//! Volta (sm_70) VTC FP16 Tensor Core contract (part 3): flashnext_hcn_vtc (125B) and flashnext_hcn_qwen4_vtc.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const q = cuda.qmmf;

const HcnKind = enum {
    down2_125b,
    down3_125b,
    down4_125b,
    up3_125b,
    down2_qwen4,
    down3_qwen4,
    down4_qwen4,
    up3_qwen4,
    ctl_down3_125b,
    ctl_up3_qwen4,
};

fn hcnDepth(s: c.Shape) usize {
    return s.k / 64 + 32;
}

fn sigmoid(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

const hcn_dn_125b = [_]c.Shape{ .{ .rows = 2, .n = 324, .k = 10240 }, .{ .rows = 1, .n = 324, .k = 10240 }, .{ .rows = 49, .n = 324, .k = 10240 } };
const hcn_up_125b = [_]c.Shape{ .{ .rows = 2, .n = 2560, .k = 320 }, .{ .rows = 1, .n = 2560, .k = 320 }, .{ .rows = 49, .n = 2560, .k = 320 } };
const hcn_dn_q4 = [_]c.Shape{ .{ .rows = 2, .n = 260, .k = 8192 }, .{ .rows = 1, .n = 260, .k = 8192 }, .{ .rows = 49, .n = 260, .k = 8192 } };
const hcn_up_q4 = [_]c.Shape{ .{ .rows = 2, .n = 2048, .k = 256 }, .{ .rows = 1, .n = 2048, .k = 256 }, .{ .rows = 49, .n = 2048, .k = 256 } };

const VtcHcn = struct {
    rig: rig_.Rig,
    func: cuda.Function,
    kind: HcnKind,
    fill: g.Fill = .random,
    shape: c.Shape = undefined,
    eps: f32 = 1e-6,
    h_h: []u16 = &.{},
    pss_h: []f32 = &.{},
    scale_h: []f32 = &.{},
    act_h: []u16 = &.{},
    w_h: []u16 = &.{},
    allow_extra: []f64 = &.{},
    dh: u64 = 0,
    dpss: u64 = 0,
    dscale: u64 = 0,
    dact: u64 = 0,
    dw: u64 = 0,
    xsm: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(VtcHcn);

    fn isUp(kind: HcnKind) bool {
        return kind == .up3_125b or kind == .up3_qwen4 or kind == .ctl_up3_qwen4;
    }

    fn isQwen4(kind: HcnKind) bool {
        return switch (kind) {
            .down2_qwen4, .down3_qwen4, .down4_qwen4, .up3_qwen4, .ctl_up3_qwen4 => true,
            else => false,
        };
    }

    fn isControl(kind: HcnKind) bool {
        return kind == .ctl_down3_125b or kind == .ctl_up3_qwen4;
    }

    fn mt(kind: HcnKind) usize {
        return switch (kind) {
            .down2_125b, .down2_qwen4 => 2,
            .down4_125b, .down4_qwen4 => 4,
            else => 3,
        };
    }

    fn dims(kind: HcnKind) usize {
        return if (isQwen4(kind)) 2048 else 2560;
    }

    fn free(self: *VtcHcn) void {
        const a = self.rig.gpu.gpa;
        a.free(self.h_h);
        a.free(self.pss_h);
        a.free(self.scale_h);
        a.free(self.act_h);
        a.free(self.w_h);
        a.free(self.allow_extra);
        self.h_h = &.{};
        self.pss_h = &.{};
        self.scale_h = &.{};
        self.act_h = &.{};
        self.w_h = &.{};
        self.allow_extra = &.{};
    }

    pub fn deinit(self: *VtcHcn) void {
        self.free();
        self.rig.deinit();
    }

    pub fn kernel(self: *VtcHcn) g.Kernel {
        const name = switch (self.kind) {
            .down2_125b => "volta vtc flashnext_hcn_vtc fn_hcn_down2",
            .down3_125b => "volta vtc flashnext_hcn_vtc fn_hcn_down3",
            .down4_125b => "volta vtc flashnext_hcn_vtc fn_hcn_down4",
            .up3_125b => "volta vtc flashnext_hcn_vtc fn_hcn_up3",
            .down2_qwen4 => "volta vtc flashnext_hcn_qwen4_vtc fn_hcn_down2",
            .down3_qwen4 => "volta vtc flashnext_hcn_qwen4_vtc fn_hcn_down3",
            .down4_qwen4 => "volta vtc flashnext_hcn_qwen4_vtc fn_hcn_down4",
            .up3_qwen4 => "volta vtc flashnext_hcn_qwen4_vtc fn_hcn_up3",
            .ctl_down3_125b => "control: volta vtc flashnext_hcn_vtc fn_hcn_down3 scaled 1.5x",
            .ctl_up3_qwen4 => "control: volta vtc flashnext_hcn_qwen4_vtc fn_hcn_up3 scaled 1.5x",
        };
        const served: []const c.Shape = if (self.kind == .ctl_down3_125b) hcn_dn_125b[0..1] else if (self.kind == .ctl_up3_qwen4) hcn_up_q4[0..1] else if (isUp(self.kind)) (if (isQwen4(self.kind)) &hcn_up_q4 else &hcn_up_125b) else (if (isQwen4(self.kind)) &hcn_dn_q4 else &hcn_dn_125b);
        return .{
            .ctx = self,
            .vt = &vt,
            .control = if (isControl(self.kind)) .shapes else null,
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = hcnDepth,
                .ops = 2,
                .mids = if (isUp(self.kind)) 3 else 0,
                .out = if (isUp(self.kind)) .bf16 else .f32,
                .served = served,
            },
        };
    }

    pub fn count(self: *const VtcHcn) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn prepare(self: *VtcHcn, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0) return false;
        self.free();
        self.rig.reset();
        self.fill = fill;
        self.shape = shape;
        self.eps = if (fill == .stress) 0.0 else 1e-6;
        const a = self.rig.gpu.gpa;
        const d = dims(self.kind);
        const wide = 4 * d;
        const nc = d / 256;
        const w_rows = if (isUp(self.kind)) wide else shape.n;
        self.h_h = try a.alloc(u16, shape.rows * wide);
        self.pss_h = try a.alloc(f32, shape.rows * nc * 4);
        self.scale_h = try a.alloc(f32, wide);
        self.w_h = try a.alloc(u16, w_rows * shape.k);
        self.allow_extra = try a.alloc(f64, self.count());
        if (isUp(self.kind)) self.act_h = try a.alloc(u16, shape.rows * shape.k);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x70c4);
        const rng = prng.random();
        switch (fill) {
            .random, .nonfinite => {
                for (self.h_h) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                for (self.scale_h) |*v| v.* = 0.5 + rng.float(f32);
                for (self.w_h) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                for (self.act_h) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                if (fill == .nonfinite) {
                    if (isUp(self.kind)) {
                        self.act_h[0] = c.toBf16(std.math.nan(f32));
                    } else {
                        self.h_h[0] = c.toBf16(std.math.nan(f32));
                    }
                }
            },
            .stress => {
                for (self.h_h) |*v| v.* = c.toBf16(1.0);
                if (isUp(self.kind)) {
                    @memset(self.scale_h, 1.0);
                    for (0..shape.rows) |r| for (0..shape.k) |k| {
                        const v: f32 = if (k == 0) 1.0 else if (k == shape.k / 2) 0.0 else 512.0;
                        self.act_h[r * shape.k + k] = c.toBf16(v);
                    };
                    for (0..w_rows) |j| for (0..shape.k) |k| {
                        const v: f32 = if (k == 0) -4.0 else if (k < shape.k / 2) 64.0 else if (k == shape.k / 2) 0.0 else -64.0;
                        self.w_h[j * shape.k + k] = c.toBf16(v);
                    };
                } else {
                    for (0..wide) |k| self.scale_h[k] = if (k == 0) 1.0 else if (k == wide / 2) 0.0 else 64.0;
                    for (0..w_rows) |j| for (0..shape.k) |k| {
                        const v: f32 = if (k == 0) 1.0 else if (k < shape.k / 2) 16.0 else if (k == shape.k / 2) 0.0 else -16.0;
                        self.w_h[j * shape.k + k] = c.toBf16(v);
                    };
                }
            },
        }
        for (0..shape.rows) |r| for (0..nc) |ci| for (0..4) |st| {
            var ss: f32 = 0;
            for (0..256) |j| {
                const hv: f32 = @floatCast(c.fromBf16(self.h_h[r * wide + st * d + ci * 256 + j]));
                ss += hv * hv;
            }
            self.pss_h[(r * nc + ci) * 4 + st] = ss;
        };
        const dev_scale = try a.dupe(f32, self.scale_h);
        defer a.free(dev_scale);
        if (isControl(self.kind)) for (dev_scale) |*v| {
            v.* *= 1.5;
        };
        const npad = (w_rows + 127) / 128 * 128;
        const tiled = try a.alloc(u16, npad * shape.k);
        defer a.free(tiled);
        q.packBf16(tiled, self.w_h, w_rows, shape.k);
        self.dh = try self.rig.input(std.mem.sliceAsBytes(self.h_h));
        self.dpss = try self.rig.input(std.mem.sliceAsBytes(self.pss_h));
        self.dscale = try self.rig.input(std.mem.sliceAsBytes(dev_scale));
        self.dw = try self.rig.input(std.mem.sliceAsBytes(tiled));
        if (isUp(self.kind)) {
            self.dact = try self.rig.input(std.mem.sliceAsBytes(self.act_h));
            self.xsm = try self.rig.scratch(shape.rows * (d / 32) * 4);
            self.out = try self.rig.output(self.count() * 2);
        } else {
            self.out = try self.rig.output(self.count() * 4);
        }
        return true;
    }

    pub fn run(self: *VtcHcn) !void {
        const s = self.shape;
        const d = dims(self.kind);
        const m_t = mt(self.kind);
        var a: cuda.Args = .{};
        if (isUp(self.kind)) {
            for ([_]u64{ self.dact, self.dw, self.dh, self.dpss, self.dscale, self.out, self.xsm }) |p| a.add(p);
            for ([_]usize{ s.rows, d, d / 256 }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(self.eps);
            const grid_x = ((s.rows + 16 * m_t - 1) / (16 * m_t)) * (d / 32);
            const sh: u32 = @intCast(16 * m_t * (640 + 256 + 16));
            try cuda.launch.launch(self.func, .{ .grid = .{ .x = @intCast(grid_x) }, .block = .{ .x = 256 }, .shared = sh }, self.rig.s, &a);
        } else {
            for ([_]u64{ self.dh, self.dpss, self.dscale, self.dw, self.out }) |p| a.add(p);
            for ([_]usize{ s.rows, s.n, s.k, 1, d, d / 256, 4 }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(self.eps);
            const grid_x = ((s.rows + 16 * m_t - 1) / (16 * m_t)) * 2;
            const sh: u32 = @intCast(3 * 16 * m_t * 128 + 16 * m_t * 8 * 4);
            try cuda.launch.launch(self.func, .{ .grid = .{ .x = @intCast(grid_x) }, .block = .{ .x = 224 }, .shared = sh }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    fn rinv64(self: *const VtcHcn, r: usize, st: usize) f64 {
        const d = dims(self.kind);
        const nc = d / 256;
        var total: f64 = 0;
        for (0..nc) |ci| total += self.pss_h[(r * nc + ci) * 4 + st];
        return 1.0 / @sqrt(total / @as(f64, @floatFromInt(d)) + @as(f64, self.eps));
    }

    pub fn reference(self: *VtcHcn, want: []f64, mag: []f64) !void {
        const d = dims(self.kind);
        const wide = 4 * d;
        const k = self.shape.k;
        @memset(self.allow_extra, 0);
        if (isUp(self.kind)) {
            for (0..self.shape.rows) |r| {
                var rv: [4]f64 = undefined;
                for (0..4) |st| rv[st] = self.rinv64(r, st);
                for (0..d) |dd| {
                    var total: f64 = 0;
                    var abs_tot: f64 = 0;
                    var ex: f64 = 0;
                    for (0..4) |st| {
                        const col = st * d + dd;
                        const nv = c.fromBf16(self.h_h[r * wide + col]) * rv[st] * self.scale_h[col];
                        var sum: f64 = 0;
                        var abs_u: f64 = 0;
                        for (0..k) |i| {
                            const t = c.fromBf16(self.act_h[r * k + i]) * c.fromBf16(self.w_h[col * k + i]);
                            sum += t;
                            abs_u += @abs(t);
                        }
                        const sg = sigmoid(sum);
                        const term = sg * nv;
                        total += term;
                        abs_tot += @abs(term);
                        if (self.fill == .random) {
                            const du = 0x1p-11 * abs_u + 0x1p-8 * @abs(sum);
                            const dsg = 0.25 * du + 0x1p-8 * sg;
                            ex += dsg * @abs(nv) + sg * (0x1p-8 * @abs(nv)) + 0x1p-8 * @abs(term);
                        }
                    }
                    const o = r * d + dd;
                    want[o] = total / 4.0;
                    mag[o] = abs_tot / 4.0;
                    self.allow_extra[o] = ex / 4.0;
                }
            }
        } else {
            const nv = try self.rig.gpu.gpa.alloc(f64, wide);
            defer self.rig.gpu.gpa.free(nv);
            for (0..self.shape.rows) |r| {
                for (0..4) |st| {
                    const rv = self.rinv64(r, st);
                    for (0..d) |dd| {
                        const col = st * d + dd;
                        nv[col] = c.fromBf16(self.h_h[r * wide + col]) * rv * self.scale_h[col];
                    }
                }
                for (0..self.shape.n) |j| {
                    var sum: f64 = 0;
                    var abs_s: f64 = 0;
                    for (0..wide) |i| {
                        const t = nv[i] * c.fromBf16(self.w_h[j * wide + i]);
                        sum += t;
                        abs_s += @abs(t);
                    }
                    const o = r * self.shape.n + j;
                    want[o] = sum;
                    mag[o] = abs_s;
                    if (self.fill == .random) self.allow_extra[o] = (0x1p-8 + 0x1p-11) * abs_s;
                }
            }
        }
    }

    pub fn bounds(self: *VtcHcn, _: []const f64, _: []const f64, allow: []f64) !void {
        for (allow, self.allow_extra) |*l, x| l.* += x;
    }

    pub fn simulate(self: *VtcHcn, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.gpu.gpa;
        const d = dims(self.kind);
        const wide = 4 * d;
        const k = self.shape.k;
        const t = try a.alloc(f64, k);
        defer a.free(t);
        if (isUp(self.kind)) {
            for (0..self.shape.rows) |r| {
                var rv: [4]f64 = undefined;
                for (0..4) |st| rv[st] = self.rinv64(r, st);
                for (0..d) |dd| {
                    var total: f64 = 0;
                    for (0..4) |st| {
                        const col = st * d + dd;
                        const nv = c.fromBf16(self.h_h[r * wide + col]) * rv[st] * self.scale_h[col];
                        for (0..k) |i| t[i] = c.fromBf16(self.act_h[r * k + i]) * c.fromBf16(self.w_h[col * k + i]);
                        total += sigmoid(core.contract.rows.sumIn(acc, order, t)) * nv;
                    }
                    out[r * d + dd] = total / 4.0;
                }
            }
        } else {
            const nv = try a.alloc(f64, wide);
            defer a.free(nv);
            for (0..self.shape.rows) |r| {
                for (0..4) |st| {
                    const rv = self.rinv64(r, st);
                    for (0..d) |dd| {
                        const col = st * d + dd;
                        nv[col] = c.fromBf16(self.h_h[r * wide + col]) * rv * self.scale_h[col];
                    }
                }
                for (0..self.shape.n) |j| {
                    for (0..wide) |i| t[i] = nv[i] * c.fromBf16(self.w_h[j * wide + i]);
                    out[r * self.shape.n + j] = core.contract.rows.sumIn(acc, order, t);
                }
            }
        }
    }
};

pub const Group = struct {
    a: std.mem.Allocator,
    hcn_125b: cuda.Module,
    hcn_q4: cuda.Module,
    hcns: [hcn_kinds.len]VtcHcn,

    const hcn_kinds = std.enums.values(HcnKind);

    fn hcnFn(m125: cuda.Module, mq4: cuda.Module, kind: HcnKind) !cuda.Function {
        const mod = if (VtcHcn.isQwen4(kind)) mq4 else m125;
        const sym: [:0]const u8 = switch (kind) {
            .down2_125b, .down2_qwen4 => "fn_hcn_down2",
            .down3_125b, .down3_qwen4, .ctl_down3_125b => "fn_hcn_down3",
            .down4_125b, .down4_qwen4 => "fn_hcn_down4",
            .up3_125b, .up3_qwen4, .ctl_up3_qwen4 => "fn_hcn_up3",
        };
        const f = try mod.function(sym);
        const m_t = VtcHcn.mt(kind);
        const sh: u32 = if (VtcHcn.isUp(kind)) @intCast(16 * m_t * (640 + 256 + 16)) else @intCast(3 * 16 * m_t * 128 + 16 * m_t * 8 * 4);
        try f.allowDynamicShared(sh);
        return f;
    }

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        self.a = a;
        self.hcn_125b = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_hcn_vtc);
        errdefer self.hcn_125b.unload();
        self.hcn_q4 = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_hcn_qwen4_vtc);
        errdefer self.hcn_q4.unload();
        for (&self.hcns, hcn_kinds) |*x, kind| x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .func = try hcnFn(self.hcn_125b, self.hcn_q4, kind), .kind = kind };
        errdefer for (&self.hcns) |*x| x.deinit();
        for (&self.hcns) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (&self.hcns) |*x| x.deinit();
        self.hcn_q4.unload();
        self.hcn_125b.unload();
        self.a.destroy(self);
    }
};
