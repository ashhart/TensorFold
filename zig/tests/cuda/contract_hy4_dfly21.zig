//! Contract cases and planted controls for DFly2.1 kernels in `hy4_dfly2_glue.cu`.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const hr = @import("hy4_route_rows_cuda");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const dfly = hr.dfly2;

const H: usize = dfly.hidden;

fn zeroDepth(_: c.Shape) usize {
    return 0;
}

fn normDepth(_: c.Shape) usize {
    return H;
}

fn randBf16(rng: std.Random) u16 {
    return c.toBf16(rng.float(f32) * 2.0 - 1.0);
}

fn rbf(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}

fn rmsNormRow(src: []const f64, w: []const u16, eps: f64, want: []f64, mag: []f64) void {
    var ss: f64 = 0;
    for (src) |v| ss += v * v;
    const ri = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + eps);
    for (0..H) |i| {
        const y = @as(f64, c.fromBf16(w[i])) * rbf(src[i] * ri);
        want[i] = y;
        mag[i] = @abs(y);
    }
}

const fusion012_shapes = [_]c.Shape{
    .{ .rows = 5, .n = 2 * H, .k = H },
    .{ .rows = 10, .n = 2 * H, .k = H },
    .{ .rows = 12, .n = 2 * H, .k = H },
};

fn fusionBlockWidth(rows: usize) ?usize {
    if (rows == 0) return null;
    if (rows % 5 == 0) return 5;
    if (rows % dfly.qw == 0) return dfly.qw;
    return null;
}

pub const Fusion012Ctl = enum { none, drop_slots_12, hardcoded_qw6 };

// Float64-verified DFly2.1 fuse012 gated add across slots 0, 1, 2 + layer-0 RMSNorm, including 2x5-row batches.
pub const Fusion012Case = struct {
    rig: rig_.Rig,
    fn_main: cuda.Function,
    fn_ctl: ?cuda.Function = null,
    ctl_mode: Fusion012Ctl = .none,
    shape: c.Shape = undefined,
    eps: f32 = 1e-6,
    dev: [6]u64 = @splat(0),
    dev_out: u64 = 0,
    h_e: std.ArrayList(u16) = .empty,
    h_eh: std.ArrayList(f32) = .empty,
    h_gates: [3]std.ArrayList(u16) = @splat(.empty),
    h_wn: std.ArrayList(u16) = .empty,

    pub fn deinit(self: *Fusion012Case) void {
        const a = self.rig.gpu.gpa;
        self.h_e.deinit(a);
        self.h_eh.deinit(a);
        for (&self.h_gates) |*l| l.deinit(a);
        self.h_wn.deinit(a);
        self.rig.deinit();
    }

    pub fn kernel(self: *Fusion012Case) g.Kernel {
        const name = switch (self.ctl_mode) {
            .none => "cuda hy4_dfly2_glue hy4_dfly_fusion_gated_add_012_s1",
            .drop_slots_12 => "control: hy4_dfly2_glue fusion_012 drops slots 1 and 2",
            .hardcoded_qw6 => "control: hy4_dfly2_glue fusion_012 hardcodes qw=6",
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = zeroDepth,
                .ops = 24,
                .out = .bf16,
                .served = &fusion012_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fn_ctl != null) .shapes else null,
        };
    }

    pub fn bounds(self: *const Fusion012Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        const spec: c.Spec = .{ .name = "", .accum = .f32, .depth = normDepth, .ops = 24, .out = .bf16, .served = &fusion012_shapes };
        for (allow, want, mag) |*l, w, m| l.* = c.bound(spec, self.shape, w, m);
    }

    const vt = g.hooks(Fusion012Case);

    pub fn prepare(self: *Fusion012Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const qw = fusionBlockWidth(shape.rows) orelse return false;
        if (shape.n != 2 * H or shape.k != H) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0xdf21012);
        const rng = prng.random();
        const n_anc = shape.rows / qw;
        try self.h_e.resize(a, shape.rows * H);
        try self.h_eh.resize(a, 2 * n_anc * H);
        for (&self.h_gates) |*l| try l.resize(a, H);
        try self.h_wn.resize(a, H);
        for (self.h_e.items) |*v| v.* = randBf16(rng);
        for (self.h_eh.items) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
        for (&self.h_gates) |*l| for (l.items) |*v| {
            v.* = randBf16(rng);
        };
        for (self.h_wn.items) |*v| v.* = randBf16(rng);
        if (fill == .nonfinite) self.h_eh.items[5] = std.math.nan(f32);
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.h_e.items));
        self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(self.h_eh.items));
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(self.h_gates[0].items));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(self.h_gates[1].items));
        self.dev[4] = try self.rig.input(std.mem.sliceAsBytes(self.h_gates[2].items));
        self.dev[5] = try self.rig.input(std.mem.sliceAsBytes(self.h_wn.items));
        self.dev_out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *Fusion012Case) !void {
        const half_bytes = self.shape.rows * H * 2;
        const qw = fusionBlockWidth(self.shape.rows).?;
        const n_anc = self.shape.rows / qw;
        const e_rows: dfly.DflyRows = .{ .base = self.dev[0], .ld = H };
        var args: cuda.Args = .{};
        args.add(e_rows);
        args.add(self.dev[1]);
        args.add(@as(i64, H));
        args.add(@as(i64, @intCast(n_anc * H)));
        args.add(@as(i32, 2));
        args.add(self.dev[2]);
        if (self.ctl_mode != .drop_slots_12) {
            args.add(self.dev[3]);
            args.add(self.dev[4]);
        }
        args.add(self.dev[5]);
        args.add(self.eps);
        args.add(@as(i32, @intCast(qw)));
        args.add(self.dev_out);
        args.add(@as(i64, H));
        args.add(self.dev_out + half_bytes);
        args.add(@as(i64, H));
        const f = self.fn_ctl orelse self.fn_main;
        try cuda.launch.launch(f, .{ .grid = .{ .x = 1, .y = @intCast(self.shape.rows), .z = 1 }, .block = .{ .x = 384 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const Fusion012Case) usize {
        return self.shape.rows * 2 * H;
    }

    pub fn reference(self: *Fusion012Case, want: []f64, mag: []f64) !void {
        var row_buf: [H]f64 = undefined;
        const half = self.shape.rows * H;
        const qw = fusionBlockWidth(self.shape.rows).?;
        const n_anc = self.shape.rows / qw;
        for (0..self.shape.rows) |r| {
            const slot = r % qw;
            const anc = r / qw;
            for (0..H) |i| {
                var h: f64 = c.fromBf16(self.h_e.items[r * H + i]);
                if (slot < 3) {
                    const s0: f64 = self.h_eh.items[anc * H + i];
                    const s1: f64 = self.h_eh.items[(n_anc + anc) * H + i];
                    const f_sum = rbf(s0 + s1);
                    const gv: f64 = c.fromBf16(self.h_gates[slot].items[i]);
                    h = rbf(h + rbf(gv * f_sum));
                }
                row_buf[i] = h;
                want[r * H + i] = h;
                mag[r * H + i] = @abs(h);
            }
            rmsNormRow(&row_buf, self.h_wn.items, self.eps, want[half + r * H ..][0..H], mag[half + r * H ..][0..H]);
        }
    }
};

const lc_prep_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = H },
    .{ .rows = 2, .n = 128, .k = H },
    .{ .rows = 4, .n = 256, .k = H },
    .{ .rows = 7, .n = 64, .k = H },
};

pub const LcPrepCtl = enum { none, skip_lc, trunc_64 };

// Exact byte-verified DFly2.1 logit-correction prep (`h_col` pack + `lc_f32` RNE) at production rank 128.
pub const LcPrepCase = struct {
    rig: rig_.Rig,
    fn_main: cuda.Function,
    fn_ctl: ?cuda.Function = null,
    ctl_mode: LcPrepCtl = .none,
    shape: c.Shape = undefined,
    ld_h: usize = H + 64,
    dev: [2]u64 = @splat(0),
    dev_out: u64 = 0,
    out_bytes: usize = 0,
    want: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *LcPrepCase) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    pub fn kernel(self: *LcPrepCase) g.Kernel {
        const name = switch (self.ctl_mode) {
            .none => "cuda hy4_dfly2_glue hy4_dfly_lc_prep_s1",
            .skip_lc => "control: hy4_dfly2_glue lc_prep skips lc_bf16 write",
            .trunc_64 => "control: hy4_dfly2_glue lc_prep truncates at rank 64",
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = zeroDepth,
                .out = .raw,
                .replaces = "host exact reference",
                .nan = .{ .stated = "exact byte match on normed copy and bf16 RNE lc_bf16 output" },
                .served = &lc_prep_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fn_ctl != null) .shapes else null,
        };
    }

    const vt = g.hooks(LcPrepCase);

    pub fn prepare(self: *LcPrepCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or (shape.n % 8) != 0 or shape.k != H) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0xdf21c01);
        const rng = prng.random();
        const rank = shape.n;
        const lc_in = try a.alloc(f32, shape.rows * rank);
        defer a.free(lc_in);
        const h_col = try a.alloc(u16, shape.rows * self.ld_h);
        defer a.free(h_col);
        for (lc_in) |*v| v.* = rng.float(f32) * 4.0 - 2.0;
        for (h_col) |*v| v.* = randBf16(rng);
        if (fill == .nonfinite) {
            lc_in[0] = std.math.nan(f32);
            lc_in[1] = std.math.inf(f32);
            lc_in[2] = -std.math.inf(f32);
            h_col[3] = 0x7fc0;
        }
        const norm_bytes = shape.rows * H * 2;
        const lc_bytes = shape.rows * rank * 2;
        self.out_bytes = norm_bytes + lc_bytes;
        try self.want.resize(a, self.out_bytes);
        const w_norm = std.mem.bytesAsSlice(u16, self.want.items[0..norm_bytes]);
        const w_lc = std.mem.bytesAsSlice(u16, self.want.items[norm_bytes..][0..lc_bytes]);
        for (0..shape.rows) |b| {
            @memcpy(w_norm[b * H ..][0..H], h_col[b * self.ld_h ..][0..H]);
            for (0..rank) |j| w_lc[b * rank + j] = c.toBf16(lc_in[b * rank + j]);
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(lc_in));
        self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(h_col));
        self.dev_out = try self.rig.output(self.out_bytes);
        return true;
    }

    pub fn run(self: *LcPrepCase) !void {
        const norm_bytes = self.shape.rows * H * 2;
        const out_view: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.dev_out, .len = self.out_bytes };
        try out_view.fill8(0xaa, self.rig.s.handle);
        var args: cuda.Args = .{};
        args.add(self.dev[0]);
        args.add(self.dev_out + norm_bytes);
        args.add(self.dev[1]);
        args.add(@as(i64, @intCast(self.ld_h)));
        args.add(self.dev_out);
        args.add(@as(i32, @intCast(self.shape.n)));
        const f = self.fn_ctl orelse self.fn_main;
        try cuda.launch.launch(f, .{ .grid = .{ .x = 1, .y = @intCast(self.shape.rows), .z = 1 }, .block = .{ .x = 384 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const LcPrepCase) usize {
        return self.out_bytes;
    }
    pub fn reference(_: *LcPrepCase, _: []f64, _: []f64) !void {}
    pub fn replaced(self: *LcPrepCase) ![]const u8 {
        return self.want.items;
    }
    pub fn check(self: *LcPrepCase, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        const norm_bytes = self.shape.rows * H * 2;
        if (!std.mem.eql(u8, got[0..norm_bytes], self.want.items[0..norm_bytes]))
            return "hy4_dfly_lc_prep_s1 normed bytes differ from exact reference";
        const g_lc = std.mem.bytesAsSlice(u16, got[norm_bytes..][0 .. self.out_bytes - norm_bytes]);
        const w_lc = std.mem.bytesAsSlice(u16, self.want.items[norm_bytes..][0 .. self.out_bytes - norm_bytes]);
        for (g_lc, w_lc) |a, b| {
            if (a == b) continue;
            if (((a & 0x7fff) > 0x7f80) and ((b & 0x7fff) > 0x7f80)) continue;
            return "hy4_dfly_lc_prep_s1 lc_bf16 bytes differ from exact reference";
        }
        if (!try self.rig.intact()) return "hy4_dfly_lc_prep_s1 overwrote guard region";
        return null;
    }
};

const add_scaled_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 4096, .k = 1 },
    .{ .rows = 1, .n = 4103, .k = 1 },
    .{ .rows = 2, .n = 4096, .k = 1 },
    .{ .rows = 4, .n = 16384, .k = 1 },
};

// Float64-verified DFly2.1 scaled logit delta FMA (`logits += scale * bf16(delta)`); control omits scale.
pub const AddScaledCase = struct {
    rig: rig_.Rig,
    fn_main: cuda.Function,
    fn_ctl: ?cuda.Function = null,
    shape: c.Shape = undefined,
    scale: f32 = 0.75,
    dev_delta: u64 = 0,
    dev_out: u64 = 0,
    h_logits: std.ArrayList(f32) = .empty,
    h_delta: std.ArrayList(f32) = .empty,

    pub fn deinit(self: *AddScaledCase) void {
        const a = self.rig.gpu.gpa;
        self.h_logits.deinit(a);
        self.h_delta.deinit(a);
        self.rig.deinit();
    }

    pub fn kernel(self: *AddScaledCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.fn_ctl == null) "cuda hy4_dfly2_glue hy4_dfly_add_scaled_logits_f32" else "control: hy4_dfly2_glue add_scaled_logits drops scale",
                .accum = .none,
                .depth = zeroDepth,
                .ops = 2,
                .out = .f32,
                .served = &add_scaled_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fn_ctl != null) .shapes else null,
        };
    }

    const vt = g.hooks(AddScaledCase);

    pub fn prepare(self: *AddScaledCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const n = self.count();
        var prng = std.Random.DefaultPrng.init(seed ^ 0xdf21add);
        const rng = prng.random();
        try self.h_logits.resize(a, n);
        try self.h_delta.resize(a, n);
        for (self.h_logits.items) |*v| v.* = rng.float(f32) * 10.0 - 5.0;
        for (self.h_delta.items) |*v| v.* = rng.float(f32) * 4.0 - 2.0;
        if (fill == .nonfinite and n >= 6) {
            self.h_logits.items[0] = std.math.nan(f32);
            self.h_delta.items[1] = std.math.nan(f32);
            self.h_logits.items[2] = std.math.inf(f32);
            self.h_delta.items[3] = -std.math.inf(f32);
            self.h_logits.items[4] = std.math.inf(f32);
            self.h_delta.items[4] = -std.math.inf(f32);
        }
        self.dev_delta = try self.rig.input(std.mem.sliceAsBytes(self.h_delta.items));
        self.dev_out = try self.rig.output(n * 4);
        return true;
    }

    pub fn run(self: *AddScaledCase) !void {
        const n = self.count();
        const out_view: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.dev_out, .len = n * 4 };
        try out_view.upload(0, std.mem.sliceAsBytes(self.h_logits.items));
        var args: cuda.Args = .{};
        args.add(self.dev_out);
        args.add(self.dev_delta);
        args.add(self.scale);
        args.add(@as(i64, @intCast(n)));
        const gx: u32 = @intCast((n + 255) / 256);
        const f = self.fn_ctl orelse self.fn_main;
        try cuda.launch.launch(f, .{ .grid = .{ .x = gx, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const AddScaledCase) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *AddScaledCase, want: []f64, mag: []f64) !void {
        const s: f64 = self.scale;
        for (self.h_logits.items, self.h_delta.items, want, mag) |l, d, *w, *m| {
            const dr = rbf(d);
            const y = @mulAdd(f64, s, dr, l);
            w.* = y;
            m.* = @abs(s * dr) + @abs(l);
        }
    }
};
