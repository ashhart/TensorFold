//! End-to-end FITQ 2.0 CUDA stage-1 + epilogue contract cases (`fitq2.cu`) for contract_hy4_fitq2.zig.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fitq2_codes = core.fitq.codes2;
const rig_ = @import("contract_rig.zig");
const base = @import("contract_hy4_fitq2.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const ExpertDesc = base.ExpertDesc;

pub const MoeStage = enum { gu_c8, gu_c7, gu_any, dn_c8, dn_c7, dn_any };
pub const MoeFault = enum { none, no_limit, wrong_code, zero_os };

const moe_shapes = [_]c.Shape{ .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 5, .n = 128, .k = 128 } };

fn zeroDepth(_: c.Shape) usize {
    return 0;
}

pub const MoeCase = struct {
    rig: rig_.Rig,
    fn_stage: cuda.Function,
    fn_alt: cuda.Function,
    fn_epi: cuda.Function,
    stage: MoeStage,
    fault: MoeFault = .none,
    shape: c.Shape = undefined,
    dev_x: u64 = 0,
    dev_jobs: u64 = 0,
    dev_pairs: u64 = 0,
    dev_part: u64 = 0,
    dev_si: u64 = 0,
    dev_out: u64 = 0,
    h_x: []f32 = &.{},
    plain_g: []f32 = &.{},
    plain_u: []f32 = &.{},
    plain_d: []f32 = &.{},
    gu_si: []u8 = &.{},
    dn_si: []u8 = &.{},
    limit_v: f32 = 0.5,

    pub fn deinit(self: *MoeCase) void {
        self.free();
        self.rig.deinit();
    }
    fn free(self: *MoeCase) void {
        const a = self.rig.gpu.gpa;
        for ([_][]f32{ self.h_x, self.plain_g, self.plain_u, self.plain_d }) |s| a.free(s);
        a.free(self.gu_si);
        a.free(self.dn_si);
        self.h_x = &.{};
        self.plain_g = &.{};
        self.plain_u = &.{};
        self.plain_d = &.{};
        self.gu_si = &.{};
        self.dn_si = &.{};
    }
    fn isGu(s: MoeStage) bool {
        return s == .gu_c8 or s == .gu_c7 or s == .gu_any;
    }
    fn codeOf(s: MoeStage) u8 {
        return switch (s) {
            .gu_c8, .dn_c8 => 8,
            .gu_c7, .dn_c7 => 7,
            .gu_any, .dn_any => 15,
        };
    }
    pub fn kernel(self: *MoeCase) g.Kernel {
        const name: []const u8 = switch (self.fault) {
            .none => switch (self.stage) {
                .gu_c8 => "cuda hy4_fitq2 tf_hy4_fitq2_moe_gu_c8 + gu_epilogue",
                .gu_c7 => "cuda hy4_fitq2 tf_hy4_fitq2_moe_gu_c7 + gu_epilogue",
                .gu_any => "cuda hy4_fitq2 tf_hy4_fitq2_moe_gu_any + gu_epilogue",
                .dn_c8 => "cuda hy4_fitq2 tf_hy4_fitq2_moe_dn_c8 + dn_epilogue_f32",
                .dn_c7 => "cuda hy4_fitq2 tf_hy4_fitq2_moe_dn_c7 + dn_epilogue_f32",
                .dn_any => "cuda hy4_fitq2 tf_hy4_fitq2_moe_dn_any + dn_epilogue_f32",
            },
            .no_limit => "control: hy4_fitq2 gu_epilogue omits SwiGLU clamp",
            .wrong_code => if (isGu(self.stage)) "control: hy4_fitq2 gu_c8 launched on c7 weights" else "control: hy4_fitq2 dn_c8 launched on c7 weights",
            .zero_os => "control: hy4_fitq2 dn_epilogue_f32 drops out_signs",
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = zeroDepth,
                .ops = 64,
                .mids = if (isGu(self.stage)) 3 else 0,
                .out = .f32,
                .served = &moe_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fault != .none) .shapes else null,
        };
    }
    pub fn bounds(self: *const MoeCase, want: []const f64, mag: []const f64, allow: []f64) !void {
        for (allow, want, mag) |*l, w, m| {
            l.* = if (isGu(self.stage))
                @abs(w) * 0.03 + m * 0.01 + 0.02
            else
                @abs(w) * 1e-3 + m * 1e-4 + 1e-4;
        }
    }
    const vt = g.hooks(MoeCase);

    fn makeMat(self: *MoeCase, rng: std.Random, code: u8, n: usize, k: usize, si: []const u8, zero_os: bool) !struct { w: u64, s: u64, os: u64, unit: f32, plain: []f32 } {
        const a = self.rig.gpu.gpa;
        const c_opt: ?fitq2_codes.Code = if (code == 15) null else @fromBackingInt(@intCast(code));
        const unit: f32 = if (c_opt) |cd| cd.spec().unit32() else 1.0;
        const pay_len: usize = if (c_opt) |cd| (k / 16) * (n / 16) * @as(usize, cd.spec().W) * 4 else n * k;
        const pay = try a.alloc(u8, pay_len);
        defer a.free(pay);
        rng.bytes(pay);
        const s_row = try a.alloc(u8, n * 4);
        defer a.free(s_row);
        for (0..n) |i| {
            const sv: f32 = if (c_opt != null) (if (rng.boolean()) 0.08 else 0.05) else 0.002;
            std.mem.writeInt(u32, s_row[i * 4 ..][0..4], @bitCast(sv), .little);
        }
        const os = try a.alloc(u8, ((n + 31) / 32) * 4);
        defer a.free(os);
        rng.bytes(os);
        const plain = try a.alloc(f32, n * k);
        const scratch = try a.alloc(f64, n * k);
        defer a.free(scratch);
        fitq2_codes.decodeMatrixOriginal(c_opt, pay, s_row, si, os, n, k, 128, 128, unit, plain, scratch);
        if (zero_os) @memset(os, 0);
        return .{
            .w = try self.rig.input(pay),
            .s = try self.rig.input(s_row),
            .os = try self.rig.input(os),
            .unit = unit,
            .plain = plain,
        };
    }

    pub fn prepare(self: *MoeCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != 128 or shape.k != 128) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ (@as(u64, @backingInt(self.stage)) * 0x1357));
        const rng = prng.random();
        const n = shape.n;
        const k = shape.k;
        const code = codeOf(self.stage);
        self.gu_si = try a.alloc(u8, ((k + 31) / 32) * 4);
        self.dn_si = try a.alloc(u8, ((n + 31) / 32) * 4);
        rng.bytes(self.gu_si);
        rng.bytes(self.dn_si);
        self.h_x = try a.alloc(f32, shape.rows * k);
        for (self.h_x) |*v| v.* = c.fromBf16(base.randBf16(rng));
        if (fill == .nonfinite) {
            self.h_x[0] = std.math.nan(f32);
            if (shape.rows >= 2) self.h_x[k + 1] = if (isGu(self.stage)) std.math.inf(f32) else std.math.nan(f32);
        }
        const x_rot = try a.alloc(f32, shape.rows * k);
        defer a.free(x_rot);
        const si_in = if (isGu(self.stage)) self.gu_si else self.dn_si;
        const inv128 = 1.0 / @sqrt(128.0);
        for (0..shape.rows) |r| {
            var tmp: [128]f64 = undefined;
            for (0..128) |j| {
                var v: f64 = self.h_x[r * 128 + j];
                if (base.signBit(si_in, j)) v = -v;
                tmp[j] = v;
            }
            base.fwhtF64(&tmp);
            for (0..128) |j| x_rot[r * 128 + j] = @floatCast(tmp[j] * inv128);
        }
        self.dev_x = try self.rig.input(std.mem.sliceAsBytes(x_rot));
        var desc: ExpertDesc = .{
            .codes_g_u_d = @as(u32, code) | (@as(u32, code) << 8) | (@as(u32, code) << 16),
            .rot_log2 = 7 | (7 << 8) | (7 << 16) | (7 << 24),
            .pair_offset = 0,
            .count = @intCast(shape.rows),
        };
        if (isGu(self.stage)) {
            const mg = try self.makeMat(rng, code, n, k, self.gu_si, false);
            const mu = try self.makeMat(rng, code, n, k, self.gu_si, false);
            self.plain_g = mg.plain;
            self.plain_u = mu.plain;
            desc.gate_w = mg.w;
            desc.gate_s = mg.s;
            desc.gate_os = mg.os;
            desc.unit_g = mg.unit;
            desc.up_w = mu.w;
            desc.up_s = mu.s;
            desc.up_os = mu.os;
            desc.unit_u = mu.unit;
        } else {
            const md = try self.makeMat(rng, code, n, k, self.dn_si, self.fault == .zero_os);
            self.plain_d = md.plain;
            desc.down_w = md.w;
            desc.down_s = md.s;
            desc.down_os = md.os;
            desc.unit_d = md.unit;
        }
        const pairs = try a.alloc([2]u32, shape.rows);
        defer a.free(pairs);
        for (pairs, 0..) |*p, r| p.* = .{ @intCast(r), @intCast(r) };
        self.dev_jobs = try self.rig.input(std.mem.asBytes(&desc));
        self.dev_pairs = try self.rig.input(std.mem.sliceAsBytes(pairs));
        self.dev_si = try self.rig.input(self.dn_si);
        self.dev_part = try self.rig.scratch(shape.rows * n * (if (isGu(self.stage)) @as(usize, 8) else 4));
        self.dev_out = try self.rig.output(shape.rows * n * 4);
        return true;
    }

    pub fn run(self: *MoeCase) !void {
        const f1 = if (self.fault == .wrong_code) self.fn_alt else self.fn_stage;
        if (isGu(self.stage)) {
            var a1: cuda.Args = .{};
            a1.add(self.dev_x);
            a1.add(self.dev_jobs);
            a1.add(self.dev_pairs);
            a1.add(self.dev_part);
            a1.add(@as(i32, 1));
            a1.add(@as(i32, @intCast(self.shape.k)));
            a1.add(@as(i32, @intCast(self.shape.n)));
            try cuda.launch.launch(f1, .{ .grid = .{ .x = @intCast(self.shape.n / 32), .y = 1, .z = 2 }, .block = .{ .x = 256 } }, self.rig.s, &a1);
            var a2: cuda.Args = .{};
            a2.add(self.dev_part);
            a2.add(self.dev_jobs);
            a2.add(self.dev_pairs);
            a2.add(self.dev_out);
            a2.add(self.dev_si);
            a2.add(@as(i32, 1));
            a2.add(@as(i32, @intCast(self.shape.n)));
            a2.add(@as(i32, 128));
            a2.add(if (self.fault == .no_limit) @as(f32, 0.0) else self.limit_v);
            try cuda.launch.launch(self.fn_epi, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 128 } }, self.rig.s, &a2);
        } else {
            var a1: cuda.Args = .{};
            a1.add(self.dev_x);
            a1.add(self.dev_jobs);
            a1.add(self.dev_pairs);
            a1.add(self.dev_part);
            a1.add(@as(i32, 1));
            a1.add(@as(i32, @intCast(self.shape.n)));
            a1.add(@as(i32, @intCast(self.shape.k)));
            try cuda.launch.launch(f1, .{ .grid = .{ .x = @intCast(self.shape.n / 32), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &a1);
            var a2: cuda.Args = .{};
            a2.add(self.dev_part);
            a2.add(self.dev_jobs);
            a2.add(self.dev_pairs);
            a2.add(self.dev_out);
            a2.add(@as(i32, 1));
            a2.add(@as(i32, @intCast(self.shape.n)));
            a2.add(@as(i32, 128));
            try cuda.launch.launch(self.fn_epi, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 128 } }, self.rig.s, &a2);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const MoeCase) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *MoeCase, want: []f64, mag: []f64) !void {
        const n = self.shape.n;
        const k = self.shape.k;
        const inv128 = 1.0 / @sqrt(128.0);
        for (0..self.shape.rows) |r| {
            if (!isGu(self.stage)) {
                for (0..n) |j| {
                    var s: f64 = 0;
                    var a: f64 = 0;
                    for (0..k) |i| {
                        const pr = @as(f64, self.h_x[r * k + i]) * @as(f64, self.plain_d[j * k + i]);
                        s += pr;
                        a += @abs(pr);
                    }
                    want[r * n + j] = s;
                    mag[r * n + j] = a;
                }
                continue;
            }
            var act: [128]f64 = undefined;
            var abs_sum: f64 = 0;
            for (0..128) |j| {
                var sg: f64 = 0;
                var su: f64 = 0;
                for (0..k) |i| {
                    const xv: f64 = self.h_x[r * k + i];
                    sg += xv * @as(f64, self.plain_g[j * k + i]);
                    su += xv * @as(f64, self.plain_u[j * k + i]);
                }
                const lim: f64 = self.limit_v;
                const gv = if (std.math.isNan(sg)) sg else @min(sg, lim);
                const uv = if (std.math.isNan(su)) su else std.math.clamp(su, -lim, lim);
                const v = (gv / (1.0 + @exp(-gv))) * uv;
                act[j] = if (base.signBit(self.dn_si, j)) -v else v;
                abs_sum += @abs(v);
            }
            base.fwhtF64(&act);
            for (0..128) |j| {
                want[r * 128 + j] = act[j] * inv128;
                mag[r * 128 + j] = abs_sum * inv128;
            }
        }
    }
};
