//! Gates 1-4 kernel-contract suite and planted shader controls for all six Metal FITQ 2.0 kernels.
const std = @import("std");
const M = @import("metal");
const c = @import("contract").spec;
const g = @import("contract").gates;
const plan = @import("fitq2_plan");
const oracle = plan.oracle;
const sources = @import("kernel_sources");
const R = @import("rig.zig");
const ref = @import("metal_fitq2_ref.zig");

const compile_opts = M.CompileOptions{
    .language = M.types.languageVersion(3, 2),
    .math_functions = .precise,
};

fn buildPipeline(a: std.mem.Allocator, device: M.Device, sym: [:0]const u8, fault: ref.Fault) !M.Pipeline {
    const owned = if (fault != .none) try ref.faultSource(a, sources.core_fitq2_kernels, fault) else null;
    defer if (owned) |buf| a.free(buf);
    var lib = try M.Library.fromSource(device, owned orelse sources.core_fitq2_kernels, compile_opts);
    defer lib.deinit();
    return M.Pipeline.init(device, lib, sym, false);
}

const Case = struct {
    a: std.mem.Allocator,
    rig: R.Rig,
    pipe: M.Pipeline,
    kind: ref.Kind,
    fault: ref.Fault,
    shape: c.Shape = .{ .rows = 1, .n = 1, .k = 1 },
    weights: std.ArrayList(u8) = .empty,
    descs: []plan.Desc = &.{},
    x_bytes: []u8 = &.{},
    signs: []u8 = &.{},
    routes: []u32 = &.{},
    mix_exp: []u16 = &.{},
    mix_w: []u16 = &.{},
    mix_sh: []u16 = &.{},
    mix_g: []u16 = &.{},
    want_q: []u8 = &.{},
    want_f32: []f32 = &.{},
    want_bf16: []u16 = &.{},
    bufs: [5]R.Ref = undefined,
    out_ref: R.Ref = undefined,
    out_ref2: R.Ref = undefined,
    groups: [3]u32 = .{ 1, 1, 1 },
    call_val: plan.Call = undefined,
    rot_val: plan.RotCall = undefined,
    mix_val: plan.MixCall = undefined,
    desc_idx: u32 = 0,
    out_rows: usize = 0,

    const vtable = g.hooks(Case);

    fn kernel(self: *Case) g.Kernel {
        const gate: ?g.Gate = switch (self.fault) {
            .none => null,
            .drop_s_row => .shapes,
            .fwht_f16, .dense_f16, .moe_f16, .swiglu_f16, .mix_f16 => .sums,
        };
        return .{ .spec = ref.specFor(self.kind, self.fault), .ctx = self, .vt = &vtable, .control = gate };
    }

    fn clearData(self: *Case) void {
        self.weights.clearRetainingCapacity();
        inline for (.{ "descs", "x_bytes", "signs", "routes", "mix_exp", "mix_w", "mix_sh", "mix_g", "want_q", "want_f32", "want_bf16" }) |f| {
            if (@field(self, f).len > 0) self.a.free(@field(self, f));
            @field(self, f) = &.{};
        }
        self.rig.reset();
    }

    fn deinit(self: *Case) void {
        self.clearData();
        self.weights.deinit(self.a);
        self.rig.deinit();
        self.pipe.deinit();
    }

    fn prepDequant(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n > plan.code_count or shape.k == 0 or (shape.k & 15) != 0) return false;
        const code: u32 = @intCast(shape.n - 1);
        const mat_n: u32 = @intCast(shape.rows * 16);
        const mat_k: u32 = @intCast(shape.k);
        self.descs = try self.a.alloc(plan.Desc, 1);
        self.descs[0] = try ref.appendMatrix(self.a, &self.weights, code, mat_n, mat_k, 1, 1, 0, @truncate(seed +% code * 37));
        if (fill == .nonfinite) {
            ref.setRowScale(self.weights.items, self.descs[0], 0, std.math.nan(f32));
            ref.setRowScale(self.weights.items, self.descs[0], 1, std.math.inf(f32));
            ref.setRowScale(self.weights.items, self.descs[0], 2, -std.math.inf(f32));
        }
        const ext = try plan.dequantBytes(self.descs[0]);
        _ = try plan.validateDequantDispatch(self.descs, 0, self.weights.items.len, ext.q_bytes, ext.w_bytes);
        self.want_q = try self.a.alloc(u8, @intCast(ext.elements));
        self.want_f32 = try self.a.alloc(f32, @intCast(ext.elements));
        oracle.dequant(self.weights.items, self.descs[0], self.want_q, self.want_f32);
        self.bufs[0] = try self.rig.input(self.weights.items);
        self.bufs[1] = try self.rig.input(std.mem.sliceAsBytes(self.descs));
        self.out_ref = try self.rig.output(@intCast(ext.q_bytes));
        self.out_ref2 = try self.rig.output(@intCast(ext.w_bytes));
        self.desc_idx = 0;
        self.groups = ext.groups;
        return true;
    }

    fn prepRotIn(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const tokens: u32 = @intCast(shape.rows);
        const b: u32 = @intCast(shape.n);
        const k: u32 = @intCast(shape.k);
        if (tokens == 0 or !plan.rotationValid(b, k)) return false;
        const x_stride: u32 = if (fill == .stress) k else k + 16;
        const x_u16 = try self.a.alloc(u16, @as(usize, tokens) * x_stride);
        self.x_bytes = std.mem.sliceAsBytes(x_u16);
        self.signs = try self.a.alloc(u8, @intCast(plan.signBytes(k)));
        if (fill == .stress) {
            @memset(self.signs, 0);
            for (0..tokens) |tok| ref.fillStressVectorBf16(x_u16[tok * x_stride ..][0..k], b);
        } else {
            ref.fillPrng(self.signs, @truncate(seed +% b));
            ref.fillBf16Input(x_u16, @truncate(seed +% 701));
            if (fill == .nonfinite and tokens >= 4) {
                @memset(self.signs, 0);
                for (0..3) |tok| @memset(x_u16[tok * x_stride ..][0..b], 0);
                x_u16[0] = oracle.bf16(std.math.nan(f32));
                x_u16[x_stride] = oracle.bf16(std.math.inf(f32));
                x_u16[2 * x_stride] = oracle.bf16(-std.math.inf(f32));
            }
        }
        self.rot_val = .{ .tokens = tokens, .k = k, .rot_in = b, .x_stride = x_stride };
        const disp = try plan.validateRotDispatch(self.rot_val, self.x_bytes.len, self.signs.len, @as(u64, tokens) * k * 4);
        self.want_f32 = try self.a.alloc(f32, @as(usize, tokens) * k);
        oracle.rotInBf16(x_u16, self.signs, self.rot_val, self.want_f32);
        self.bufs[0] = try self.rig.input(self.x_bytes);
        self.bufs[1] = try self.rig.input(self.signs);
        self.out_ref = try self.rig.output(@intCast(disp.output_bytes));
        self.groups = disp.groups;
        return true;
    }

    fn prepDense(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const tokens: u32 = @intCast(shape.rows);
        const n: u32 = @intCast(shape.n);
        const k: u32 = @intCast(shape.k);
        if (tokens == 0 or n == 0 or k == 0 or (n & 15) != 0 or (k & 15) != 0) return false;
        self.descs = try self.a.alloc(plan.Desc, 1);
        if (fill == .stress or fill == .nonfinite) {
            self.descs[0] = try ref.appendPlain8Matrix(self.a, &self.weights, n, k, 129, 1.0, 0);
            const x_u16 = try self.a.alloc(u16, @as(usize, tokens) * k);
            self.x_bytes = std.mem.sliceAsBytes(x_u16);
            if (fill == .stress) {
                for (0..tokens) |tok| ref.fillStressVectorBf16(x_u16[tok * k ..][0..k], k);
            } else {
                ref.fillBf16Input(x_u16, @truncate(seed +% 33));
                for (0..3) |tok| @memset(x_u16[tok * k ..][0..k], 0);
                x_u16[0] = oracle.bf16(std.math.nan(f32));
                x_u16[k] = oracle.bf16(std.math.inf(f32));
                x_u16[2 * k] = oracle.bf16(-std.math.inf(f32));
            }
        } else {
            const rep_codes = [_]u32{ 0, 1, 2, 3, 5, 6, 8, 9, 10, 12, 13, 14, 15 };
            const code = rep_codes[@intCast(seed % rep_codes.len)];
            const rot: u32 = if (n == 64 or k == 64) 1 else if (n >= 512 and k >= 512) 512 else if (n >= 256 and k >= 256) 256 else 128;
            const pre_rot = (seed & 1) != 0;
            self.descs[0] = try ref.appendMatrix(self.a, &self.weights, code, n, k, rot, rot, if (pre_rot) plan.flag_input_rotated else 0, @truncate(seed +% 1100));
            if (pre_rot) {
                const x_f32 = try self.a.alloc(f32, @as(usize, tokens) * k);
                self.x_bytes = std.mem.sliceAsBytes(x_f32);
                const tmp = try self.a.alloc(u16, @as(usize, tokens) * k);
                defer self.a.free(tmp);
                ref.fillBf16Input(tmp, @truncate(seed +% 53));
                if (rot > 1) {
                    oracle.rotInBf16(tmp, self.weights.items[@intCast(self.descs[0].sign_in_off)..], .{ .tokens = tokens, .k = k, .rot_in = rot, .x_stride = k }, x_f32);
                } else {
                    for (x_f32, tmp) |*dst, h| dst.* = oracle.bf16ToF32(h);
                }
            } else {
                const x_u16 = try self.a.alloc(u16, @as(usize, tokens) * k);
                self.x_bytes = std.mem.sliceAsBytes(x_u16);
                ref.fillBf16Input(x_u16, @truncate(seed +% 53));
            }
        }
        self.call_val = .{ .tokens = tokens, .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = k, .y_stride = n };
        const disp = try plan.validateDenseDispatch(self.descs, self.call_val, self.weights.items.len, self.x_bytes.len, @as(u64, tokens) * n * 2);
        self.want_bf16 = try self.a.alloc(u16, @as(usize, tokens) * n);
        const scratch = try self.a.alloc(f32, @as(usize, k) + n);
        defer self.a.free(scratch);
        oracle.denseBf16(self.weights.items, self.descs, self.x_bytes, self.call_val, self.want_bf16, scratch);
        self.bufs[0] = try self.rig.input(self.weights.items);
        self.bufs[1] = try self.rig.input(std.mem.sliceAsBytes(self.descs));
        self.bufs[2] = try self.rig.input(self.x_bytes);
        self.out_ref = try self.rig.output(@intCast(disp.output_bytes));
        self.groups = disp.groups;
        self.out_rows = tokens;
        return true;
    }

    fn prepMoe(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const tokens: u32 = @intCast(shape.rows);
        const n: u32 = @intCast(shape.n);
        const k: u32 = @intCast(shape.k);
        if (tokens == 0 or n == 0 or k == 0 or (n & 15) != 0 or (k & 15) != 0) return false;
        const topk: u32 = if (fill == .stress) 1 else 2;
        const out_rows: usize = @as(usize, tokens) * topk;
        self.routes = try self.a.alloc(u32, out_rows);
        if (fill == .stress or fill == .nonfinite) {
            self.descs = try self.a.alloc(plan.Desc, 1);
            self.descs[0] = try ref.appendPlain8Matrix(self.a, &self.weights, n, k, 129, 1.0, 0);
            @memset(self.routes, 0);
            if (fill == .nonfinite and tokens >= 4) self.routes[3 * topk + 1] = plan.inactive_route;
            const x_u16 = try self.a.alloc(u16, @as(usize, tokens) * k);
            self.x_bytes = std.mem.sliceAsBytes(x_u16);
            if (fill == .stress) {
                for (0..tokens) |tok| ref.fillStressVectorBf16(x_u16[tok * k ..][0..k], k);
            } else {
                ref.fillBf16Input(x_u16, @truncate(seed +% 91));
                for (0..3) |tok| @memset(x_u16[tok * k ..][0..k], 0);
                x_u16[0] = oracle.bf16(std.math.nan(f32));
                x_u16[k] = oracle.bf16(std.math.inf(f32));
                x_u16[2 * k] = oracle.bf16(-std.math.inf(f32));
            }
        } else {
            const codes = [_]u32{ 6, 9, 10, 15 };
            const flag_opts = [_]u32{ 0, plan.flag_slot_input, plan.flag_input_rotated };
            const flags = flag_opts[@intCast(seed % flag_opts.len)];
            const rot_in: u32 = if (k >= 256 and k % 256 == 0) 256 else 128;
            const rot_out: u32 = if (n >= 256 and n % 256 == 0) 256 else 128;
            self.descs = try self.a.alloc(plan.Desc, codes.len);
            for (codes, 0..) |code, e| {
                self.descs[e] = try ref.appendMatrix(self.a, &self.weights, code, n, k, rot_in, rot_out, flags, @truncate(seed +% 3100 +% @as(u32, @intCast(e)) * 43));
            }
            for (self.routes, 0..) |*r, idx| r.* = if (idx == 1 and out_rows > 1) plan.inactive_route else @intCast((idx + seed) % codes.len);
            const in_rows: usize = if ((flags & plan.flag_slot_input) != 0) out_rows else tokens;
            if ((flags & plan.flag_input_rotated) != 0) {
                const x_f32 = try self.a.alloc(f32, in_rows * k);
                self.x_bytes = std.mem.sliceAsBytes(x_f32);
                const tmp = try self.a.alloc(u16, in_rows * k);
                defer self.a.free(tmp);
                ref.fillBf16Input(tmp, @truncate(seed +% 3500));
                for (x_f32, tmp) |*dst, h| dst.* = oracle.bf16ToF32(h);
            } else {
                const x_u16 = try self.a.alloc(u16, in_rows * k);
                self.x_bytes = std.mem.sliceAsBytes(x_u16);
                ref.fillBf16Input(x_u16, @truncate(seed +% 3500));
            }
        }
        self.call_val = .{ .tokens = tokens, .topk = topk, .num_experts = @intCast(self.descs.len), .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = k, .y_stride = n };
        const disp = try plan.validateMoeDispatch(self.descs, self.call_val, self.weights.items.len, self.x_bytes.len, @as(u64, out_rows) * n * 2, self.routes.len * 4, self.routes, false);
        self.want_bf16 = try self.a.alloc(u16, out_rows * n);
        const scratch = try self.a.alloc(f32, @as(usize, k) + n);
        defer self.a.free(scratch);
        oracle.moeBf16(self.weights.items, self.descs, self.x_bytes, self.routes, self.call_val, self.want_bf16, scratch);
        self.bufs[0] = try self.rig.input(self.weights.items);
        self.bufs[1] = try self.rig.input(std.mem.sliceAsBytes(self.descs));
        self.bufs[2] = try self.rig.input(self.x_bytes);
        self.bufs[3] = try self.rig.input(std.mem.sliceAsBytes(self.routes));
        self.out_ref = try self.rig.output(@intCast(disp.output_bytes));
        self.groups = disp.groups;
        self.out_rows = out_rows;
        return true;
    }

    fn prepMoeGu(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const tokens: u32 = @intCast(shape.rows);
        const n: u32 = @intCast(shape.n);
        const k: u32 = @intCast(shape.k);
        if (tokens == 0 or n == 0 or k == 0 or (n & 15) != 0 or (k & 15) != 0) return false;
        const topk: u32 = if (fill == .stress) 1 else 2;
        const out_rows: usize = @as(usize, tokens) * topk;
        self.routes = try self.a.alloc(u32, out_rows);
        const x_f32 = try self.a.alloc(f32, @as(usize, tokens) * k);
        self.x_bytes = std.mem.sliceAsBytes(x_f32);
        if (fill == .stress) {
            self.descs = try self.a.alloc(plan.Desc, 2);
            self.descs[0] = try ref.appendPlain8Matrix(self.a, &self.weights, n, k, 128, 1.0 / 512.0, plan.flag_input_rotated);
            for (0..n) |r| self.weights.items[@intCast(self.descs[0].payload_off + r * k)] = 129;
            self.descs[1] = try ref.appendPlain8Matrix(self.a, &self.weights, n, k, 129, 1.0, plan.flag_input_rotated);
            @memset(self.routes, 0);
            for (0..tokens) |tok| ref.fillStressVectorF32(x_f32[tok * k ..][0..k], k);
        } else if (fill == .nonfinite) {
            self.descs = try self.a.alloc(plan.Desc, 4);
            for (0..4) |i| self.descs[i] = try ref.appendPlain8Matrix(self.a, &self.weights, n, k, 129, 1.0, plan.flag_input_rotated);
            for (0..n) |r| self.weights.items[@intCast(self.descs[3].payload_off + r * k)] = 127;
            @memset(self.routes, 0);
            if (tokens >= 4) {
                self.routes[2 * topk] = 1;
                self.routes[2 * topk + 1] = 1;
                self.routes[3 * topk + 1] = plan.inactive_route;
            }
            var st: u32 = @truncate(seed +% 4901);
            for (x_f32) |*v| {
                st = st *% 1664525 +% 1013904223;
                v.* = @as(f32, @floatFromInt(@as(i32, @intCast((st >> 16) % 25)) - 12)) * 0.0625;
            }
            for (0..3) |tok| @memset(x_f32[tok * k ..][0..k], 0.0);
            x_f32[0] = std.math.nan(f32);
            x_f32[k] = std.math.inf(f32);
            x_f32[2 * k] = std.math.inf(f32);
        } else {
            const g_codes = [_]u32{ 1, 8, 11, 15 };
            const u_codes = [_]u32{ 6, 9, 12, 14 };
            const rot: u32 = if (n == 64 or k == 64) 1 else if (n >= 512 and k >= 512) 512 else if (n >= 256 and k >= 256) 256 else 128;
            self.descs = try self.a.alloc(plan.Desc, g_codes.len * 2);
            for (0..g_codes.len) |e| {
                self.descs[e] = try ref.appendMatrix(self.a, &self.weights, g_codes[e], n, k, rot, rot, plan.flag_input_rotated, @truncate(seed +% 4100 +% @as(u32, @intCast(e)) * 37));
                self.descs[g_codes.len + e] = try ref.appendMatrix(self.a, &self.weights, u_codes[e], n, k, rot, rot, plan.flag_input_rotated, @truncate(seed +% 4500 +% @as(u32, @intCast(e)) * 53));
            }
            for (self.routes, 0..) |*r, idx| r.* = if (idx == 1 and out_rows > 1) plan.inactive_route else @intCast((idx + seed) % g_codes.len);
            var st: u32 = @truncate(seed +% 4901);
            for (x_f32) |*v| {
                st = st *% 1664525 +% 1013904223;
                v.* = @as(f32, @floatFromInt(@as(i32, @intCast((st >> 16) % 25)) - 12)) * 0.0625;
            }
        }
        const n_exp: u32 = @intCast(self.descs.len / 2);
        self.call_val = .{ .tokens = tokens, .topk = topk, .num_experts = n_exp, .desc_base = 0, .desc_stride = 1, .up_desc_base = n_exp, .x_stride = k, .y_stride = n };
        const disp = try plan.validateMoeDispatch(self.descs, self.call_val, self.weights.items.len, self.x_bytes.len, @as(u64, out_rows) * n * 2, self.routes.len * 4, self.routes, true);
        self.want_bf16 = try self.a.alloc(u16, out_rows * n);
        const scratch = try self.a.alloc(f32, 2 * @as(usize, n));
        defer self.a.free(scratch);
        oracle.moeGuSwigluBf16(self.weights.items, self.descs, x_f32, self.routes, self.call_val, self.want_bf16, scratch);
        self.bufs[0] = try self.rig.input(self.weights.items);
        self.bufs[1] = try self.rig.input(std.mem.sliceAsBytes(self.descs));
        self.bufs[2] = try self.rig.input(self.x_bytes);
        self.bufs[3] = try self.rig.input(std.mem.sliceAsBytes(self.routes));
        self.out_ref = try self.rig.output(@intCast(disp.output_bytes));
        self.groups = disp.groups;
        self.out_rows = out_rows;
        return true;
    }

    fn prepMoeMix(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const tokens: u32 = @intCast(shape.rows);
        const hidden: u32 = @intCast(shape.n);
        const topk: u32 = @intCast(shape.k);
        if (tokens == 0 or hidden == 0 or topk == 0) return false;
        const slots: usize = @as(usize, tokens) * topk;
        self.mix_exp = try self.a.alloc(u16, slots * hidden);
        self.mix_w = try self.a.alloc(u16, slots);
        self.mix_sh = try self.a.alloc(u16, @as(usize, tokens) * hidden);
        self.mix_g = try self.a.alloc(u16, tokens);
        if (fill == .stress) {
            @memset(self.mix_w, oracle.bf16(1.0));
            @memset(self.mix_sh, 0);
            @memset(self.mix_g, 0);
            for (0..tokens) |tok| for (0..topk) |j| {
                const v: f32 = if (j == 0) 16384.0 else if (j + 1 == topk) -16384.0 else 1.0;
                @memset(self.mix_exp[(tok * topk + j) * hidden ..][0..hidden], oracle.bf16(v));
            };
        } else {
            ref.fillBf16Input(self.mix_exp, @truncate(seed +% 5101));
            ref.fillBf16Input(self.mix_w, @truncate(seed +% 5201));
            ref.fillBf16Input(self.mix_sh, @truncate(seed +% 5301));
            for (self.mix_g, 0..) |*v, i| v.* = oracle.bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.75);
            if (fill == .nonfinite and tokens >= 4) {
                for (0..3) |tok| {
                    @memset(self.mix_w[tok * topk ..][0..topk], oracle.bf16(1.0));
                    @memset(self.mix_sh[tok * hidden ..][0..hidden], 0);
                    self.mix_g[tok] = 0;
                    for (0..topk) |j| @memset(self.mix_exp[(tok * topk + j) * hidden ..][0..hidden], 0);
                }
                @memset(self.mix_exp[0..hidden], oracle.bf16(std.math.nan(f32)));
                @memset(self.mix_exp[topk * hidden ..][0..hidden], oracle.bf16(std.math.inf(f32)));
                @memset(self.mix_exp[2 * topk * hidden ..][0..hidden], oracle.bf16(-std.math.inf(f32)));
            }
        }
        self.mix_val = .{ .hidden = hidden, .topk = topk, .tokens = tokens, .pad = 0 };
        const disp = try plan.validateMixDispatch(self.mix_val, self.mix_exp.len * 2, self.mix_w.len * 2, self.mix_sh.len * 2, self.mix_g.len * 2, self.mix_sh.len * 2);
        self.want_bf16 = try self.a.alloc(u16, @as(usize, tokens) * hidden);
        oracle.moeMixBf16(self.mix_exp, self.mix_w, self.mix_sh, self.mix_g, self.mix_val, self.want_bf16);
        self.bufs[0] = try self.rig.input(std.mem.sliceAsBytes(self.mix_exp));
        self.bufs[1] = try self.rig.input(std.mem.sliceAsBytes(self.mix_w));
        self.bufs[2] = try self.rig.input(std.mem.sliceAsBytes(self.mix_sh));
        self.bufs[3] = try self.rig.input(std.mem.sliceAsBytes(self.mix_g));
        self.out_ref = try self.rig.output(@intCast(disp.out_bytes));
        self.groups = disp.groups;
        return true;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.clearData();
        self.shape = shape;
        return switch (self.kind) {
            .dequant => self.prepDequant(shape, fill, seed),
            .rot_in => self.prepRotIn(shape, fill, seed),
            .dense => self.prepDense(shape, fill, seed),
            .moe => self.prepMoe(shape, fill, seed),
            .moe_gu => self.prepMoeGu(shape, fill, seed),
            .moe_mix => self.prepMoeMix(shape, fill, seed),
        };
    }

    pub fn run(self: *Case) !void {
        const pass = self.rig.begin();
        pass.e.setPipeline(self.pipe);
        switch (self.kind) {
            .dequant => {
                pass.e.setBuffer(self.bufs[0].buf, self.bufs[0].off, 0);
                pass.e.setBuffer(self.bufs[1].buf, self.bufs[1].off, 1);
                pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 2);
                pass.e.setBuffer(self.out_ref2.buf, self.out_ref2.off, 3);
                pass.e.setValue(self.desc_idx, 4);
            },
            .rot_in => {
                pass.e.setBuffer(self.bufs[0].buf, self.bufs[0].off, 0);
                pass.e.setBuffer(self.bufs[1].buf, self.bufs[1].off, 1);
                pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 2);
                pass.e.setValue(self.rot_val, 3);
            },
            .dense => {
                for (0..3) |i| pass.e.setBuffer(self.bufs[i].buf, self.bufs[i].off, @intCast(i));
                pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 3);
                pass.e.setValue(self.call_val, 4);
            },
            .moe, .moe_gu => {
                for (0..3) |i| pass.e.setBuffer(self.bufs[i].buf, self.bufs[i].off, @intCast(i));
                pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 3);
                pass.e.setBuffer(self.bufs[3].buf, self.bufs[3].off, 4);
                pass.e.setValue(self.call_val, 5);
            },
            .moe_mix => {
                for (0..4) |i| pass.e.setBuffer(self.bufs[i].buf, self.bufs[i].off, @intCast(i));
                pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 4);
                pass.e.setValue(self.mix_val, 5);
            },
        }
        pass.e.dispatchGroups(M.Size.of(self.groups[0], self.groups[1], self.groups[2]), M.Size.of(128, 1, 1));
        try self.rig.finish(pass);
    }

    pub fn count(self: *Case) usize {
        return switch (self.kind) {
            .dequant => self.want_q.len,
            .rot_in => self.want_f32.len,
            .dense, .moe, .moe_gu, .moe_mix => self.want_bf16.len,
        };
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        @memset(mag, 0.0);
        switch (self.kind) {
            .dequant, .rot_in => for (want, self.want_f32) |*w, v| {
                w.* = @floatCast(v);
            },
            .dense, .moe, .moe_gu, .moe_mix => for (want, self.want_bf16) |*w, h| {
                w.* = @floatCast(oracle.bf16ToF32(h));
            },
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        switch (self.kind) {
            .dequant => @memset(out, 0.0),
            .rot_in => ref.simRotIn(self.x_bytes, self.signs, self.rot_val, acc, order, out),
            .dense => ref.simDot(self.weights.items, self.descs[0], self.x_bytes, self.out_rows, 1, acc, order, out),
            .moe => ref.simDot(self.weights.items, self.descs[0], self.x_bytes, self.out_rows, self.call_val.topk, acc, order, out),
            .moe_gu => ref.simMoeGu(self.weights.items, self.descs[0], self.descs[1], self.x_bytes, self.out_rows, self.call_val.topk, acc, order, out),
            .moe_mix => ref.simMoeMix(self.mix_exp, self.mix_w, self.mix_val, acc, order, out),
        }
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        var nf: usize = 0;
        var fin: usize = 0;
        switch (self.kind) {
            .dequant => {
                if (!std.mem.eql(u8, self.rig.bytes(self.out_ref, self.want_q.len), self.want_q)) return "fitq2 dequant integer mismatch";
                for (std.mem.bytesAsSlice(f32, self.rig.bytes(self.out_ref2, self.want_f32.len * 4)), self.want_f32) |x, y| {
                    if (std.math.isFinite(y)) fin += 1 else nf += 1;
                    if (!ref.matchF32Bits(x, y)) return "fitq2 dequant fp32 mismatch";
                }
            },
            .rot_in => for (std.mem.bytesAsSlice(f32, self.rig.bytes(self.out_ref, self.want_f32.len * 4)), self.want_f32) |x, y| {
                if (std.math.isFinite(y)) fin += 1 else nf += 1;
                if (!ref.matchF32Bits(x, y)) return "fitq2 rot_in fp32 mismatch";
            },
            .dense, .moe, .moe_gu, .moe_mix => for (std.mem.bytesAsSlice(u16, self.rig.bytes(self.out_ref, self.want_bf16.len * 2)), self.want_bf16) |x, y| {
                if (std.math.isFinite(oracle.bf16ToF32(y))) fin += 1 else nf += 1;
                if (!ref.matchBf16Bits(x, y)) return "fitq2 bf16 mismatch";
            },
        }
        if (gate == .nonfinite and (nf == 0 or fin == 0)) return "fitq2 nonfinite proof missing";
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: std.ArrayList(*Case),

    pub fn create(a: std.mem.Allocator, device: M.Device, queue: M.Queue, list: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const self = try a.create(Suite);
        self.* = .{ .a = a, .cases = .empty };
        errdefer self.destroy();
        const specs = [_]struct { sym: [:0]const u8, kind: ref.Kind, fault: ref.Fault }{
            .{ .sym = "tf_metal_fitq2_dequant", .kind = .dequant, .fault = .none },
            .{ .sym = "tf_metal_fitq2_dequant", .kind = .dequant, .fault = .drop_s_row },
            .{ .sym = "tf_metal_fitq2_rot_in_bf16", .kind = .rot_in, .fault = .none },
            .{ .sym = "tf_metal_fitq2_rot_in_bf16", .kind = .rot_in, .fault = .fwht_f16 },
            .{ .sym = "tf_metal_fitq2_dense_bf16", .kind = .dense, .fault = .none },
            .{ .sym = "tf_metal_fitq2_dense_bf16", .kind = .dense, .fault = .dense_f16 },
            .{ .sym = "tf_metal_fitq2_moe_bf16", .kind = .moe, .fault = .none },
            .{ .sym = "tf_metal_fitq2_moe_bf16", .kind = .moe, .fault = .moe_f16 },
            .{ .sym = "tf_metal_fitq2_moe_gu_swiglu_bf16", .kind = .moe_gu, .fault = .none },
            .{ .sym = "tf_metal_fitq2_moe_gu_swiglu_bf16", .kind = .moe_gu, .fault = .swiglu_f16 },
            .{ .sym = "tf_metal_fitq2_moe_mix_bf16", .kind = .moe_mix, .fault = .none },
            .{ .sym = "tf_metal_fitq2_moe_mix_bf16", .kind = .moe_mix, .fault = .mix_f16 },
        };
        for (specs) |sp| {
            if (only) |needle| if (std.mem.indexOf(u8, ref.specFor(sp.kind, sp.fault).name, needle) == null) continue;
            const item = try a.create(Case);
            errdefer a.destroy(item);
            item.* = .{
                .a = a,
                .rig = .{ .a = a, .device = device, .queue = queue },
                .pipe = try buildPipeline(a, device, sp.sym, sp.fault),
                .kind = sp.kind,
                .fault = sp.fault,
            };
            try self.cases.append(a, item);
            try list.append(a, item.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Suite) void {
        for (self.cases.items) |item| {
            item.deinit();
            self.a.destroy(item);
        }
        self.cases.deinit(self.a);
        self.a.destroy(self);
    }
};
