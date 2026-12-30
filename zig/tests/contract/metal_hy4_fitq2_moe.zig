//! Stage-1 + epilogue FITQ 2.0 Metal routed expert contract cases (SIMD + NAX) for metal_hy4_fitq2.zig.
const std = @import("std");
const mtl = @import("metal");
const fitq2_codes = @import("fitq_plan").format.codes2;
const contract = @import("contract");
const rig_ = @import("rig.zig");
const h = @import("metal_hy4.zig");
const fq = @import("metal_hy4_fitq2.zig");

const c = contract.spec;
const g = contract.gates;
const MoeJob = fq.MoeJob;

const MoeArgs = extern struct {
    num_jobs: u32,
    width: u32,
    inner: u32,
    topk: u32,
    limit: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const Variant = enum {
    gu_r1_c8,
    gu_m4_c8,
    gu_r1_c7,
    gu_m4_c7,
    gu_r1_any,
    gu_m4_any,
    dn_r1_c8,
    dn_m4_c8,
    dn_r1_c7,
    dn_m4_c7,
    dn_r1_any,
    dn_m4_any,
    nax_gu_c8,
    nax_gu_c7,
    nax_gu_any,
    nax_dn_c8,
    nax_dn_c7,
    nax_dn_any,
};

const r1_shapes = [_]c.Shape{.{ .rows = 1, .n = 128, .k = 128 }};
const m4_shapes = [_]c.Shape{ .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 5, .n = 128, .k = 128 } };
const nax_shapes = [_]c.Shape{ .{ .rows = 18, .n = 128, .k = 128 }, .{ .rows = 35, .n = 128, .k = 128 } };

fn toHalf(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn appendAligned(buf: *std.ArrayList(u8), a: std.mem.Allocator, bytes: []const u8) !u64 {
    const pad = std.mem.alignForward(usize, buf.items.len, 16) - buf.items.len;
    try buf.appendNTimes(a, 0, pad);
    const off: u64 = @intCast(buf.items.len);
    try buf.appendSlice(a, bytes);
    return off;
}

pub const MoeCase = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    stage_pipe: mtl.Pipeline,
    epi_pipe: mtl.Pipeline,
    v: Variant,
    fault: ?fq.Fault = null,
    wrong_code: bool = false,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    h_x: []f32 = &.{},
    plain_g: []f32 = &.{},
    plain_u: []f32 = &.{},
    plain_d: []f32 = &.{},
    gu_si: []u8 = &.{},
    dn_si: []u8 = &.{},
    slab_ref: rig_.Ref = undefined,
    x_ref: rig_.Ref = undefined,
    jobs_ref: rig_.Ref = undefined,
    pairs_ref: rig_.Ref = undefined,
    si_ref: rig_.Ref = undefined,
    part_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,
    limit_v: f32 = 0.5,

    fn isGu(v: Variant) bool {
        return switch (v) {
            .gu_r1_c8, .gu_m4_c8, .gu_r1_c7, .gu_m4_c7, .gu_r1_any, .gu_m4_any, .nax_gu_c8, .nax_gu_c7, .nax_gu_any => true,
            else => false,
        };
    }
    fn isNax(v: Variant) bool {
        return switch (v) {
            .nax_gu_c8, .nax_gu_c7, .nax_gu_any, .nax_dn_c8, .nax_dn_c7, .nax_dn_any => true,
            else => false,
        };
    }
    fn isR1(v: Variant) bool {
        return switch (v) {
            .gu_r1_c8, .gu_r1_c7, .gu_r1_any, .dn_r1_c8, .dn_r1_c7, .dn_r1_any => true,
            else => false,
        };
    }
    fn codeOf(v: Variant) u8 {
        return switch (v) {
            .gu_r1_c8, .gu_m4_c8, .dn_r1_c8, .dn_m4_c8, .nax_gu_c8, .nax_dn_c8 => 8,
            .gu_r1_c7, .gu_m4_c7, .dn_r1_c7, .dn_m4_c7, .nax_gu_c7, .nax_dn_c7 => 7,
            else => 15,
        };
    }
    fn stageSym(v: Variant) []const u8 {
        return switch (v) {
            .gu_r1_c8 => "tf_hy4_fitq2_moe_gu_r1_c8",
            .gu_m4_c8 => "tf_hy4_fitq2_moe_gu_m4_c8",
            .gu_r1_c7 => "tf_hy4_fitq2_moe_gu_r1_c7",
            .gu_m4_c7 => "tf_hy4_fitq2_moe_gu_m4_c7",
            .gu_r1_any => "tf_hy4_fitq2_moe_gu_r1_any",
            .gu_m4_any => "tf_hy4_fitq2_moe_gu_m4_any",
            .dn_r1_c8 => "tf_hy4_fitq2_moe_dn_r1_c8",
            .dn_m4_c8 => "tf_hy4_fitq2_moe_dn_m4_c8",
            .dn_r1_c7 => "tf_hy4_fitq2_moe_dn_r1_c7",
            .dn_m4_c7 => "tf_hy4_fitq2_moe_dn_m4_c7",
            .dn_r1_any => "tf_hy4_fitq2_moe_dn_r1_any",
            .dn_m4_any => "tf_hy4_fitq2_moe_dn_m4_any",
            .nax_gu_c8 => "tf_hy4_nax_fitq2_moe_gu_part_c8",
            .nax_gu_c7 => "tf_hy4_nax_fitq2_moe_gu_part_c7",
            .nax_gu_any => "tf_hy4_nax_fitq2_moe_gu_part_any",
            .nax_dn_c8 => "tf_hy4_nax_fitq2_moe_dn_part_c8",
            .nax_dn_c7 => "tf_hy4_nax_fitq2_moe_dn_part_c7",
            .nax_dn_any => "tf_hy4_nax_fitq2_moe_dn_part_any",
        };
    }
    fn baseName(v: Variant) []const u8 {
        return switch (v) {
            .gu_r1_c8 => "metal hy4 fitq2 tf_hy4_fitq2_moe_gu_r1_c8",
            .gu_m4_c8 => "metal hy4 fitq2 tf_hy4_fitq2_moe_gu_m4_c8",
            .gu_r1_c7 => "metal hy4 fitq2 tf_hy4_fitq2_moe_gu_r1_c7",
            .gu_m4_c7 => "metal hy4 fitq2 tf_hy4_fitq2_moe_gu_m4_c7",
            .gu_r1_any => "metal hy4 fitq2 tf_hy4_fitq2_moe_gu_r1_any",
            .gu_m4_any => "metal hy4 fitq2 tf_hy4_fitq2_moe_gu_m4_any",
            .dn_r1_c8 => "metal hy4 fitq2 tf_hy4_fitq2_moe_dn_r1_c8",
            .dn_m4_c8 => "metal hy4 fitq2 tf_hy4_fitq2_moe_dn_m4_c8",
            .dn_r1_c7 => "metal hy4 fitq2 tf_hy4_fitq2_moe_dn_r1_c7",
            .dn_m4_c7 => "metal hy4 fitq2 tf_hy4_fitq2_moe_dn_m4_c7",
            .dn_r1_any => "metal hy4 fitq2 tf_hy4_fitq2_moe_dn_r1_any",
            .dn_m4_any => "metal hy4 fitq2 tf_hy4_fitq2_moe_dn_m4_any",
            .nax_gu_c8 => "metal hy4 units fitq2 tf_hy4_nax_fitq2_moe_gu_part_c8",
            .nax_gu_c7 => "metal hy4 units fitq2 tf_hy4_nax_fitq2_moe_gu_part_c7",
            .nax_gu_any => "metal hy4 units fitq2 tf_hy4_nax_fitq2_moe_gu_part_any",
            .nax_dn_c8 => "metal hy4 units fitq2 tf_hy4_nax_fitq2_moe_dn_part_c8",
            .nax_dn_c7 => "metal hy4 units fitq2 tf_hy4_nax_fitq2_moe_dn_part_c7",
            .nax_dn_any => "metal hy4 units fitq2 tf_hy4_nax_fitq2_moe_dn_part_any",
        };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, fault: ?fq.Fault, wrong_code: bool) !MoeCase {
        const stage_name = if (wrong_code) (if (isNax(v)) (if (isGu(v)) "tf_hy4_nax_fitq2_moe_gu_part_c8" else "tf_hy4_nax_fitq2_moe_dn_part_c8") else (if (isGu(v)) "tf_hy4_fitq2_moe_gu_m4_c8" else "tf_hy4_fitq2_moe_dn_m4_c8")) else stageSym(v);
        const epi_name = if (isGu(v)) "tf_hy4_fitq2_moe_gu_epilogue" else "tf_hy4_fitq2_moe_dn_epilogue";
        const sp = try fq.pipeOf(device, a, null, stage_name);
        errdefer sp.deinit();
        const ep = try fq.pipeOf(device, a, fault, epi_name);
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .stage_pipe = sp, .epi_pipe = ep, .v = v, .fault = fault, .wrong_code = wrong_code };
    }
    pub fn deinit(t: *MoeCase) void {
        t.free();
        t.rig.deinit();
        t.epi_pipe.deinit();
        t.stage_pipe.deinit();
    }
    fn free(t: *MoeCase) void {
        for ([_][]f32{ t.h_x, t.plain_g, t.plain_u, t.plain_d }) |s| t.a.free(s);
        t.a.free(t.gu_si);
        t.a.free(t.dn_si);
        t.h_x = &.{};
        t.plain_g = &.{};
        t.plain_u = &.{};
        t.plain_d = &.{};
        t.gu_si = &.{};
        t.dn_si = &.{};
    }
    pub fn kernel(t: *MoeCase) g.Kernel {
        const drops: ?[]const u8 = if (t.fault) |f| f.drops else if (t.wrong_code) "c8 decoder launched on c7 weights" else null;
        t.name = h.fl.named(baseName(t.v), drops, &t.label);
        const served: []const c.Shape = if (isNax(t.v)) &nax_shapes else if (isR1(t.v)) &r1_shapes else &m4_shapes;
        return .{
            .spec = .{
                .name = t.name,
                .accum = .none,
                .depth = h.fl.noSums,
                .ops = 64,
                .mids = if (isGu(t.v)) 3 else 0,
                .out = if (isGu(t.v)) .f16 else .f32,
                .served = served,
            },
            .ctx = t,
            .vt = &vt,
            .control = if (t.fault != null or t.wrong_code) .shapes else null,
        };
    }
    pub fn bounds(t: *const MoeCase, want: []const f64, mag: []const f64, allow: []f64) !void {
        for (allow, want, mag) |*l, w, m| {
            l.* = if (isGu(t.v))
                @abs(w) * 0.04 + m * 0.015 + 0.03
            else
                @abs(w) * 0.005 + m * 0.002 + 0.002;
        }
    }
    const vt = g.hooks(MoeCase);

    fn makeMat(t: *MoeCase, slab: *std.ArrayList(u8), rng: std.Random, code: u8, n: usize, k: usize, si: []const u8) !struct { w: u64, s: u64, os: u64, unit: f32, plain: []f32 } {
        const c_opt: ?fitq2_codes.Code = if (code == 15) null else @fromBackingInt(@intCast(code));
        const unit: f32 = if (c_opt) |cd| cd.spec().unit32() else 1.0;
        const pay_len: usize = if (c_opt) |cd| (k / 16) * (n / 16) * @as(usize, cd.spec().W) * 4 else n * k;
        const pay = try t.a.alloc(u8, pay_len);
        defer t.a.free(pay);
        rng.bytes(pay);
        const s_row = try t.a.alloc(u8, n * 4);
        defer t.a.free(s_row);
        for (0..n) |i| {
            const sv: f32 = if (c_opt != null) (if (rng.boolean()) 0.08 else 0.05) else 0.002;
            std.mem.writeInt(u32, s_row[i * 4 ..][0..4], @bitCast(sv), .little);
        }
        const os = try t.a.alloc(u8, ((n + 31) / 32) * 4);
        defer t.a.free(os);
        rng.bytes(os);
        const plain = try t.a.alloc(f32, n * k);
        const scratch = try t.a.alloc(f64, n * k);
        defer t.a.free(scratch);
        fitq2_codes.decodeMatrixOriginal(c_opt, pay, s_row, si, os, n, k, 128, 128, unit, plain, scratch);
        return .{
            .w = try appendAligned(slab, t.a, pay),
            .s = try appendAligned(slab, t.a, s_row),
            .os = try appendAligned(slab, t.a, os),
            .unit = unit,
            .plain = plain,
        };
    }

    pub fn prepare(t: *MoeCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != 128 or shape.k != 128) return false;
        t.free();
        t.rig.reset();
        t.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed ^ (@as(u64, @backingInt(t.v)) * 0x2468));
        const rng = prng.random();
        const code = codeOf(t.v);
        t.gu_si = try t.a.alloc(u8, 16);
        t.dn_si = try t.a.alloc(u8, 16);
        rng.bytes(t.gu_si);
        rng.bytes(t.dn_si);
        t.h_x = try t.a.alloc(f32, shape.rows * 128);
        for (t.h_x) |*v| v.* = c.fromBf16(c.toBf16(rng.float(f32) * 2.0 - 1.0));
        if (fill == .nonfinite) {
            t.h_x[0] = h.fl.planted[0];
            if (shape.rows >= 2) t.h_x[129] = if (isGu(t.v)) h.fl.planted[1] else h.fl.planted[0];
        }
        const x_rot = try t.a.alloc(u16, shape.rows * 128);
        defer t.a.free(x_rot);
        const si_in = if (isGu(t.v)) t.gu_si else t.dn_si;
        const inv128 = 1.0 / @sqrt(128.0);
        for (0..shape.rows) |r| {
            var tmp: [128]f64 = undefined;
            for (0..128) |j| {
                var v: f64 = t.h_x[r * 128 + j];
                if (fq.signBit(si_in, j)) v = -v;
                tmp[j] = v;
            }
            fq.fwhtF64(&tmp);
            for (0..128) |j| x_rot[r * 128 + j] = toHalf(@floatCast(tmp[j] * inv128));
        }
        var slab: std.ArrayList(u8) = .empty;
        defer slab.deinit(t.a);
        var job: MoeJob = .{
            .codes_g_u_d = @as(u32, code) | (@as(u32, code) << 8) | (@as(u32, code) << 16),
            .pair_offset = 0,
            .count = @intCast(shape.rows),
        };
        if (isGu(t.v)) {
            const mg = try t.makeMat(&slab, rng, code, 128, 128, t.gu_si);
            const mu = try t.makeMat(&slab, rng, code, 128, 128, t.gu_si);
            t.plain_g = mg.plain;
            t.plain_u = mu.plain;
            job.gate_w_off = mg.w;
            job.gate_s_off = mg.s;
            job.gate_os_off = mg.os;
            job.unit_g = mg.unit;
            job.up_w_off = mu.w;
            job.up_s_off = mu.s;
            job.up_os_off = mu.os;
            job.unit_u = mu.unit;
        } else {
            const md = try t.makeMat(&slab, rng, code, 128, 128, t.dn_si);
            t.plain_d = md.plain;
            job.down_w_off = md.w;
            job.down_s_off = md.s;
            job.down_os_off = md.os;
            job.unit_d = md.unit;
        }
        const pairs = try t.a.alloc(u32, shape.rows);
        defer t.a.free(pairs);
        for (pairs, 0..) |*p, r| p.* = (@as(u32, @intCast(r)) << 16) | @as(u32, @intCast(r));
        t.slab_ref = try t.rig.input(slab.items);
        t.x_ref = try t.rig.input(std.mem.sliceAsBytes(x_rot));
        const nj: usize = if (isR1(t.v)) shape.rows else 1;
        const jobs = try t.a.alloc(MoeJob, nj);
        defer t.a.free(jobs);
        for (jobs, 0..) |*jb, r| {
            jb.* = job;
            if (isR1(t.v)) {
                jb.pair_offset = @intCast(r);
                jb.count = 1;
            }
        }
        t.jobs_ref = try t.rig.input(std.mem.sliceAsBytes(jobs));
        t.pairs_ref = try t.rig.input(std.mem.sliceAsBytes(pairs));
        t.si_ref = try t.rig.input(t.dn_si);
        t.part_ref = try t.rig.scratch(shape.rows * 128 * (if (isGu(t.v)) @as(usize, 8) else 4));
        t.out_ref = try t.rig.output(shape.rows * 128 * (if (isGu(t.v)) @as(usize, 2) else 4));
        return true;
    }

    pub fn run(t: *MoeCase) !void {
        const nj: u32 = if (isR1(t.v)) @intCast(t.shape.rows) else 1;
        const args: MoeArgs = .{ .num_jobs = nj, .width = 128, .inner = 128, .topk = 1, .limit = t.limit_v };
        const p = t.rig.begin();
        p.e.setPipeline(t.stage_pipe);
        p.e.setBuffer(t.x_ref.buf, t.x_ref.off, 0);
        p.e.setBuffer(t.jobs_ref.buf, t.jobs_ref.off, 1);
        p.e.setBuffer(t.pairs_ref.buf, t.pairs_ref.off, 2);
        p.e.setBuffer(t.part_ref.buf, t.part_ref.off, 3);
        p.e.setValue(args, 4);
        for (8..16) |slot| p.e.setBuffer(t.slab_ref.buf, t.slab_ref.off, slot);
        const gx: usize = if (isNax(t.v)) 2 else 4;
        const th: usize = if (isNax(t.v)) 128 else 256;
        p.e.dispatchGroups(mtl.Size.of(gx, nj, if (isGu(t.v)) 2 else 1), mtl.Size.of(th, 1, 1));
        p.e.barrier();
        p.e.setPipeline(t.epi_pipe);
        p.e.setBuffer(t.part_ref.buf, t.part_ref.off, 0);
        p.e.setBuffer(t.jobs_ref.buf, t.jobs_ref.off, 1);
        p.e.setBuffer(t.pairs_ref.buf, t.pairs_ref.off, 2);
        p.e.setBuffer(t.out_ref.buf, t.out_ref.off, 3);
        if (isGu(t.v)) {
            p.e.setBuffer(t.si_ref.buf, t.si_ref.off, 4);
            p.e.setValue(args, 5);
        } else {
            p.e.setValue(args, 4);
        }
        for (8..16) |slot| p.e.setBuffer(t.slab_ref.buf, t.slab_ref.off, slot);
        p.e.dispatchGroups(mtl.Size.of(1, nj, 1), mtl.Size.of(128, 1, 1));
        try t.rig.finish(p);
    }

    pub fn count(t: *const MoeCase) usize {
        return t.shape.rows * 128;
    }

    pub fn reference(t: *MoeCase, want: []f64, mag: []f64) !void {
        const inv128 = 1.0 / @sqrt(128.0);
        for (0..t.shape.rows) |r| {
            if (!isGu(t.v)) {
                for (0..128) |j| {
                    var s: f64 = 0;
                    var a: f64 = 0;
                    for (0..128) |i| {
                        const pr = @as(f64, t.h_x[r * 128 + i]) * @as(f64, t.plain_d[j * 128 + i]);
                        s += pr;
                        a += @abs(pr);
                    }
                    want[r * 128 + j] = s;
                    mag[r * 128 + j] = a;
                }
                continue;
            }
            var act: [128]f64 = undefined;
            var abs_s: f64 = 0;
            for (0..128) |j| {
                var sg: f64 = 0;
                var su: f64 = 0;
                for (0..128) |i| {
                    const xv: f64 = t.h_x[r * 128 + i];
                    sg += xv * @as(f64, t.plain_g[j * 128 + i]);
                    su += xv * @as(f64, t.plain_u[j * 128 + i]);
                }
                const lim: f64 = t.limit_v;
                const gv = if (std.math.isNan(sg)) sg else @min(sg, lim);
                const uv = if (std.math.isNan(su)) su else std.math.clamp(su, -lim, lim);
                const v = (gv / (1.0 + @exp(-gv))) * uv;
                act[j] = if (fq.signBit(t.dn_si, j)) -v else v;
                abs_s += @abs(v);
            }
            fq.fwhtF64(&act);
            for (0..128) |j| {
                want[r * 128 + j] = act[j] * inv128;
                mag[r * 128 + j] = abs_s * inv128;
            }
        }
    }
};

pub fn collect(list: *h.fl.List(MoeCase), a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    const all = std.enums.values(Variant);
    for (all) |v| {
        const nm = MoeCase.baseName(v);
        if (!h.fl.wanted(only, nm)) continue;
        if (MoeCase.isNax(v) and !@import("metal_support.zig").tensor(device.tensorUnits(), nm)) continue;
        try list.add(a, kernels, try MoeCase.init(a, device, queue, v, null, false));
        if (v == .gu_m4_c8) try list.add(a, kernels, try MoeCase.init(a, device, queue, v, fq.f_swiglu, false));
        if (v == .gu_m4_c7) try list.add(a, kernels, try MoeCase.init(a, device, queue, v, null, true));
        if (v == .dn_m4_c8) try list.add(a, kernels, try MoeCase.init(a, device, queue, v, fq.f_dn_sign, false));
        if (v == .dn_m4_c7) try list.add(a, kernels, try MoeCase.init(a, device, queue, v, null, true));
        if (v == .nax_gu_c7) try list.add(a, kernels, try MoeCase.init(a, device, queue, v, null, true));
        if (v == .nax_dn_c7) try list.add(a, kernels, try MoeCase.init(a, device, queue, v, null, true));
    }
}
