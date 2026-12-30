//! Hy4-flash FITQ 2.0 Metal routed expert contract (`fitq2_experts*.metal`) + planted controls.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const h = @import("metal_hy4.zig");
const moe = @import("metal_hy4_fitq2_moe.zig");

const c = contract.spec;
const g = contract.gates;

pub const MoeJob = extern struct {
    pair_offset: u32 = 0,
    count: u32 = 0,
    slabs_g_u_d: u32 = 0,
    codes_g_u_d: u32 = 0,
    unit_g: f32 = 1.0,
    unit_u: f32 = 1.0,
    unit_d: f32 = 1.0,
    rot_in_out: u32 = 128 | (128 << 16),
    gate_w_off: u64 = 0,
    gate_s_off: u64 = 0,
    gate_os_off: u64 = 0,
    up_w_off: u64 = 0,
    up_s_off: u64 = 0,
    up_os_off: u64 = 0,
    down_w_off: u64 = 0,
    down_s_off: u64 = 0,
    down_os_off: u64 = 0,
};

comptime {
    if (@sizeOf(MoeJob) != 104) @compileError("Hy4Fitq2MoeJob ABI size mismatch");
}

const RotArgs = extern struct { rows: u32, k: u32, rot_in: u32, x_stride: u32 };
const PackArgs = extern struct { rows: u32, topk: u32, experts: u32, max_active: u32 };

pub const Fault = struct { token: []const u8, drops: []const u8, gate: g.Gate, edit: h.fl.Edit };

pub const f_rot: Fault = .{
    .token = "bad-rot",
    .drops = "input sign flip omitted",
    .gate = .shapes,
    .edit = .{ .kernel = "tf_hy4_fitq2_rot_in_bf16", .from = "fq2_neg(float(x[x_off + tid]), fq2_sign(sign_in, col + tid))", .to = "float(x[x_off + tid])" },
};
pub const f_pack: Fault = .{
    .token = "bad-pack",
    .drops = "trailing inactive jobs not zeroed",
    .gate = .shapes,
    .edit = .{ .kernel = "tf_hy4_fitq2_moe_pack", .from = "for (uint j = tot_a + t; j < a.max_active; j += 256u) out_jobs[j].count = 0u;", .to = "if (false) out_jobs[t].count = 0u;" },
};
pub const f_swiglu: Fault = .{
    .token = "bad-swiglu",
    .drops = "SwiGLU clamp omitted",
    .gate = .shapes,
    .edit = .{ .kernel = "hy4_fq2_swiglu", .from = "if (limit > 0.0f)", .to = "if (false && limit > 0.0f)" },
};
pub const f_dn_sign: Fault = .{
    .token = "bad-dn-sign",
    .drops = "down out_signs flip omitted",
    .gate = .shapes,
    .edit = .{ .kernel = "tf_hy4_fitq2_moe_dn_epilogue", .from = "vd = fq2_neg(fq2_fwht128(vd, sm, tid) * inv_r, sgn_do);", .to = "vd = fq2_fwht128(vd, sm, tid) * inv_r;" },
};

const all_faults = [_]Fault{ f_rot, f_pack, f_swiglu, f_dn_sign };

pub fn sourceOf(a: std.mem.Allocator, fault: ?Fault) ![]u8 {
    return h.fl.edited(a, sources.hy4_flash_fitq2, if (fault) |f| f.edit else null);
}

pub fn pipeOf(device: mtl.Device, a: std.mem.Allocator, fault: ?Fault, fun: []const u8) !mtl.Pipeline {
    const text = try sourceOf(a, fault);
    defer a.free(text);
    const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, fun, false);
}

pub fn fwhtF64(buf: []f64) void {
    var h_step: usize = 1;
    while (h_step < buf.len) : (h_step <<= 1) {
        var i: usize = 0;
        while (i < buf.len) : (i += 2 * h_step) {
            for (0..h_step) |j| {
                const a = buf[i + j];
                const b = buf[i + j + h_step];
                buf[i + j] = a + b;
                buf[i + j + h_step] = a - b;
            }
        }
    }
}

pub fn signBit(bytes: []const u8, idx: usize) bool {
    return ((bytes[idx >> 3] >> @intCast(idx & 7)) & 1) != 0;
}

fn depthK(s: c.Shape) usize {
    return s.k + 32;
}

const rot_shapes = [_]c.Shape{ .{ .rows = 2, .n = 256, .k = 128 }, .{ .rows = 3, .n = 512, .k = 256 } };

const RotInCase = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    fault: ?Fault,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    sign: []u8 = &.{},
    in: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    const base = "metal hy4 fitq2 tf_hy4_fitq2_rot_in_bf16";
    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, fault: ?Fault) !RotInCase {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try pipeOf(device, a, fault, "tf_hy4_fitq2_rot_in_bf16"), .fault = fault };
    }
    pub fn deinit(t: *RotInCase) void {
        t.free();
        t.rig.deinit();
        t.pipe.deinit();
    }
    fn free(t: *RotInCase) void {
        t.a.free(t.x);
        t.a.free(t.sign);
        t.x = &.{};
        t.sign = &.{};
    }
    pub fn kernel(t: *RotInCase) g.Kernel {
        t.name = h.fl.named(base, if (t.fault) |f| f.drops else null, &t.label);
        return .{
            .spec = .{ .name = t.name, .accum = .none, .depth = depthK, .ops = 16, .out = .f16, .served = &rot_shapes },
            .ctx = t,
            .vt = &vt,
            .control = if (t.fault) |f| f.gate else null,
        };
    }
    const vt = g.hooks(RotInCase);
    pub fn prepare(t: *RotInCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or (shape.n % shape.k) != 0) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed ^ 0xf201);
        const rng = prng.random();
        t.x = try t.a.alloc(u16, shape.rows * shape.n);
        t.sign = try t.a.alloc(u8, ((shape.n + 31) / 32) * 4);
        for (t.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        rng.bytes(t.sign);
        if (fill == .nonfinite) {
            t.x[0] = c.toBf16(h.fl.planted[0]);
            if (shape.rows >= 2) t.x[shape.n + 1] = c.toBf16(h.fl.planted[1]);
        }
        t.in[0] = try t.rig.input(std.mem.sliceAsBytes(t.x));
        t.in[1] = try t.rig.input(t.sign);
        t.out = try t.rig.output(shape.rows * shape.n * 2);
        return true;
    }
    pub fn run(t: *RotInCase) !void {
        const p = t.rig.begin();
        p.e.setPipeline(t.pipe);
        p.e.setBuffer(t.in[0].buf, t.in[0].off, 0);
        p.e.setBuffer(t.in[1].buf, t.in[1].off, 1);
        p.e.setBuffer(t.out.buf, t.out.off, 2);
        p.e.setValue(RotArgs{ .rows = @intCast(t.shape.rows), .k = @intCast(t.shape.n), .rot_in = @intCast(t.shape.k), .x_stride = @intCast(t.shape.n) }, 3);
        p.e.dispatchGroups(mtl.Size.of(t.shape.n / t.shape.k, t.shape.rows, 1), mtl.Size.of(128, 1, 1));
        try t.rig.finish(p);
    }
    pub fn count(t: *RotInCase) usize {
        return t.shape.rows * t.shape.n;
    }
    pub fn reference(t: *RotInCase, want: []f64, mag: []f64) !void {
        const blk_sz = t.shape.k;
        const inv_r = 1.0 / @sqrt(@as(f64, @floatFromInt(blk_sz)));
        const tmp = try t.a.alloc(f64, blk_sz);
        defer t.a.free(tmp);
        for (0..t.shape.rows) |r| {
            var b0: usize = 0;
            while (b0 < t.shape.n) : (b0 += blk_sz) {
                var abs_s: f64 = 0;
                for (0..blk_sz) |j| {
                    var v = c.fromBf16(t.x[r * t.shape.n + b0 + j]);
                    if (signBit(t.sign, b0 + j)) v = -v;
                    tmp[j] = v;
                    abs_s += @abs(v);
                }
                fwhtF64(tmp);
                for (0..blk_sz) |j| {
                    want[r * t.shape.n + b0 + j] = tmp[j] * inv_r;
                    mag[r * t.shape.n + b0 + j] = abs_s * inv_r;
                }
            }
        }
    }
};

const pack_shapes = [_]c.Shape{ .{ .rows = 2, .n = 8, .k = 16 }, .{ .rows = 6, .n = 16, .k = 32 } };

const PackCase = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    fault: ?Fault,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    experts: u32 = 300,
    in: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    want: std.ArrayList(u8) = .empty,

    const base = "metal hy4 fitq2 tf_hy4_fitq2_moe_pack";
    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, fault: ?Fault) !PackCase {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try pipeOf(device, a, fault, "tf_hy4_fitq2_moe_pack"), .fault = fault };
    }
    pub fn deinit(t: *PackCase) void {
        t.want.deinit(t.a);
        t.rig.deinit();
        t.pipe.deinit();
    }
    pub fn kernel(t: *PackCase) g.Kernel {
        t.name = h.fl.named(base, if (t.fault) |f| f.drops else null, &t.label);
        return .{
            .spec = .{
                .name = t.name,
                .accum = .none,
                .depth = h.fl.noSums,
                .out = .raw,
                .replaces = "host exact reference",
                .nan = .{ .stated = "exact packed Hy4Fitq2MoeJob and pair list" },
                .served = &pack_shapes,
            },
            .ctx = t,
            .vt = &vt,
            .control = if (t.fault) |f| f.gate else null,
        };
    }
    const vt = g.hooks(PackCase);
    pub fn prepare(t: *PackCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        t.rig.reset();
        t.shape = shape;
        _ = seed;
        const total = shape.rows * shape.n;
        const max_act = shape.k;
        const picks = try t.a.alloc(u32, total);
        defer t.a.free(picks);
        for (picks, 0..) |*p, i| p.* = if ((i % 5) == 0) 270 else @intCast((i * 7) % 10);
        const pinned = try t.a.alloc(MoeJob, t.experts);
        defer t.a.free(pinned);
        for (pinned, 0..) |*d, e| d.* = .{ .gate_w_off = 0x1000 + e * 64, .codes_g_u_d = @intCast(e & 0xff) };
        const jobs_bytes = max_act * @sizeOf(MoeJob);
        const pairs_bytes = total * 4;
        try t.want.resize(t.a, jobs_bytes + pairs_bytes);
        @memset(t.want.items, 0xaa);
        const w_jobs = std.mem.bytesAsSlice(MoeJob, t.want.items[0..jobs_bytes]);
        const w_pairs = std.mem.bytesAsSlice(u32, t.want.items[jobs_bytes..][0..pairs_bytes]);
        var ji: usize = 0;
        var po: usize = 0;
        for (0..t.experts) |e| {
            var cnt: usize = 0;
            for (picks, 0..) |pk, p| {
                if (pk == e) {
                    w_pairs[po + cnt] = (@as(u32, @intCast(p / shape.n)) << 16) | @as(u32, @intCast(p & 0xffff));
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
        for (ji..max_act) |j| w_jobs[j].count = 0;
        t.in[0] = try t.rig.input(std.mem.sliceAsBytes(picks));
        t.in[1] = try t.rig.input(std.mem.sliceAsBytes(pinned));
        t.out = try t.rig.output(jobs_bytes + pairs_bytes);
        return true;
    }
    pub fn run(t: *PackCase) !void {
        const jobs_bytes = t.shape.k * @sizeOf(MoeJob);
        @memset(t.rig.bytes(t.out, t.want.items.len), 0xaa);
        const p = t.rig.begin();
        p.e.setPipeline(t.pipe);
        p.e.setBuffer(t.in[0].buf, t.in[0].off, 0);
        p.e.setBuffer(t.in[1].buf, t.in[1].off, 1);
        p.e.setBuffer(t.out.buf, t.out.off, 2);
        p.e.setBuffer(t.out.buf, t.out.off + jobs_bytes, 3);
        p.e.setValue(PackArgs{ .rows = @intCast(t.shape.rows), .topk = @intCast(t.shape.n), .experts = t.experts, .max_active = @intCast(t.shape.k) }, 4);
        p.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        try t.rig.finish(p);
    }
    pub fn count(t: *PackCase) usize {
        return t.want.items.len;
    }
    pub fn reference(_: *PackCase, _: []f64, _: []f64) !void {}
    pub fn replaced(t: *PackCase) ![]const u8 {
        return t.want.items;
    }
    pub fn check(t: *PackCase, _: g.Gate) !?[]const u8 {
        const got = t.rig.bytes(t.out, t.want.items.len);
        if (!std.mem.eql(u8, got, t.want.items)) return "tf_hy4_fitq2_moe_pack output differs from host reference";
        if (!try t.rig.intact()) return "tf_hy4_fitq2_moe_pack overwrote guard region";
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    rots: h.fl.List(RotInCase) = .{},
    packs: h.fl.List(PackCase) = .{},
    moes: h.fl.List(moe.MoeCase) = .{},

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        if (h.fl.wanted(only, RotInCase.base)) {
            try s.rots.add(s.a, s.kernels, try RotInCase.init(s.a, s.device, s.queue, null));
            try s.rots.add(s.a, s.kernels, try RotInCase.init(s.a, s.device, s.queue, f_rot));
        }
        if (h.fl.wanted(only, PackCase.base)) {
            try s.packs.add(s.a, s.kernels, try PackCase.init(s.a, s.device, s.queue, null));
            try s.packs.add(s.a, s.kernels, try PackCase.init(s.a, s.device, s.queue, f_pack));
        }
        try moe.collect(&s.moes, s.a, s.device, s.queue, s.kernels, only);
    }

    pub fn deinit(s: *Suite) void {
        s.moes.deinit(s.a);
        s.packs.deinit(s.a);
        s.rots.deinit(s.a);
    }
};

fn faultIn(name: []const u8) ?Fault {
    for (all_faults) |f| if (std.mem.indexOf(u8, name, f.token) != null) return f;
    return null;
}

/// Gate 5's texts for `hy4 fitq2 ` and `hy4 units fitq2 ` launches; null for any other name.
pub fn limitsText(a: std.mem.Allocator, _: mtl.Device, name: []const u8) !?h.fl.Texts {
    const portable = std.mem.startsWith(u8, name, "hy4 fitq2 ");
    const units = std.mem.startsWith(u8, name, "hy4 units fitq2 ");
    if (!portable and !units) return null;
    const text = try sourceOf(a, faultIn(name));
    return .{ .here = text, .pre_m5 = if (portable) text else "" };
}
