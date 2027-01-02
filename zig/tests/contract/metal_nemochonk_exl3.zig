//! Five-gate Metal contract suite for NemoChonk EXL3 (6/4/3 mcg dense, 4/3 mcg + 3.5/2.5 mul1 MoE) kernels.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const nc_lib = @import("nemochonk_metallib");
const exl3_src = @import("nemochonk_exl3_sources");
const rig_ = @import("rig.zig");
const ref = @import("metal_nemochonk_exl3_ref.zig");
const moe = @import("metal_nemochonk_exl3_moe.zig");

const c = contract.spec;
const g = contract.gates;

const base = "nemochonk exl3 ";
const sums_why = "fp32 Hadamard and MMA sums reject fp16 overflow under stress inputs";
const deq_why = "exact packed integer trellis codebook unpack with zero reductions";
const deq_nan = "packed integer trellis states only: every decoded fp16 codebook value is finite";

const Kind = enum { rot_in, rot_out, relu2_rot, deq_f16, dense, pruned_moe };
const Control = enum { none, flip_suh, bad_mcg, bad_mul1, drop_active_i };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    bits: u8 = 4,
    splits: u32 = 1,
    nax: bool = false,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = base ++ "rot_in", .kind = .rot_in },
    .{ .name = base ++ "rot_out", .kind = .rot_out, .splits = 4 },
    .{ .name = base ++ "rot_out_relu2_rot_in", .kind = .relu2_rot, .splits = 4 },
    .{ .name = base ++ "nax k6_deq_f16", .kind = .deq_f16, .bits = 6, .nax = true },
    .{ .name = base ++ "nax k4_deq_f16", .kind = .deq_f16, .bits = 4, .nax = true },
    .{ .name = base ++ "nax k3_deq_f16", .kind = .deq_f16, .bits = 3, .nax = true },
    .{ .name = base ++ "nax dense k6", .kind = .dense, .bits = 6, .nax = true },
    .{ .name = base ++ "nax dense k4", .kind = .dense, .bits = 4, .nax = true },
    .{ .name = base ++ "nax dense k3", .kind = .dense, .bits = 3, .nax = true },
    .{ .name = base ++ "nax pruned_moe k4", .kind = .pruned_moe, .bits = 4, .nax = true },
    .{ .name = base ++ "nax pruned_moe k3p5", .kind = .pruned_moe, .bits = 35, .nax = true },
    .{ .name = base ++ "nax pruned_moe k3", .kind = .pruned_moe, .bits = 3, .nax = true },
    .{ .name = base ++ "nax pruned_moe k2p5", .kind = .pruned_moe, .bits = 25, .nax = true },
    .{ .name = base ++ "control: rot_in flips suh sign", .kind = .rot_in, .ctl = .flip_suh },
    .{ .name = base ++ "nax control: k4_deq_f16 corrupts mcg", .kind = .deq_f16, .bits = 4, .nax = true, .ctl = .bad_mcg },
    .{ .name = base ++ "nax control: pruned_moe k3p5 corrupts mul1", .kind = .pruned_moe, .bits = 35, .nax = true, .ctl = .bad_mul1 },
    .{ .name = base ++ "nax control: moe ignores active_i mask", .kind = .pruned_moe, .bits = 4, .nax = true, .ctl = .drop_active_i },
};

const served_rot = [_]c.Shape{
    .{ .rows = 4, .n = 768, .k = 768 },
    .{ .rows = 1, .n = 3072, .k = 3072 },
    .{ .rows = 17, .n = 12288, .k = 12288 },
};
const served_deq = [_]c.Shape{
    .{ .rows = 1, .n = 768, .k = 3072 },
    .{ .rows = 1, .n = 3072, .k = 3072 },
    .{ .rows = 1, .n = 12288, .k = 3072 },
};
const served_dense = [_]c.Shape{
    .{ .rows = 1, .n = 768, .k = 3072 },
    .{ .rows = 4, .n = 3072, .k = 3072 },
    .{ .rows = 32, .n = 12288, .k = 3072 },
    .{ .rows = 33, .n = 768, .k = 3072 },
    .{ .rows = 64, .n = 3072, .k = 3072 },
};
const served_moe = [_]c.Shape{
    .{ .rows = 1, .n = 768, .k = 768 },
    .{ .rows = 2, .n = 768, .k = 768 },
    .{ .rows = 16, .n = 768, .k = 768 },
    .{ .rows = 33, .n = 768, .k = 768 },
    .{ .rows = 65, .n = 768, .k = 768 },
};

fn depthOf(sh: c.Shape) usize {
    return @max(@max(sh.k, sh.n), 128);
}

fn compileControl(a: std.mem.Allocator, device: mtl.Device, unit: exl3_src.Unit, nax: bool, fn_name: [:0]const u8, from: []const u8, to: []const u8) !mtl.Pipeline {
    const raw = try exl3_src.standalone(a, unit, sources.nax);
    defer a.free(raw);
    if (std.mem.indexOf(u8, raw, from) == null) return error.ControlNotPlanted;
    const edited = try std.mem.replaceOwned(u8, a, raw, from, to);
    defer a.free(edited);
    var opts = mtl.CompileOptions.mlx();
    opts.language = if (nax) mtl.types.languageVersion(4, 0) else mtl.types.languageVersion(3, 2);
    const lib = try mtl.Library.fromSource(device, edited, opts);
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, fn_name, false);
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    p_rot_in: mtl.Pipeline,
    p_rot_out: ?mtl.Pipeline = null,
    p_relu2: ?mtl.Pipeline = null,
    p_deq: ?mtl.Pipeline = null,
    p_small: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    p_small_sk4: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    p_prefill: ?mtl.Pipeline = null,
    p_bucket: ?mtl.Pipeline = null,
    p_gather: ?mtl.Pipeline = null,
    p_w1_act: [4]?mtl.Pipeline = .{ null, null, null, null },
    p_w1_p128: ?mtl.Pipeline = null,
    p_w2_dec: [4]?mtl.Pipeline = .{ null, null, null, null },
    p_w2_p128: ?mtl.Pipeline = null,
    p_w2_out: ?mtl.Pipeline = null,
    p_combine: ?mtl.Pipeline = null,

    shape: c.Shape = undefined,
    h_bf_x: []u16 = &.{},
    h_f32: []f32 = &.{},
    h_suh: []f16 = &.{},
    h_svh: []f16 = &.{},
    h_suh2: []f16 = &.{},
    h_w_f16: []f16 = &.{},
    h_tids: []u32 = &.{},
    h_tw: []f32 = &.{},
    h_norm_w: []u16 = &.{},
    h_experts: []ref.ExpertHost = &.{},
    max_pad: u32 = 384,

    r_in0: rig_.Ref = undefined,
    r_suh: rig_.Ref = undefined,
    r_svh: rig_.Ref = undefined,
    r_suh2: rig_.Ref = undefined,
    r_tr: rig_.Ref = undefined,
    r_tids: rig_.Ref = undefined,
    r_tw: rig_.Ref = undefined,
    r_norm: rig_.Ref = undefined,
    r_tbl: rig_.Ref = undefined,
    r_slab: rig_.Ref = undefined,
    r_s0: rig_.Ref = undefined,
    r_s1: rig_.Ref = undefined,
    r_s2: rig_.Ref = undefined,
    r_s3: rig_.Ref = undefined,
    r_s4: rig_.Ref = undefined,
    r_s5: rig_.Ref = undefined,
    r_s6: rig_.Ref = undefined,
    r_s7: rig_.Ref = undefined,
    r_s8: rig_.Ref = undefined,
    r_out: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library, v: Variant) !Probe {
        var p = Probe{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .p_rot_in = if (v.ctl == .flip_suh)
                try compileControl(a, device, .dense, false, "nc_exl3_rot_in", "* float(suh[k]);", "* (-float(suh[k]));")
            else
                try mtl.Pipeline.init(device, lib, "nc_exl3_rot_in", false),
        };
        errdefer p.deinit();
        switch (v.kind) {
            .rot_in => {},
            .rot_out => p.p_rot_out = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_out", false),
            .relu2_rot => p.p_relu2 = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_out_relu2_rot_in", false),
            .deq_f16 => {
                var nb: [48]u8 = undefined;
                const fn_n = try ref.fmtZ(&nb, "nc_exl3_k{d}_deq_f16", .{v.bits});
                p.p_deq = if (v.ctl == .bad_mcg)
                    try compileControl(a, device, .dense, true, fn_n, "0xCBAC1FEDu", "0xCBAC1FEFu")
                else
                    try mtl.Pipeline.init(device, lib, fn_n, false);
            },
            .dense => {
                p.p_rot_out = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_out", false);
                var db: [48]u8 = undefined;
                p.p_deq = try mtl.Pipeline.init(device, lib, try ref.fmtZ(&db, "nc_exl3_k{d}_deq_f16", .{v.bits}), false);
                p.p_prefill = try mtl.Pipeline.init(device, lib, "nc_exl3_fp16_gemm_out", false);
                const ms = [_][]const u8{ "1", "2", "4", "8", "16", "32" };
                for (ms, 0..) |m, i| {
                    var nb: [48]u8 = undefined;
                    const nm = try ref.fmtZ(&nb, "nc_exl3_k{d}_m{s}", .{ v.bits, m });
                    p.p_small[i] = try mtl.Pipeline.init(device, lib, nm, false);
                    const sk = try ref.fmtZ(&nb, "nc_exl3_k{d}_sk4_m{s}", .{ v.bits, m });
                    p.p_small_sk4[i] = try mtl.Pipeline.init(device, lib, sk, false);
                }
            },
            .pruned_moe => {
                p.p_bucket = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_bucket", false);
                p.p_gather = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_gather_x", false);
                p.p_w2_out = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_w2_out", false);
                p.p_combine = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_combine_norm_bf16", false);
                const pref = ref.moePrefix(v.bits);
                const ms = [_][]const u8{ "1", "8", "16", "32" };
                for (ms, 0..) |m, i| {
                    var nb: [48]u8 = undefined;
                    const n1 = try ref.fmtZ(&nb, "{s}w1_act_m{s}", .{ pref, m });
                    p.p_w1_act[i] = if (v.ctl == .drop_active_i)
                        try compileControl(a, device, .moe_dec, true, n1, "if (col < active_i)", "if (true)")
                    else if (v.ctl == .bad_mul1)
                        try compileControl(a, device, .moe_dec, true, n1, "0x83DCD12Du", "0x83DCD12Fu")
                    else
                        try mtl.Pipeline.init(device, lib, n1, false);
                    const n2 = try ref.fmtZ(&nb, "{s}w2_m{s}", .{ pref, m });
                    p.p_w2_dec[i] = try mtl.Pipeline.init(device, lib, n2, false);
                }
                var pb: [48]u8 = undefined;
                const np1 = try ref.fmtZ(&pb, "{s}w1_p128_act", .{pref});
                p.p_w1_p128 = if (v.ctl == .drop_active_i)
                    try compileControl(a, device, .moe_prefill, true, np1, "if (col < active_i)", "if (true)")
                else if (v.ctl == .bad_mul1)
                    try compileControl(a, device, .moe_prefill, true, np1, "0x83DCD12Du", "0x83DCD12Fu")
                else
                    try mtl.Pipeline.init(device, lib, np1, false);
                const np2 = try ref.fmtZ(&pb, "{s}w2_p128_out", .{pref});
                p.p_w2_p128 = try mtl.Pipeline.init(device, lib, np2, false);
            },
        }
        return p;
    }

    fn deinit(p: *Probe) void {
        p.drop();
        p.p_rot_in.deinit();
        inline for (.{ "p_rot_out", "p_relu2", "p_deq", "p_prefill", "p_bucket", "p_gather", "p_w1_p128", "p_w2_p128", "p_w2_out", "p_combine" }) |f| {
            if (@field(p, f)) |pl| pl.deinit();
        }
        for (p.p_small) |o| if (o) |pl| pl.deinit();
        for (p.p_small_sk4) |o| if (o) |pl| pl.deinit();
        for (p.p_w1_act) |o| if (o) |pl| pl.deinit();
        for (p.p_w2_dec) |o| if (o) |pl| pl.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Probe) void {
        p.a.free(p.h_bf_x);
        p.a.free(p.h_f32);
        p.a.free(p.h_suh);
        p.a.free(p.h_svh);
        p.a.free(p.h_suh2);
        p.a.free(p.h_w_f16);
        p.a.free(p.h_tids);
        p.a.free(p.h_tw);
        p.a.free(p.h_norm_w);
        for (p.h_experts) |ex| {
            p.a.free(ex.w1_f16);
            p.a.free(ex.w2_f16);
            p.a.free(ex.w1_svh);
            p.a.free(ex.w2_suh);
            p.a.free(ex.w2_svh);
        }
        p.a.free(p.h_experts);
        p.h_bf_x = &.{};
        p.h_f32 = &.{};
        p.h_suh = &.{};
        p.h_svh = &.{};
        p.h_suh2 = &.{};
        p.h_w_f16 = &.{};
        p.h_tids = &.{};
        p.h_tw = &.{};
        p.h_norm_w = &.{};
        p.h_experts = &.{};
        p.rig.reset();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 128 or shape.k < 128 or shape.n % 128 != 0 or shape.k % 128 != 0) return false;
        if (shape.rows > 65 or shape.n > 12288 or shape.k > 12288) return false;
        if ((p.v.kind == .rot_in or p.v.kind == .rot_out or p.v.kind == .relu2_rot) and shape.n != shape.k) return false;
        if (p.v.kind == .pruned_moe and (shape.n != shape.k or shape.k > 1024)) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const N = shape.n;
        const K = shape.k;

        switch (p.v.kind) {
            .rot_in => {
                p.h_bf_x = try p.a.alloc(u16, rows * K);
                p.h_suh = try p.a.alloc(f16, K);
                if (fill == .stress) {
                    @memset(p.h_bf_x, c.toBf16(1024.0));
                    @memset(p.h_suh, @as(f16, 1.0));
                } else {
                    for (p.h_bf_x) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
                    for (p.h_suh) |*s| s.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
                    if (fill == .nonfinite) {
                        p.h_bf_x[0] = 0x7fc0;
                        p.h_bf_x[K - 1] = 0x7f80;
                    }
                }
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_x));
                p.r_suh = try p.rig.input(std.mem.sliceAsBytes(p.h_suh));
                p.r_out = try p.rig.output(rows * K * 2);
            },
            .rot_out, .relu2_rot => {
                const sp: usize = p.v.splits;
                p.h_f32 = try p.a.alloc(f32, sp * rows * N);
                p.h_svh = try p.a.alloc(f16, N);
                if (p.v.kind == .relu2_rot) p.h_suh2 = try p.a.alloc(f16, N);
                if (fill == .stress) {
                    @memset(p.h_f32, 512.0);
                    @memset(p.h_svh, @as(f16, 0.0078125));
                    if (p.v.kind == .relu2_rot) @memset(p.h_suh2, @as(f16, 0.0625));
                } else {
                    for (p.h_f32) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
                    for (p.h_svh) |*s| s.* = @floatCast(0.5 + rng.float(f32));
                    if (p.v.kind == .relu2_rot) for (p.h_suh2) |*s| {
                        s.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
                    };
                    if (fill == .nonfinite) {
                        p.h_f32[0] = std.math.nan(f32);
                        p.h_f32[N - 1] = std.math.inf(f32);
                    }
                }
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32));
                p.r_svh = try p.rig.input(std.mem.sliceAsBytes(p.h_svh));
                if (p.v.kind == .relu2_rot) p.r_suh2 = try p.rig.input(std.mem.sliceAsBytes(p.h_suh2));
                p.r_out = try p.rig.output(rows * N * 2);
            },
            .deq_f16 => {
                const tile_b: usize = ref.tileBytes(p.v.bits);
                const raw = try p.a.alignedAlloc(u8, .@"2", (K / 16) * (N / 16) * tile_b);
                defer p.a.free(raw);
                rng.bytes(raw);
                p.h_w_f16 = try ref.unpackTransposedF16(p.a, p.v.bits, raw, N, K);
                const rep = try ref.pairRepack(p.a, raw, K, N, tile_b);
                defer p.a.free(rep);
                p.r_tr = try p.rig.input(rep);
                p.r_out = try p.rig.output(N * K * 2);
            },
            .dense => {
                const tile_b: usize = ref.tileBytes(p.v.bits);
                const raw = try p.a.alignedAlloc(u8, .@"2", (K / 16) * (N / 16) * tile_b);
                defer p.a.free(raw);
                rng.bytes(raw);
                p.h_w_f16 = try ref.unpackTransposedF16(p.a, p.v.bits, raw, N, K);
                const rep = try ref.pairRepack(p.a, raw, K, N, tile_b);
                defer p.a.free(rep);
                p.h_bf_x = try p.a.alloc(u16, rows * K);
                p.h_suh = try p.a.alloc(f16, K);
                p.h_svh = try p.a.alloc(f16, N);
                if (fill == .stress) {
                    @memset(p.h_bf_x, c.toBf16(128.0));
                    @memset(p.h_suh, @as(f16, 1.0));
                    @memset(p.h_svh, @as(f16, 0.0625));
                } else {
                    for (p.h_bf_x) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
                    for (p.h_suh) |*s| s.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
                    for (p.h_svh) |*s| s.* = @floatCast(0.5 + rng.float(f32));
                    if (fill == .nonfinite) {
                        p.h_bf_x[0] = 0x7fc0;
                        if (rows > 1) p.h_bf_x[K + 1] = 0x7f80;
                    }
                }
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_x));
                p.r_suh = try p.rig.input(std.mem.sliceAsBytes(p.h_suh));
                p.r_svh = try p.rig.input(std.mem.sliceAsBytes(p.h_svh));
                p.r_tr = try p.rig.input(rep);
                p.r_s0 = try p.rig.scratch(rows * K * 2);
                p.r_s1 = try p.rig.scratch(4 * rows * N * 4);
                p.r_s2 = try p.rig.scratch(N * K * 2);
                p.r_out = try p.rig.output(rows * N * 2);
            },
            .pruned_moe => try moe.prepareMoe(p, rows, K, fill, rng),
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const N: u32 = @intCast(p.shape.n);
        const K: u32 = @intCast(p.shape.k);
        const pass = p.rig.begin();
        const e = pass.e;
        switch (p.v.kind) {
            .rot_in => {
                e.setPipeline(p.p_rot_in);
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_suh.buf, p.r_suh.off, 1);
                e.setBuffer(p.r_out.buf, p.r_out.off, 2);
                e.setValue(ref.RotInArgs{ .rows = rows, .k = K, .x_stride = K }, 3);
                e.dispatchGroups(mtl.Size.of((K / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            },
            .rot_out => {
                e.setPipeline(p.p_rot_out.?);
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_svh.buf, p.r_svh.off, 1);
                e.setBuffer(p.r_out.buf, p.r_out.off, 2);
                e.setValue(ref.RotOutArgs{ .rows = rows, .n = N, .y_stride = N, .splits = p.v.splits }, 3);
                e.dispatchGroups(mtl.Size.of((N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            },
            .relu2_rot => {
                e.setPipeline(p.p_relu2.?);
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_svh.buf, p.r_svh.off, 1);
                e.setBuffer(p.r_suh2.buf, p.r_suh2.off, 2);
                e.setBuffer(p.r_out.buf, p.r_out.off, 3);
                e.setValue(ref.Relu2RotArgs{ .rows = rows, .n = N, .splits = p.v.splits, .clamp_scale = 16.0 }, 4);
                e.dispatchGroups(mtl.Size.of((N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            },
            .deq_f16 => {
                const pair_b: u64 = ref.tileBytes(p.v.bits) * 2;
                const da = ref.DenseArgs{ .rows = 0, .n = N, .k = K, .ks = pair_b, .ns = (K / 16) * pair_b };
                e.setPipeline(p.p_deq.?);
                e.setBuffer(p.r_tr.buf, p.r_tr.off, 0);
                e.setBuffer(p.r_out.buf, p.r_out.off, 1);
                e.setValue(da, 2);
                e.dispatchGroups(mtl.Size.of(N / 32, (K / 16 + 3) / 4, 1), mtl.Size.of(128, 1, 1));
            },
            .dense => {
                const pair_b: u64 = ref.tileBytes(p.v.bits) * 2;
                const da = ref.DenseArgs{ .rows = rows, .n = N, .k = K, .ks = pair_b, .ns = (K / 16) * pair_b };
                e.setPipeline(p.p_rot_in);
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_suh.buf, p.r_suh.off, 1);
                e.setBuffer(p.r_s0.buf, p.r_s0.off, 2);
                e.setValue(ref.RotInArgs{ .rows = rows, .k = K, .x_stride = K }, 3);
                e.dispatchGroups(mtl.Size.of((K / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                const sk4 = ref.useSk4(N, K);
                if (rows > 32) {
                    e.setPipeline(p.p_deq.?);
                    e.setBuffer(p.r_tr.buf, p.r_tr.off, 0);
                    e.setBuffer(p.r_s2.buf, p.r_s2.off, 1);
                    e.setValue(da, 2);
                    e.dispatchGroups(mtl.Size.of(N / 32, (K / 16 + 3) / 4, 1), mtl.Size.of(128, 1, 1));
                    const tn = (N + 127) / 128;
                    const tm = (rows + 63) / 64;
                    const ga = ref.Fp16GemmArgs{ .rows = rows, .n = N, .k = K, .swz = 0, .tn = tn, .tm = tm, .y_stride = N, .pad1 = 0, .pad2 = if (sk4) 1 else 0 };
                    e.setPipeline(p.p_prefill.?);
                    e.setBuffer(p.r_s0.buf, p.r_s0.off, 0);
                    e.setBuffer(p.r_s2.buf, p.r_s2.off, 1);
                    e.setBuffer(p.r_svh.buf, p.r_svh.off, 2);
                    e.setBuffer(p.r_out.buf, p.r_out.off, 3);
                    e.setValue(ga, 4);
                    e.dispatchGroups(mtl.Size.of(tn, tm, 1), mtl.Size.of(256, 1, 1));
                } else {
                    const rb: usize = if (rows <= 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else if (rows <= 8) 3 else if (rows <= 16) 4 else 5;
                    e.setPipeline(if (sk4) p.p_small_sk4[rb].? else p.p_small[rb].?);
                    e.setBuffer(p.r_s0.buf, p.r_s0.off, 0);
                    e.setBuffer(p.r_tr.buf, p.r_tr.off, 1);
                    e.setBuffer(p.r_s1.buf, p.r_s1.off, 2);
                    e.setValue(da, 3);
                    e.dispatchGroups(mtl.Size.of(N / 32, 1, if (sk4) 4 else 1), mtl.Size.of(256, 1, 1));
                    e.setPipeline(p.p_rot_out.?);
                    e.setBuffer(p.r_s1.buf, p.r_s1.off, 0);
                    e.setBuffer(p.r_svh.buf, p.r_svh.off, 1);
                    e.setBuffer(p.r_out.buf, p.r_out.off, 2);
                    e.setValue(ref.RotOutArgs{ .rows = rows, .n = N, .y_stride = N, .splits = if (sk4) 4 else 1 }, 3);
                    e.dispatchGroups(mtl.Size.of((N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                }
            },
            .pruned_moe => moe.runMoe(p, e, rows, K),
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return if (p.v.kind == .deq_f16) p.shape.n * p.shape.k else p.shape.rows * p.shape.n;
    }

    fn eval(p: *Probe, acc: ?c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        switch (p.v.kind) {
            .rot_in => ref.evalRotIn(p.shape.rows, p.shape.k, p.h_bf_x, p.h_suh, acc, order, want, mag),
            .rot_out => ref.evalRotOut(p.shape.rows, p.shape.n, p.v.splits, p.h_f32, p.h_svh, acc, order, want, mag),
            .relu2_rot => ref.evalRelu2Rot(p.shape.rows, p.shape.n, p.v.splits, 16.0, p.h_f32, p.h_svh, p.h_suh2, acc, order, want, mag),
            .deq_f16 => for (p.h_w_f16, 0..) |w, i| {
                want[i] = @floatCast(w);
                if (mag) |mp| mp[i] = 1.0;
            },
            .dense => try ref.evalDense(p.a, p.shape.rows, p.shape.n, p.shape.k, p.h_bf_x, p.h_suh, p.h_svh, p.h_w_f16, acc, order, want, mag),
            .pruned_moe => try ref.evalPrunedMoe(p.a, p.shape.rows, p.shape.k, 2, 16.0, p.h_bf_x, p.h_suh, p.h_tids, p.h_tw, p.h_norm_w, p.h_experts, acc, order, want, mag),
        }
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.eval(null, .sequential, want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.eval(acc, order, out, null);
    }

    pub fn kernel(p: *Probe) g.Kernel {
        const is_deq = (p.v.kind == .deq_f16);
        const out_dt: @FieldType(c.Spec, "out") = switch (p.v.kind) {
            .rot_in, .relu2_rot, .deq_f16 => .f16,
            .rot_out, .dense, .pruned_moe => .bf16,
        };
        const served: []const c.Shape = switch (p.v.kind) {
            .rot_in, .rot_out, .relu2_rot => &served_rot,
            .deq_f16 => &served_deq,
            .dense => &served_dense,
            .pruned_moe => &served_moe,
        };
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = if (is_deq) .none else .f32,
                .depth = depthOf,
                .ops = if (is_deq) 0 else if (p.v.kind == .pruned_moe) 24 else 10,
                .mids = if (p.v.kind == .pruned_moe) 3 else 0,
                .out = out_dt,
                .nan = if (is_deq) .{ .stated = deq_nan } else .propagate,
                .served = served,
                .sums = if (is_deq)
                    .{ .f16 = 0, .bf16 = 0, .exact = true, .why = deq_why }
                else
                    .{ .f16 = 4, .bf16 = 0, .exact = false, .why = sums_why },
            },
            .ctx = p,
            .vt = if (is_deq) &vt_deq else &vt_full,
            .control = if (p.v.ctl == .none) null else .shapes,
        };
    }

    fn checkDeq(ctx: *anyopaque, at: g.Gate) anyerror!?[]const u8 {
        if (at != .nonfinite and at != .shapes) return null;
        const p: *Probe = @ptrCast(@alignCast(ctx));
        const out = try p.rig.outputBytes();
        if (out.len != p.h_w_f16.len * 2) return "dequant length mismatch";
        for (p.h_w_f16, 0..) |w, i| {
            const gv: u16 = std.mem.readInt(u16, out[i * 2 ..][0..2], .little);
            if (!std.math.isFinite(@as(f16, @bitCast(gv)))) return "non-finite codebook output";
            if (at == .shapes and gv != @as(u16, @bitCast(w))) return "dequant output differs from trellis reference";
        }
        return null;
    }

    const vt_full = g.hooks(Probe);
    const vt_deq = blk: {
        var v = vt_full;
        v.simulate = null;
        v.check = checkDeq;
        break :blk v;
    };
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    only: ?[]const u8,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue, .only = only };
        errdefer s.destroy();
        var any = false;
        for (variants) |v| {
            if (v.nax and !device.tensorUnits()) continue;
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            any = true;
            break;
        }
        if (!any) return s;
        const lib = try mtl.Library.fromBytes(device, nc_lib.bytes);
        defer lib.deinit();
        for (variants) |v| {
            if (v.nax and !device.tensorUnits()) continue;
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, lib, v);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn checkInvariance(s: *Suite, seed: u64) !usize {
        return @import("metal_nemochonk_exl3_invariance.zig").run(s.a, s.device, s.queue, s.only, seed);
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
