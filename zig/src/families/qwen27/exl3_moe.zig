//! Row-invariant Metal 4 NAX EXL3 MoE pipelines, scratch sizing, and dispatch split out of exl3.zig.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const profile = core.gpu_profile;
const source = @import("qwen_runtime_sources");
const cfg = @import("config.zig");
const Frame = @import("gpu_frame.zig").Frame;
const projection = @import("projection.zig");
const exl3 = @import("exl3.zig");
const Gpu = exl3.Gpu;
const Exl3Moe = exl3.Exl3Moe;
const MoeArgs = exl3.MoeArgs;
const MoeNaxArgs = exl3.MoeNaxArgs;
const align16 = exl3.align16;

/// Fixed 16-row MoE chunk cap keeps m1/m8/m16 on one SK=8/SK=4 reduction order (0-ULP across rows = 1..N).
pub const moe_chunk_rows: u32 = 16;

const MoeScratchOff = struct {
    xrg: usize,
    xru: usize,
    sg: usize,
    su: usize,
    act: usize,
    sd: usize,
    buckets: usize,
    bpairs: usize,
    bcount: usize,
    p2s: usize,
    total: usize,
};

fn moeScratchOff(pairs: usize, hidden: usize, inter: usize) MoeScratchOff {
    var cur: usize = 0;
    const xrg = cur;
    cur = align16(cur + pairs * hidden * 2);
    const xru = cur;
    cur = align16(cur + pairs * hidden * 2);
    const sg = cur;
    cur = align16(cur + pairs * inter * 4);
    const su = cur;
    cur = align16(cur + pairs * inter * 4);
    const act = cur;
    cur = align16(cur + pairs * inter * 2);
    const sd = cur;
    cur = align16(cur + pairs * hidden * 4);
    const buckets = cur;
    cur = align16(cur + pairs * 16);
    const bpairs = cur;
    cur = align16(cur + pairs * 4);
    const bcount = cur;
    cur = align16(cur + 16);
    const p2s = cur;
    cur = align16(cur + pairs * 4);
    return .{
        .xrg = xrg,
        .xru = xru,
        .sg = sg,
        .su = su,
        .act = act,
        .sd = sd,
        .buckets = buckets,
        .bpairs = bpairs,
        .bcount = bcount,
        .p2s = p2s,
        .total = @max(cur, 16),
    };
}

fn moeScratchBytes(c: cfg.Config, max_rows: u32) usize {
    return moeScratchOff(@as(usize, max_rows) * c.top_k, c.hidden, c.moe_intermediate).total;
}

/// Validates MoE shapes, descriptor alignment, and overflow-checked buffer lengths before encoding.
pub const MoeBounds = struct {
    x_off: usize,
    x_len: usize,
    y_off: usize,
    y_len: usize,
    shared_out_off: usize,
    shared_out_len: usize,
    router_off: usize,
    router_len: usize,
    picks_off: usize,
    picks_len: usize,
    weights_off: usize,
    weights_len: usize,
    act_off: usize,
    act_len: usize,
};

pub fn checkMoe(c: cfg.Config, emo: *const Exl3Moe, b: MoeBounds, total_rows: u32, max_chunk: u32) !void {
    if (total_rows == 0 or max_chunk == 0) return error.BadCoreProjectionRows;
    if (!c.moe() or c.hidden == 0 or c.moe_intermediate == 0 or c.hidden % 128 != 0 or c.moe_intermediate % 128 != 0)
        return error.UnsupportedExpertShape;
    if (c.experts == 0 or c.experts > 256 or c.top_k == 0 or c.top_k > 15 or c.top_k > c.experts)
        return error.UnsupportedExpertShape;
    if (emo.nax_cb > 3) return error.UnsupportedExpertShape;
    if (emo.router.n != c.experts or emo.router.k != c.hidden) return error.BadProjectionShape;
    if (emo.shared_gate.n != 1 or emo.shared_gate.k != c.hidden) return error.BadProjectionShape;
    if (!emo.shared_affine) {
        const sg = emo.shared_g orelse return error.BadProjectionShape;
        const su = emo.shared_u orelse return error.BadProjectionShape;
        const sd = emo.shared_down orelse return error.BadProjectionShape;
        if (sg.n != c.intermediate or sg.k != c.hidden or su.n != c.intermediate or su.k != c.hidden) return error.BadProjectionShape;
        if (sd.n != c.hidden or sd.k != c.intermediate) return error.BadProjectionShape;
    }
    const row_bytes = std.math.mul(usize, std.math.mul(usize, total_rows, c.hidden) catch return error.BufferOutOfBounds, 2) catch return error.BufferOutOfBounds;
    if ((std.math.add(usize, b.x_off, row_bytes) catch return error.BufferOutOfBounds) > b.x_len) return error.BufferOutOfBounds;
    if ((std.math.add(usize, b.y_off, row_bytes) catch return error.BufferOutOfBounds) > b.y_len) return error.BufferOutOfBounds;
    if ((std.math.add(usize, b.shared_out_off, row_bytes) catch return error.BufferOutOfBounds) > b.shared_out_len) return error.BufferOutOfBounds;
    const chunk_rows: usize = @min(total_rows, max_chunk);
    const router_bytes = std.math.mul(usize, std.math.mul(usize, chunk_rows, c.experts) catch return error.BufferOutOfBounds, 2) catch return error.BufferOutOfBounds;
    if ((std.math.add(usize, b.router_off, router_bytes) catch return error.BufferOutOfBounds) > b.router_len) return error.BufferOutOfBounds;
    const pairs = std.math.mul(usize, chunk_rows, c.top_k) catch return error.BufferOutOfBounds;
    const picks_bytes = std.math.mul(usize, pairs, 4) catch return error.BufferOutOfBounds;
    if ((std.math.add(usize, b.picks_off, picks_bytes) catch return error.BufferOutOfBounds) > b.picks_len) return error.BufferOutOfBounds;
    const weights_bytes = std.math.mul(usize, pairs, 2) catch return error.BufferOutOfBounds;
    if ((std.math.add(usize, b.weights_off, weights_bytes) catch return error.BufferOutOfBounds) > b.weights_len) return error.BufferOutOfBounds;
    if (!emo.shared_affine) {
        const act_bytes = std.math.mul(usize, std.math.mul(usize, chunk_rows, c.intermediate) catch return error.BufferOutOfBounds, 2) catch return error.BufferOutOfBounds;
        if ((std.math.add(usize, b.act_off, act_bytes) catch return error.BufferOutOfBounds) > b.act_len) return error.BufferOutOfBounds;
    }
}

const MoeNaxPipes = struct {
    bucket: mtl.Pipeline,
    route_bucket: mtl.Pipeline,
    gu: [3][3]mtl.Pipeline,
    down: [3][3]mtl.Pipeline,

    fn load(device: mtl.Device) ?MoeNaxPipes {
        if (!device.tensorUnits()) return null;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = mtl.Library.fromSourceNoLog(device, source.moe_exl3_nax, mtl.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        const gu_names = [3][3][:0]const u8{
            .{ "qwen4_moe_exl3_nax_gu_m1_mcg", "qwen4_moe_exl3_nax_gu_m8_mcg", "qwen4_moe_exl3_nax_gu_m16_mcg" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1", "qwen4_moe_exl3_nax_gu_m8_mul1", "qwen4_moe_exl3_nax_gu_m16_mul1" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_8bpw" },
        };
        const dn_names = [3][3][:0]const u8{
            .{ "qwen4_moe_exl3_nax_down_m1_mcg", "qwen4_moe_exl3_nax_down_m8_mcg", "qwen4_moe_exl3_nax_down_m16_mcg" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1", "qwen4_moe_exl3_nax_down_m8_mul1", "qwen4_moe_exl3_nax_down_m16_mul1" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1_8bpw", "qwen4_moe_exl3_nax_down_m8_mul1_8bpw", "qwen4_moe_exl3_nax_down_m16_mul1_8bpw" },
        };
        var out: MoeNaxPipes = undefined;
        out.bucket = mtl.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_bucket", false) catch return null;
        errdefer out.bucket.deinit();
        out.route_bucket = mtl.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_route_bucket", false) catch return null;
        var loaded_gu: usize = 0;
        var loaded_dn: usize = 0;
        errdefer {
            for (0..loaded_dn) |i| out.down[i / 3][i % 3].deinit();
            for (0..loaded_gu) |i| out.gu[i / 3][i % 3].deinit();
            out.route_bucket.deinit();
        }
        for (0..9) |i| {
            const p = mtl.Pipeline.initOptional(device, lib, gu_names[i / 3][i % 3], false) catch return null;
            out.gu[i / 3][i % 3] = p;
            loaded_gu += 1;
            if (p.maxThreads() < 256) return null;
        }
        for (0..9) |i| {
            const p = mtl.Pipeline.initOptional(device, lib, dn_names[i / 3][i % 3], false) catch return null;
            out.down[i / 3][i % 3] = p;
            loaded_dn += 1;
            if (p.maxThreads() < 128) return null;
        }
        if (out.bucket.maxThreads() < 256 or out.route_bucket.maxThreads() < 256) return null;
        return out;
    }

    fn deinit(p: *MoeNaxPipes) void {
        for (0..3) |c| for (0..3) |m| {
            p.down[c][m].deinit();
            p.gu[c][m].deinit();
        };
        p.route_bucket.deinit();
        p.bucket.deinit();
    }
};

pub const MoeGpu = struct {
    route: mtl.Pipeline,
    rot_gu_in: mtl.Pipeline,
    route_rot_gu_r1: mtl.Pipeline,
    gu_matmul: mtl.Pipeline,
    swiglu_rot_in: mtl.Pipeline,
    down_matmul: mtl.Pipeline,
    rot_out_combine: mtl.Pipeline,
    nax: ?MoeNaxPipes = null,
    scratch: mtl.Buffer,
    shared_gate: mtl.Buffer,
    max_rows: u32,

    pub fn init(device: mtl.Device, c: cfg.Config) !MoeGpu {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, source.moe_exl3, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const route = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_route", false);
        errdefer route.deinit();
        const rot_gu_in = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_rot_gu_in", false);
        errdefer rot_gu_in.deinit();
        const route_rot_gu_r1 = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_route_rot_gu_r1", false);
        errdefer route_rot_gu_r1.deinit();
        const gu_matmul = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_gu_matmul", false);
        errdefer gu_matmul.deinit();
        const swiglu_rot_in = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_swiglu_rot_in", false);
        errdefer swiglu_rot_in.deinit();
        const down_matmul = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_down_matmul", false);
        errdefer down_matmul.deinit();
        const rot_out_combine = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_rot_out_combine", false);
        errdefer rot_out_combine.deinit();
        var nax = MoeNaxPipes.load(device);
        errdefer if (nax) |*n| n.deinit();
        const sc_bytes = moeScratchBytes(c, moe_chunk_rows);
        const scratch = try device.buffer(sc_bytes, mtl.ResourceOptions.private);
        errdefer scratch.deinit();
        const shared_gate = try device.buffer(@as(usize, moe_chunk_rows) * 2, mtl.ResourceOptions.private);
        return .{
            .route = route,
            .rot_gu_in = rot_gu_in,
            .route_rot_gu_r1 = route_rot_gu_r1,
            .gu_matmul = gu_matmul,
            .swiglu_rot_in = swiglu_rot_in,
            .down_matmul = down_matmul,
            .rot_out_combine = rot_out_combine,
            .nax = nax,
            .scratch = scratch,
            .shared_gate = shared_gate,
            .max_rows = moe_chunk_rows,
        };
    }

    pub fn deinit(m: *MoeGpu) void {
        m.shared_gate.deinit();
        m.scratch.deinit();
        if (m.nax) |*n| n.deinit();
        m.rot_out_combine.deinit();
        m.down_matmul.deinit();
        m.swiglu_rot_in.deinit();
        m.gu_matmul.deinit();
        m.route_rot_gu_r1.deinit();
        m.rot_gu_in.deinit();
        m.route.deinit();
    }
};

/// Fused BF16 router + shared expert + row-invariant Metal 4 NAX EXL3 routed experts + combine into `y`.
pub fn encodeMoe(
    g: *const Gpu,
    profiler: ?*profile.Trace,
    e: mtl.ComputeEncoder,
    c: cfg.Config,
    emo: *const Exl3Moe,
    f: *const Frame,
    x: projection.Ref,
    y: projection.Ref,
    shared_out: projection.Ref,
    total_rows: u32,
) !void {
    const moe = g.moe orelse return error.UnqualifiedQwenFormat;
    const logits = f.get(.router);
    const picks = f.get(.picks);
    const weights = f.get(.route_weights);
    const shared_act = f.get(.activated);
    try checkMoe(c, emo, .{
        .x_off = x.offset,
        .x_len = x.buffer.length(),
        .y_off = y.offset,
        .y_len = y.buffer.length(),
        .shared_out_off = shared_out.offset,
        .shared_out_len = shared_out.buffer.length(),
        .router_off = logits.offset,
        .router_len = logits.buffer.length(),
        .picks_off = picks.offset,
        .picks_len = picks.buffer.length(),
        .weights_off = weights.offset,
        .weights_len = weights.buffer.length(),
        .act_off = shared_act.offset,
        .act_len = shared_act.buffer.length(),
    }, total_rows, moe.max_rows);

    var span = profile.begin(profiler, e, .experts);
    errdefer span.cancel();
    const enc = span.encoder;
    const hidden = c.hidden;
    const inter = c.moe_intermediate;
    const experts = c.experts;
    const top_k = c.top_k;
    span.shape = .{ .n = @intCast(inter), .k = @intCast(hidden), .sk = @intCast(top_k), .bits = 4 };
    const shared_gate = projection.Ref{ .buffer = moe.shared_gate, .offset = 0 };

    var done: u32 = 0;
    while (done < total_rows) {
        const rows: u32 = @min(total_rows - done, moe.max_rows);
        const pairs: usize = @as(usize, rows) * top_k;
        const off = moeScratchOff(pairs, hidden, inter);
        const xc = projection.Ref{ .buffer = x.buffer, .offset = x.offset + @as(usize, done) * hidden * 2 };
        const yc = projection.Ref{ .buffer = y.buffer, .offset = y.offset + @as(usize, done) * hidden * 2 };
        const shared_out_c = projection.Ref{ .buffer = shared_out.buffer, .offset = shared_out.offset + @as(usize, done) * hidden * 2 };

        enc.useResource(emo.slab, mtl.ResourceUsage.read);

        const args = MoeArgs{
            .rows = rows,
            .hidden = @intCast(hidden),
            .num_experts = @intCast(experts),
            .top_k = @intCast(top_k),
            .moe_inter = @intCast(inter),
            .has_shared = 1,
        };
        const nargs = MoeNaxArgs{
            .rows = rows,
            .hidden = @intCast(hidden),
            .num_experts = @intCast(experts),
            .top_k = @intCast(top_k),
            .moe_inter = @intCast(inter),
            .use_buckets = @intFromBool(rows > 1),
        };
        const use_nax = moe.nax != null and emo.nax_cb != 0;
        const can_route_bucket = use_nax and rows > 1 and rows <= moe_chunk_rows and experts <= 256 and top_k <= 8 and pairs <= 512;

        // 1. Router logits, shared gate, and BF16 shared SwiGLU (when not affine) before the first barrier.
        try g.encodeBf16Mat(enc, emo.router, xc, logits, rows, @intCast(experts), 0, false);
        if (!emo.shared_affine) {
            try g.encodeBf16Mat(enc, emo.shared_gate, xc, shared_gate, rows, 1, 0, false);
            try g.encodeBf16GuSwiglu(enc, emo.shared_g.?, emo.shared_u.?, xc, shared_act, rows, true);
        } else {
            try g.encodeBf16Mat(enc, emo.shared_gate, xc, shared_gate, rows, 1, 0, true);
        }

        // 2. Overlap shared_down with routing (+ input rotation or bucketing).
        if (rows == 1) {
            enc.setPipeline(moe.route_rot_gu_r1);
            inline for (.{
                .{ logits.buffer, logits.offset },
                .{ xc.buffer, xc.offset },
                .{ emo.gate_desc, @as(usize, 0) },
                .{ emo.up_desc, @as(usize, 0) },
                .{ picks.buffer, picks.offset },
                .{ weights.buffer, weights.offset },
                .{ moe.scratch, off.xrg },
                .{ moe.scratch, off.xru },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(args, 8);
            enc.dispatchGroups(.{ .width = hidden / 128, .height = pairs }, .{ .width = 64 });
            if (!emo.shared_affine) {
                try g.encodeBf16Mat(enc, emo.shared_down.?, shared_act, shared_out_c, rows, @intCast(hidden), 0, true);
            } else {
                enc.barrier();
            }
        } else if (can_route_bucket) {
            enc.setPipeline(moe.nax.?.route_bucket);
            inline for (.{
                .{ logits.buffer, logits.offset },
                .{ picks.buffer, picks.offset },
                .{ weights.buffer, weights.offset },
                .{ moe.scratch, off.buckets },
                .{ moe.scratch, off.bpairs },
                .{ moe.scratch, off.bcount },
                .{ moe.scratch, off.p2s },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(nargs, 7);
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            if (!emo.shared_affine) {
                try g.encodeBf16Mat(enc, emo.shared_down.?, shared_act, shared_out_c, rows, @intCast(hidden), 0, true);
            } else {
                enc.barrier();
            }
            enc.setPipeline(moe.rot_gu_in);
            inline for (.{
                .{ xc.buffer, xc.offset },
                .{ emo.gate_desc, @as(usize, 0) },
                .{ emo.up_desc, @as(usize, 0) },
                .{ picks.buffer, picks.offset },
                .{ moe.scratch, off.xrg },
                .{ moe.scratch, off.xru },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(args, 6);
            enc.setBuffer(moe.scratch, off.bpairs, 7);
            enc.dispatchGroups(.{ .width = (hidden + 511) / 512, .height = pairs }, .{ .width = 128 });
            enc.barrier();
        } else {
            enc.setPipeline(moe.route);
            enc.setBuffer(logits.buffer, logits.offset, 0);
            enc.setBuffer(picks.buffer, picks.offset, 1);
            enc.setBuffer(weights.buffer, weights.offset, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(.{ .width = rows }, .{ .width = 32 });
            if (!emo.shared_affine) {
                try g.encodeBf16Mat(enc, emo.shared_down.?, shared_act, shared_out_c, rows, @intCast(hidden), 0, true);
            } else {
                enc.barrier();
            }
            if (use_nax) {
                enc.setPipeline(moe.nax.?.bucket);
                inline for (.{
                    .{ picks.buffer, picks.offset },
                    .{ moe.scratch, off.buckets },
                    .{ moe.scratch, off.bpairs },
                    .{ moe.scratch, off.bcount },
                    .{ moe.scratch, off.p2s },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(nargs, 5);
                enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            }
            enc.setPipeline(moe.rot_gu_in);
            inline for (.{
                .{ xc.buffer, xc.offset },
                .{ emo.gate_desc, @as(usize, 0) },
                .{ emo.up_desc, @as(usize, 0) },
                .{ picks.buffer, picks.offset },
                .{ moe.scratch, off.xrg },
                .{ moe.scratch, off.xru },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(args, 6);
            enc.setBuffer(moe.scratch, off.bpairs, 7);
            enc.dispatchGroups(.{ .width = (hidden + 511) / 512, .height = pairs }, .{ .width = 128 });
            enc.barrier();
        }

        // 3. Routed gate + up EXL3 matmul (Metal 4 NAX m1/m8/m16 SK=8, or Metal 3 SK=8 fallback).
        if (use_nax) {
            const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else 2;
            enc.setPipeline(moe.nax.?.gu[@as(usize, emo.nax_cb - 1)][mi]);
            inline for (.{
                .{ moe.scratch, off.xrg },
                .{ moe.scratch, off.xru },
                .{ emo.gate_desc, @as(usize, 0) },
                .{ emo.up_desc, @as(usize, 0) },
                .{ picks.buffer, picks.offset },
                .{ moe.scratch, off.buckets },
                .{ moe.scratch, off.bpairs },
                .{ moe.scratch, off.bcount },
                .{ moe.scratch, off.sg },
                .{ moe.scratch, off.su },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(nargs, 10);
            enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256 });
        } else {
            enc.setPipeline(moe.gu_matmul);
            inline for (.{
                .{ moe.scratch, off.xrg },
                .{ moe.scratch, off.xru },
                .{ emo.gate_desc, @as(usize, 0) },
                .{ emo.up_desc, @as(usize, 0) },
                .{ picks.buffer, picks.offset },
                .{ moe.scratch, off.sg },
                .{ moe.scratch, off.su },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(args, 7);
            enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256 });
        }
        enc.barrier();

        // 4. Fused rotate_out + SwiGLU + down rotate_in.
        enc.setPipeline(moe.swiglu_rot_in);
        inline for (.{
            .{ moe.scratch, off.sg },
            .{ moe.scratch, off.su },
            .{ emo.gate_desc, @as(usize, 0) },
            .{ emo.up_desc, @as(usize, 0) },
            .{ emo.down_desc, @as(usize, 0) },
            .{ picks.buffer, picks.offset },
            .{ moe.scratch, off.act },
        }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
        enc.setValue(args, 7);
        enc.setBuffer(moe.scratch, off.bpairs, 8);
        enc.dispatchGroups(.{ .width = (inter + 511) / 512, .height = pairs }, .{ .width = 128 });
        enc.barrier();

        // 5. Routed down EXL3 matmul (Metal 4 NAX m1/m8/m16 SK=4, or Metal 3 SK=4 fallback).
        if (use_nax) {
            const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else 2;
            enc.setPipeline(moe.nax.?.down[@as(usize, emo.nax_cb - 1)][mi]);
            inline for (.{
                .{ moe.scratch, off.act },
                .{ emo.down_desc, @as(usize, 0) },
                .{ picks.buffer, picks.offset },
                .{ moe.scratch, off.buckets },
                .{ moe.scratch, off.bpairs },
                .{ moe.scratch, off.bcount },
                .{ moe.scratch, off.sd },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(nargs, 7);
            enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs }, .{ .width = 128 });
        } else {
            enc.setPipeline(moe.down_matmul);
            inline for (.{
                .{ moe.scratch, off.act },
                .{ emo.down_desc, @as(usize, 0) },
                .{ picks.buffer, picks.offset },
                .{ moe.scratch, off.sd },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(args, 4);
            enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs }, .{ .width = 128 });
        }
        enc.barrier();

        // 6. Rotate_out + weighted top-k combine + sigmoid-gated shared expert add into yc.
        enc.setPipeline(moe.rot_out_combine);
        inline for (.{
            .{ moe.scratch, off.sd },
            .{ emo.down_desc, @as(usize, 0) },
            .{ picks.buffer, picks.offset },
            .{ weights.buffer, weights.offset },
            .{ shared_out_c.buffer, shared_out_c.offset },
            .{ shared_gate.buffer, shared_gate.offset },
            .{ yc.buffer, yc.offset },
        }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
        enc.setValue(args, 7);
        enc.setBuffer(moe.scratch, off.p2s, 8);
        enc.dispatchGroups(.{ .width = hidden / 128, .height = rows }, .{ .width = 256 });
        enc.barrier();

        done += rows;
    }
    try span.end();
}
