//! Metal EXL3 MoE pipelines, scratch layout and dispatch split out of exl3.zig.
const std = @import("std");
const mtl = @import("metal");
const profile = @import("core").gpu_profile;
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

const moe_chunk_rows: u32 = 4096;

fn moeScratchBytes(c: cfg.Config, rows: usize) usize {
    const pairs = rows * c.top_k;
    const act_bytes = align16(pairs * c.moe_intermediate * 2);
    const stage1 = align16(pairs * c.hidden * 2) * 2 + align16(pairs * c.moe_intermediate * 4) * 2;
    const stage2 = align16(pairs * c.hidden * 4);
    const buckets = align16(pairs * 16) + align16(pairs * 4) * 2 + 16;
    return act_bytes + @max(stage1, stage2) + buckets + 256;
}

const MoeOffsets = struct {
    act: usize,
    xrg: usize,
    xru: usize,
    sg: usize,
    su: usize,
    sd: usize,
    buckets: usize,
    bpairs: usize,
    p2s: usize,
    bcount: usize,
};

fn moeScratchOffsets(pairs: usize, hidden: usize, inter: usize) MoeOffsets {
    const act_bytes = align16(pairs * inter * 2);
    const xrg = act_bytes;
    const xru = xrg + align16(pairs * hidden * 2);
    const sg = xru + align16(pairs * hidden * 2);
    const su = sg + align16(pairs * inter * 4);
    const stage1 = align16(pairs * hidden * 2) * 2 + align16(pairs * inter * 4) * 2;
    const stage2 = align16(pairs * hidden * 4);
    const buckets = act_bytes + @max(stage1, stage2);
    const bpairs = buckets + align16(pairs * 16);
    const p2s = bpairs + align16(pairs * 4);
    return .{
        .act = 0,
        .xrg = xrg,
        .xru = xru,
        .sg = sg,
        .su = su,
        .sd = act_bytes,
        .buckets = buckets,
        .bpairs = bpairs,
        .p2s = p2s,
        .bcount = p2s + align16(pairs * 4),
    };
}

const MoeNaxPipes = struct {
    bucket: mtl.Pipeline,
    route_bucket: mtl.Pipeline,
    gu: [3][5]mtl.Pipeline,
    down: [3][5]mtl.Pipeline,
    gu_fused: ?[3][2]mtl.Pipeline = null,

    fn load(device: mtl.Device) ?MoeNaxPipes {
        if (!device.tensorUnits()) return null;
        const nax_src = source.moe_exl3_nax ++ "\n" ++ source.moe_exl3_nax_fused;
        const lib = mtl.Library.fromSourceNoLog(device, nax_src, mtl.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        const gu_names = [3][5][:0]const u8{
            .{ "qwen4_moe_exl3_nax_gu_m1_mcg", "qwen4_moe_exl3_nax_gu_m8_mcg", "qwen4_moe_exl3_nax_gu_m16_mcg", "qwen4_moe_exl3_nax_gu_p32_mcg", "qwen4_moe_exl3_nax_gu_p64_mcg" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1", "qwen4_moe_exl3_nax_gu_m8_mul1", "qwen4_moe_exl3_nax_gu_m16_mul1", "qwen4_moe_exl3_nax_gu_p32_mul1", "qwen4_moe_exl3_nax_gu_p64_mul1" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw" },
        };
        const dn_names = [3][5][:0]const u8{
            .{ "qwen4_moe_exl3_nax_down_m1_mcg", "qwen4_moe_exl3_nax_down_m8_mcg", "qwen4_moe_exl3_nax_down_m16_mcg", "qwen4_moe_exl3_nax_down_p32_mcg", "qwen4_moe_exl3_nax_down_p64_mcg" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1", "qwen4_moe_exl3_nax_down_m8_mul1", "qwen4_moe_exl3_nax_down_m16_mul1", "qwen4_moe_exl3_nax_down_p32_mul1", "qwen4_moe_exl3_nax_down_p64_mul1" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1_8bpw", "qwen4_moe_exl3_nax_down_m8_mul1_8bpw", "qwen4_moe_exl3_nax_down_m16_mul1_8bpw", "qwen4_moe_exl3_nax_down_p32_mul1_8bpw", "qwen4_moe_exl3_nax_down_p64_mul1_8bpw" },
        };
        const fused_names = [3][2][:0]const u8{
            .{ "qwen4_moe_exl3_nax_gu_p32_mcg_fused", "qwen4_moe_exl3_nax_gu_p64_mcg_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused" },
        };
        var out: MoeNaxPipes = undefined;
        out.gu_fused = null;
        out.bucket = mtl.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_bucket", false) catch return null;
        errdefer out.bucket.deinit();
        out.route_bucket = mtl.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_route_bucket", false) catch return null;
        var loaded_gu: usize = 0;
        var loaded_dn: usize = 0;
        errdefer {
            for (0..loaded_dn) |i| out.down[i / 5][i % 5].deinit();
            for (0..loaded_gu) |i| out.gu[i / 5][i % 5].deinit();
            out.route_bucket.deinit();
        }
        for (0..15) |i| {
            const p = mtl.Pipeline.initOptional(device, lib, gu_names[i / 5][i % 5], false) catch return null;
            out.gu[i / 5][i % 5] = p;
            loaded_gu += 1;
            if (p.maxThreads() < (if (i % 5 >= 3) @as(usize, 128) else 256)) return null;
        }
        for (0..15) |i| {
            const p = mtl.Pipeline.initOptional(device, lib, dn_names[i / 5][i % 5], false) catch return null;
            out.down[i / 5][i % 5] = p;
            loaded_dn += 1;
            if (p.maxThreads() < 128) return null;
        }
        if (out.bucket.maxThreads() < 256 or out.route_bucket.maxThreads() < 256) return null;
        var fused: [3][2]mtl.Pipeline = undefined;
        var loaded_fused: usize = 0;
        var fused_ok = true;
        for (0..6) |i| {
            const p = mtl.Pipeline.initOptional(device, lib, fused_names[i / 2][i % 2], false) catch {
                fused_ok = false;
                break;
            };
            fused[i / 2][i % 2] = p;
            loaded_fused += 1;
            if (p.maxThreads() < 128) {
                fused_ok = false;
                break;
            }
        }
        if (fused_ok) {
            out.gu_fused = fused;
        } else {
            for (0..loaded_fused) |i| fused[i / 2][i % 2].deinit();
        }
        return out;
    }

    fn deinit(p: *MoeNaxPipes) void {
        if (p.gu_fused) |*f| for (0..3) |c| for (0..2) |m| f[c][m].deinit();
        for (0..3) |c| for (0..5) |m| {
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
    fuse_rot: bool = false,

    pub fn init(device: mtl.Device, c: cfg.Config) !MoeGpu {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const moe_src = source.moe_exl3 ++ "\n" ++ source.moe_exl3_ops;
        const lib = try mtl.Library.fromSource(device, moe_src, mtl.CompileOptions.mlx());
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
        const nax = MoeNaxPipes.load(device);
        errdefer if (nax) |*n| {
            var tmp = n.*;
            tmp.deinit();
        };
        const req_rows = try @import("sys").environment.read(u32, "TF_PROMPT_ROWS", moe_chunk_rows);
        const chunk_cap: u32 = @max(moe_chunk_rows, req_rows);
        const sc_bytes = moeScratchBytes(c, chunk_cap);
        const scratch = try device.buffer(sc_bytes, mtl.ResourceOptions.private);
        errdefer scratch.deinit();
        const shared_gate = try device.buffer(@as(usize, chunk_cap) * 2, mtl.ResourceOptions.private);
        const fuse_rot = try @import("sys").environment.read(bool, "TF_EXL3_FUSE_ROT", false);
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
            .max_rows = chunk_cap,
            .fuse_rot = fuse_rot,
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

/// Fused BF16 router + shared expert + Metal 4 NAX grouped EXL3 routed experts + combine into `y`.
pub fn encodeMoe(g: *const Gpu, profiler: ?*profile.Trace, e: mtl.ComputeEncoder, c: cfg.Config, emo: *const Exl3Moe, f: *const Frame, x: projection.Ref, y: projection.Ref, total_rows: u32) !void {
    if (total_rows == 0) return error.BadCoreProjectionRows;
    const moe = g.moe orelse return error.UnqualifiedQwenFormat;
    var span = profile.begin(profiler, e, .experts);
    errdefer span.cancel();
    const enc = span.encoder;
    const hidden = c.hidden;
    const inter = c.moe_intermediate;
    const experts = c.experts;
    const top_k = c.top_k;
    const logits = f.get(.router);
    const picks = f.get(.picks);
    const weights = f.get(.route_weights);
    const shared_act = f.get(.activated);
    const shared_out = f.get(.mixed);
    const shared_gate = projection.Ref{ .buffer = moe.shared_gate };

    enc.useResource(emo.slab, mtl.ResourceUsage.read);

    var done: u32 = 0;
    while (done < total_rows) {
        const rows = @min(total_rows - done, moe.max_rows);
        const pairs = @as(usize, rows) * top_k;
        const off = moeScratchOffsets(pairs, hidden, inter);
        const xc = projection.Ref{ .buffer = x.buffer, .offset = x.offset + @as(usize, done) * hidden * 2 };
        const yc = projection.Ref{ .buffer = y.buffer, .offset = y.offset + @as(usize, done) * hidden * 2 };
        const shared_out_c = projection.Ref{ .buffer = shared_out.buffer, .offset = shared_out.offset + @as(usize, done) * hidden * 2 };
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
        const sorted = use_nax and rows >= 32;
        const use_fused_gu = sorted and (hidden & 127) == 0 and moe.fuse_rot and moe.nax.?.gu_fused != null;
        const sorted_args = MoeArgs{
            .rows = rows,
            .hidden = @intCast(hidden),
            .num_experts = @intCast(experts),
            .top_k = @intCast(top_k),
            .moe_inter = @intCast(inter),
            .has_shared = if (sorted) 3 else 1,
        };
        const can_route_bucket = use_nax and rows > 1 and rows <= 16 and experts <= 256 and top_k > 0 and top_k <= 8;

        // 1. Router logits, shared gate, and BF16 shared SwiGLU (when not affine) before the first barrier.
        g.encodeBf16Mat(enc, emo.router, xc, logits, rows, @intCast(experts), 0, false);
        if (!emo.shared_affine) {
            g.encodeBf16Mat(enc, emo.shared_gate, xc, shared_gate, rows, 1, 0, false);
            g.encodeBf16GuSwiglu(enc, emo.shared_g.?, emo.shared_u.?, xc, shared_act, rows, true);
        } else {
            g.encodeBf16Mat(enc, emo.shared_gate, xc, shared_gate, rows, 1, 0, true);
        }

        // 2. Overlap shared_down with routing (+ input rotation or bucketing).
        if (rows == 1 and experts <= 256) {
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
                g.encodeBf16Mat(enc, emo.shared_down.?, shared_act, shared_out_c, rows, @intCast(hidden), 0, true);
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
                g.encodeBf16Mat(enc, emo.shared_down.?, shared_act, shared_out_c, rows, @intCast(hidden), 0, true);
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
            enc.setValue(sorted_args, 6);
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
                g.encodeBf16Mat(enc, emo.shared_down.?, shared_act, shared_out_c, rows, @intCast(hidden), 0, true);
            } else {
                enc.barrier();
            }
            if (use_nax and rows > 1) {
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
                if (sorted) enc.barrier();
            }
            if (!use_fused_gu) {
                enc.setPipeline(moe.rot_gu_in);
                inline for (.{
                    .{ xc.buffer, xc.offset },
                    .{ emo.gate_desc, @as(usize, 0) },
                    .{ emo.up_desc, @as(usize, 0) },
                    .{ picks.buffer, picks.offset },
                    .{ moe.scratch, off.xrg },
                    .{ moe.scratch, off.xru },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(sorted_args, 6);
                enc.setBuffer(moe.scratch, off.bpairs, 7);
                enc.dispatchGroups(.{ .width = (hidden + 511) / 512, .height = pairs }, .{ .width = 128 });
                enc.barrier();
            }
        }

        // 3. Routed gate + up EXL3 matmul (fused H_128 prefill NAX, standard NAX, or fallback).
        if (use_fused_gu) {
            const fi: usize = if (rows < 1024) 0 else 1;
            enc.setPipeline(moe.nax.?.gu_fused.?[@as(usize, emo.nax_cb - 1)][fi]);
            inline for (.{
                .{ xc.buffer, xc.offset },
                .{ emo.gate_desc, @as(usize, 0) },
                .{ emo.up_desc, @as(usize, 0) },
                .{ moe.scratch, off.buckets },
                .{ moe.scratch, off.bpairs },
                .{ moe.scratch, off.bcount },
                .{ moe.scratch, off.sg },
                .{ moe.scratch, off.su },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(nargs, 8);
            const bmax: usize = if (fi == 1) 64 else 32;
            const max_b = @min(pairs, experts + pairs / bmax);
            enc.dispatchGroups(.{ .width = (inter + 127) / 128, .height = max_b, .depth = 2 }, .{ .width = 128 });
        } else if (use_nax) {
            const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else if (rows < 32) 2 else if (rows < 1024) 3 else 4;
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
            if (mi >= 3) {
                const bmax: usize = if (mi == 4) 64 else 32;
                const max_b = @min(pairs, experts + pairs / bmax);
                enc.dispatchGroups(.{ .width = (inter + 127) / 128, .height = max_b, .depth = 2 }, .{ .width = 128 });
            } else {
                enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256 });
            }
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
        enc.setValue(sorted_args, 7);
        enc.setBuffer(moe.scratch, off.bpairs, 8);
        enc.dispatchGroups(.{ .width = (inter + 511) / 512, .height = pairs }, .{ .width = 128 });
        enc.barrier();

        // 5. Routed down EXL3 matmul (Metal 4 NAX m1/m8/m16/p32/p64 or fallback).
        if (use_nax) {
            const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else if (rows < 32) 2 else if (rows < 1024) 3 else 4;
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
            if (mi >= 3) {
                const bmax: usize = if (mi == 4) 64 else 32;
                const max_b = @min(pairs, experts + pairs / bmax);
                enc.dispatchGroups(.{ .width = (hidden + 127) / 128, .height = max_b }, .{ .width = 128 });
            } else {
                enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs }, .{ .width = 128 });
            }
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
        enc.setValue(sorted_args, 7);
        enc.setBuffer(moe.scratch, off.p2s, 8);
        enc.dispatchGroups(.{ .width = hidden / 128, .height = rows }, .{ .width = 256 });
        enc.barrier();

        done += rows;
    }
    try span.end();
}
