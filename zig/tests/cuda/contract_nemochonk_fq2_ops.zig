//! CUDA launch helpers for NemoChonk FITQ 2.0 (fq3 dense + fq2p5 pruned MoE) kernel contracts.
const std = @import("std");
const cuda = @import("cuda");
const exl3_ops = @import("contract_nemochonk_exl3_ops.zig");
const ref = @import("contract_nemochonk_fq2_ref.zig");

pub const RotInArgs = exl3_ops.RotInArgs;
pub const RotOutArgs = exl3_ops.RotOutArgs;
pub const Relu2RotArgs = exl3_ops.Relu2RotArgs;
pub const DenseArgs = exl3_ops.DenseArgs;
pub const MoeExpert = exl3_ops.MoeExpert;
pub const MoeArgs = exl3_ops.MoeArgs;
pub const prefill_f32_strip = exl3_ops.prefill_f32_strip;

pub const Fns = struct {
    rot_in: cuda.Function,
    fq2_rot_out: cuda.Function,
    fq2_relu2_rot: cuda.Function,
    fq2_k3_m4: cuda.Function,
    fq2_k3_m8: cuda.Function,
    fq2_k3_m16: cuda.Function,
    fq2_k3_p64: cuda.Function,
    bucket: cuda.Function,
    gather_x: cuda.Function,
    combine: cuda.Function,
    fq2_act_rot_in: cuda.Function,
    fq2_w2_out: cuda.Function,
    fq2_w2_comb: cuda.Function,
    fq2_w1_m4: cuda.Function,
    fq2_w1_m8: cuda.Function,
    fq2_w1_m16: cuda.Function,
    fq2_w2_m4: cuda.Function,
    fq2_w2_m8: cuda.Function,
    fq2_w2_m16: cuda.Function,
    fq2_w1_p64: cuda.Function,
    fq2_w2_p64: cuda.Function,

    pub fn load(m0: cuda.Module, m1: cuda.Module, m2: cuda.Module) !Fns {
        return .{
            .rot_in = try m0.function("nc_exl3_rot_in"),
            .fq2_rot_out = try m0.function("nc_fq2_rot_out"),
            .fq2_relu2_rot = try m0.function("nc_fq2_rot_out_relu2_rot_in"),
            .fq2_k3_m4 = try m0.function("nc_fq2_k3_small_m4"),
            .fq2_k3_m8 = try m0.function("nc_fq2_k3_small_m8"),
            .fq2_k3_m16 = try m0.function("nc_fq2_k3_small"),
            .fq2_k3_p64 = try m0.function("nc_fq2_k3_p64"),
            .bucket = try m1.function("nc_xp_exl3_bucket"),
            .gather_x = try m1.function("nc_xp_exl3_gather_x"),
            .combine = try m1.function("nc_xp_exl3_combine_local"),
            .fq2_act_rot_in = try m1.function("nc_xp_fq2_act_rot_in"),
            .fq2_w2_out = try m1.function("nc_xp_fq2_w2_out"),
            .fq2_w2_comb = try m1.function("nc_xp_fq2_w2_out_combine"),
            .fq2_w1_m4 = try m1.function("nc_xp_fq2_k2p5_w1_m4"),
            .fq2_w1_m8 = try m1.function("nc_xp_fq2_k2p5_w1_m8"),
            .fq2_w1_m16 = try m1.function("nc_xp_fq2_k2p5_w1_m16"),
            .fq2_w2_m4 = try m1.function("nc_xp_fq2_k2p5_w2_m4"),
            .fq2_w2_m8 = try m1.function("nc_xp_fq2_k2p5_w2_m8"),
            .fq2_w2_m16 = try m1.function("nc_xp_fq2_k2p5_w2_m16"),
            .fq2_w1_p64 = try m2.function("nc_xp_fq2_k2p5_w1_p64"),
            .fq2_w2_p64 = try m2.function("nc_xp_fq2_k2p5_w2_p64"),
        };
    }
};

pub fn launchRotIn(f: *const Fns, s: cuda.Stream, x: u64, suh: u64, x_rot: u64, rows: u32, k: u32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, suh, x_rot }) |p| a.add(p);
    a.add(RotInArgs{ .rows = rows, .k = k, .x_stride = k });
    try cuda.launch.launch(f.rot_in, .{ .grid = .{ .x = ((k >> 7) + 3) / 4, .y = rows }, .block = .{ .x = 128 } }, s, &a);
}

pub fn launchFq2RotOut(f: *const Fns, s: cuda.Stream, sums: u64, srow: u64, svh: u64, y: u64, rows: u32, n: u32, splits: u32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ sums, srow, svh, y }) |p| a.add(p);
    a.add(RotOutArgs{ .rows = rows, .n = n, .y_stride = n, .splits = splits });
    try cuda.launch.launch(f.fq2_rot_out, .{ .grid = .{ .x = ((n >> 7) + 3) / 4, .y = rows }, .block = .{ .x = 128 } }, s, &a);
}

pub fn launchFq2Small(f: *const Fns, s: cuda.Stream, x_rot: u64, streams: u64, sums: u64, rows: u32, n: u32, k: u32, splits: u32, grid_z: u32) !void {
    const tile_b: u64 = 96;
    var a: cuda.Args = .{};
    for ([_]u64{ x_rot, streams, sums }) |p| a.add(p);
    a.add(DenseArgs{ .rows = rows, .n = n, .k = k, .splits = splits, .ks = (n / 16) * tile_b, .ns = tile_b });
    const fk = if (rows <= 4) f.fq2_k3_m4 else if (rows <= 8) f.fq2_k3_m8 else f.fq2_k3_m16;
    try cuda.launch.launch(fk, .{ .grid = .{ .x = n >> 5, .y = 1, .z = grid_z }, .block = .{ .x = 128 } }, s, &a);
}

pub fn launchFq2P64(f: *const Fns, s: cuda.Stream, x_rot: u64, streams: u64, sums: u64, rows: u32, n: u32, k: u32, splits: u32) !void {
    const tile_b: u64 = 96;
    var a: cuda.Args = .{};
    for ([_]u64{ x_rot, streams, sums }) |p| a.add(p);
    a.add(DenseArgs{ .rows = rows, .n = n, .k = k, .splits = splits, .ks = (n / 16) * tile_b, .ns = tile_b });
    try cuda.launch.launch(f.fq2_k3_p64, .{ .grid = .{ .x = n >> 7, .y = (rows + 63) / 64, .z = splits }, .block = .{ .x = 256 } }, s, &a);
}

pub fn launchFq2DenseDispatch(f: *const Fns, s: cuda.Stream, d_in: [6]u64, d_scr: [10]u64, d_out: u64, rows: u32, n: u32, k: u32) !void {
    const splits = ref.chooseSplits(n, k);
    try launchRotIn(f, s, d_in[0], d_in[1], d_scr[0], rows, k);
    if (rows > 48) {
        const strip = prefill_f32_strip / splits;
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk = @min(strip, rows - r0);
            try launchFq2P64(f, s, d_scr[0] + @as(u64, r0) * k * 2, d_in[4], d_scr[2], chunk, n, k, splits);
            try launchFq2RotOut(f, s, d_scr[2], d_in[2], d_in[3], d_out + @as(u64, r0) * n * 2, chunk, n, splits);
            r0 += chunk;
        }
        return;
    }
    var r0: u32 = 0;
    while (r0 < rows) {
        const chunk = @min(@as(u32, 16), rows - r0);
        try launchFq2Small(f, s, d_scr[0] + @as(u64, r0) * k * 2, d_in[4], d_scr[2], chunk, n, k, splits, splits);
        try launchFq2RotOut(f, s, d_scr[2], d_in[2], d_in[3], d_out + @as(u64, r0) * n * 2, chunk, n, splits);
        r0 += chunk;
    }
}

pub fn launchFq2Moe(f: *const Fns, s: cuda.Stream, is_pre: bool, d_in: [6]u64, d_scr: [10]u64, d_out: u64, rows: u32, L: u32) !void {
    const pairs: u32 = rows * @as(u32, ref.moe_topk);
    const ma = MoeArgs{
        .rows = rows,
        .latent = L,
        .max_inter = ref.moe_max_pad,
        .experts = ref.moe_e,
        .topk = ref.moe_topk,
        .e_lo = 0,
        .e_count = ref.moe_e,
        .clamp_scale = 16.0,
    };
    try launchRotIn(f, s, d_in[0], d_in[1], d_scr[0], rows, L);
    var ba: cuda.Args = .{};
    for ([_]u64{ d_in[2], d_scr[5], d_scr[6], d_scr[7], d_scr[8] }) |p| ba.add(p);
    ba.add(ma);
    try cuda.launch.launch(f.bucket, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &ba);
    if (is_pre) {
        var ga: cuda.Args = .{};
        for ([_]u64{ d_scr[0], d_scr[6], d_scr[8], d_scr[1] }) |p| ga.add(p);
        ga.add(ma);
        try cuda.launch.launch(f.gather_x, .{ .grid = .{ .x = (pairs + 3) / 4 }, .block = .{ .x = 128 } }, s, &ga);
        const max_bkt: u32 = @min(ref.moe_e + pairs / 64 + 16, pairs);
        var w1a: cuda.Args = .{};
        for ([_]u64{ d_scr[1], d_in[4], d_scr[5], d_scr[8], d_scr[3] }) |p| w1a.add(p);
        w1a.add(ma);
        try cuda.launch.launch(f.fq2_w1_p64, .{ .grid = .{ .x = (ref.moe_max_pad + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w1a);
        var w2a: cuda.Args = .{};
        for ([_]u64{ d_scr[3], d_in[4], d_scr[5], d_scr[8], d_scr[4] }) |p| w2a.add(p);
        w2a.add(ma);
        try cuda.launch.launch(f.fq2_w2_p64, .{ .grid = .{ .x = (L + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w2a);
        var ca: cuda.Args = .{};
        for ([_]u64{ d_scr[4], d_scr[7], d_in[3], d_out }) |p| ca.add(p);
        ca.add(rows);
        ca.add(L);
        ca.add(@as(u32, ref.moe_topk));
        try cuda.launch.launch(f.combine, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &ca);
    } else {
        const max_bkt: u32 = @min(ref.moe_e, pairs);
        var w1a: cuda.Args = .{};
        for ([_]u64{ d_scr[0], d_in[4], d_scr[5], d_scr[6], d_scr[8], d_scr[2] }) |p| w1a.add(p);
        w1a.add(ma);
        const fw1 = if (rows <= 4) f.fq2_w1_m4 else if (rows <= 8) f.fq2_w1_m8 else f.fq2_w1_m16;
        try cuda.launch.launch(fw1, .{ .grid = .{ .x = ref.moe_max_pad >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w1a);
        var aa: cuda.Args = .{};
        for ([_]u64{ d_scr[2], d_in[4], d_in[2], d_scr[6], d_scr[8], d_scr[3] }) |p| aa.add(p);
        aa.add(ma);
        try cuda.launch.launch(f.fq2_act_rot_in, .{ .grid = .{ .x = ((ref.moe_max_pad >> 7) + 3) / 4, .y = pairs }, .block = .{ .x = 128 } }, s, &aa);
        var w2a: cuda.Args = .{};
        for ([_]u64{ d_scr[3], d_in[4], d_scr[5], d_scr[8], d_scr[2] }) |p| w2a.add(p);
        w2a.add(ma);
        const fw2 = if (rows <= 4) f.fq2_w2_m4 else if (rows <= 8) f.fq2_w2_m8 else f.fq2_w2_m16;
        try cuda.launch.launch(fw2, .{ .grid = .{ .x = L >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w2a);
        var ca: cuda.Args = .{};
        for ([_]u64{ d_scr[2], d_in[4], d_in[2], d_scr[7], d_in[3], d_out }) |p| ca.add(p);
        ca.add(ma);
        try cuda.launch.launch(f.fq2_w2_comb, .{ .grid = .{ .x = rows, .y = L >> 7 }, .block = .{ .x = 32 } }, s, &ca);
    }
}
