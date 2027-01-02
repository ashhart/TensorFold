//! CUDA launch helpers for NemoChonk EXL3 dense and pruned MoE kernel contracts.
const std = @import("std");
const cuda = @import("cuda");
const ref = @import("contract_nemochonk_exl3_ref.zig");

pub const RotInArgs = extern struct { rows: u32, k: u32, x_stride: u32, pad: u32 = 0 };
pub const RotOutArgs = extern struct { rows: u32, n: u32, y_stride: u32, splits: u32 };
pub const Relu2RotArgs = extern struct { rows: u32, n: u32, splits: u32, pad: u32 = 0, clamp_scale: f32 };
pub const DenseArgs = extern struct { rows: u32, n: u32, k: u32, splits: u32, ks: u64, ns: u64 };
pub const MoeExpert = extern struct {
    w1_tr: u64,
    w2_tr: u64,
    w1_svh: u64,
    w2_suh: u64,
    w2_svh: u64,
    active_i: u32,
    padded_i: u32,
    w1_ns: u64,
    w2_ns: u64,
};
pub const MoeArgs = extern struct {
    rows: u32,
    latent: u32,
    max_inter: u32,
    experts: u32,
    topk: u32,
    e_lo: u32,
    e_count: u32,
    clamp_scale: f32,
};

pub const prefill_f32_strip: u32 = 1024;

pub const Fns = struct {
    rot_in: cuda.Function,
    rot_out: cuda.Function,
    relu2_rot: cuda.Function,
    k6_p64: cuda.Function,
    k4_p64: cuda.Function,
    k3_p64: cuda.Function,
    k6_m4: cuda.Function,
    k6_m8: cuda.Function,
    k6_m16: cuda.Function,
    k4_m4: cuda.Function,
    k4_m8: cuda.Function,
    k4_m16: cuda.Function,
    k3_m4: cuda.Function,
    k3_m8: cuda.Function,
    k3_m16: cuda.Function,
    bucket: cuda.Function,
    gather_x: cuda.Function,
    act_rot_in: cuda.Function,
    combine: cuda.Function,
    w2_comb: cuda.Function,
    w1_m4: cuda.Function,
    w1_m8: cuda.Function,
    w1_m16: cuda.Function,
    w2_m4: cuda.Function,
    w2_m8: cuda.Function,
    w2_m16: cuda.Function,
    k3p5_w1_m4: cuda.Function,
    k3p5_w1_m8: cuda.Function,
    k3p5_w1_m16: cuda.Function,
    k3p5_w2_m4: cuda.Function,
    k3p5_w2_m8: cuda.Function,
    k3p5_w2_m16: cuda.Function,
    k3_w1_m4: cuda.Function,
    k3_w1_m8: cuda.Function,
    k3_w1_m16: cuda.Function,
    k3_w2_m4: cuda.Function,
    k3_w2_m8: cuda.Function,
    k3_w2_m16: cuda.Function,
    k2p5_w1_m4: cuda.Function,
    k2p5_w1_m8: cuda.Function,
    k2p5_w1_m16: cuda.Function,
    k2p5_w2_m4: cuda.Function,
    k2p5_w2_m8: cuda.Function,
    k2p5_w2_m16: cuda.Function,
    w1_p64: cuda.Function,
    w2_p64: cuda.Function,
    k3p5_w1_p64: cuda.Function,
    k3p5_w2_p64: cuda.Function,
    k3_w1_p64: cuda.Function,
    k3_w2_p64: cuda.Function,
    k2p5_w1_p64: cuda.Function,
    k2p5_w2_p64: cuda.Function,
    rms_norm: cuda.Function,

    pub fn load(m0: cuda.Module, m1: cuda.Module, m2: cuda.Module) !Fns {
        return .{
            .rot_in = try m0.function("nc_exl3_rot_in"),
            .rot_out = try m0.function("nc_exl3_rot_out"),
            .relu2_rot = try m0.function("nc_exl3_rot_out_relu2_rot_in"),
            .k6_p64 = try m0.function("nc_exl3_k6_p64"),
            .k4_p64 = try m0.function("nc_exl3_k4_p64"),
            .k3_p64 = try m0.function("nc_exl3_k3_p64"),
            .k6_m4 = try m0.function("nc_exl3_k6_small_m4"),
            .k6_m8 = try m0.function("nc_exl3_k6_small_m8"),
            .k6_m16 = try m0.function("nc_exl3_k6_small"),
            .k4_m4 = try m0.function("nc_exl3_k4_small_m4"),
            .k4_m8 = try m0.function("nc_exl3_k4_small_m8"),
            .k4_m16 = try m0.function("nc_exl3_k4_small"),
            .k3_m4 = try m0.function("nc_exl3_k3_small_m4"),
            .k3_m8 = try m0.function("nc_exl3_k3_small_m8"),
            .k3_m16 = try m0.function("nc_exl3_k3_small"),
            .bucket = try m1.function("nc_xp_exl3_bucket"),
            .gather_x = try m1.function("nc_xp_exl3_gather_x"),
            .act_rot_in = try m1.function("nc_xp_exl3_act_rot_in"),
            .combine = try m1.function("nc_xp_exl3_combine_local"),
            .w2_comb = try m1.function("nc_xp_exl3_w2_out_combine"),
            .w1_m4 = try m1.function("nc_xp_exl3_w1_m4"),
            .w1_m8 = try m1.function("nc_xp_exl3_w1_m8"),
            .w1_m16 = try m1.function("nc_xp_exl3_w1_m16"),
            .w2_m4 = try m1.function("nc_xp_exl3_w2_m4"),
            .w2_m8 = try m1.function("nc_xp_exl3_w2_m8"),
            .w2_m16 = try m1.function("nc_xp_exl3_w2_m16"),
            .k3p5_w1_m4 = try m1.function("nc_xp_exl3_k3p5_w1_m4"),
            .k3p5_w1_m8 = try m1.function("nc_xp_exl3_k3p5_w1_m8"),
            .k3p5_w1_m16 = try m1.function("nc_xp_exl3_k3p5_w1_m16"),
            .k3p5_w2_m4 = try m1.function("nc_xp_exl3_k3p5_w2_m4"),
            .k3p5_w2_m8 = try m1.function("nc_xp_exl3_k3p5_w2_m8"),
            .k3p5_w2_m16 = try m1.function("nc_xp_exl3_k3p5_w2_m16"),
            .k3_w1_m4 = try m1.function("nc_xp_exl3_k3_w1_m4"),
            .k3_w1_m8 = try m1.function("nc_xp_exl3_k3_w1_m8"),
            .k3_w1_m16 = try m1.function("nc_xp_exl3_k3_w1_m16"),
            .k3_w2_m4 = try m1.function("nc_xp_exl3_k3_w2_m4"),
            .k3_w2_m8 = try m1.function("nc_xp_exl3_k3_w2_m8"),
            .k3_w2_m16 = try m1.function("nc_xp_exl3_k3_w2_m16"),
            .k2p5_w1_m4 = try m1.function("nc_xp_exl3_k2p5_w1_m4"),
            .k2p5_w1_m8 = try m1.function("nc_xp_exl3_k2p5_w1_m8"),
            .k2p5_w1_m16 = try m1.function("nc_xp_exl3_k2p5_w1_m16"),
            .k2p5_w2_m4 = try m1.function("nc_xp_exl3_k2p5_w2_m4"),
            .k2p5_w2_m8 = try m1.function("nc_xp_exl3_k2p5_w2_m8"),
            .k2p5_w2_m16 = try m1.function("nc_xp_exl3_k2p5_w2_m16"),
            .w1_p64 = try m2.function("nc_xp_exl3_w1_p64"),
            .w2_p64 = try m2.function("nc_xp_exl3_w2_p64"),
            .k3p5_w1_p64 = try m2.function("nc_xp_exl3_k3p5_w1_p64"),
            .k3p5_w2_p64 = try m2.function("nc_xp_exl3_k3p5_w2_p64"),
            .k3_w1_p64 = try m2.function("nc_xp_exl3_k3_w1_p64"),
            .k3_w2_p64 = try m2.function("nc_xp_exl3_k3_w2_p64"),
            .k2p5_w1_p64 = try m2.function("nc_xp_exl3_k2p5_w1_p64"),
            .k2p5_w2_p64 = try m2.function("nc_xp_exl3_k2p5_w2_p64"),
            .rms_norm = try m1.function("nc_rms_norm_f32_to_bf16"),
        };
    }
};

pub fn launchRotIn(f: *const Fns, s: cuda.Stream, x: u64, suh: u64, x_rot: u64, rows: u32, k: u32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, suh, x_rot }) |p| a.add(p);
    a.add(RotInArgs{ .rows = rows, .k = k, .x_stride = k });
    try cuda.launch.launch(f.rot_in, .{ .grid = .{ .x = ((k >> 7) + 3) / 4, .y = rows }, .block = .{ .x = 128 } }, s, &a);
}

pub fn launchRotOut(f: *const Fns, s: cuda.Stream, sums: u64, svh: u64, y: u64, rows: u32, n: u32, splits: u32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ sums, svh, y }) |p| a.add(p);
    a.add(RotOutArgs{ .rows = rows, .n = n, .y_stride = n, .splits = splits });
    try cuda.launch.launch(f.rot_out, .{ .grid = .{ .x = ((n >> 7) + 3) / 4, .y = rows }, .block = .{ .x = 128 } }, s, &a);
}

pub fn launchSmall(f: *const Fns, s: cuda.Stream, bits: u8, x_rot: u64, trellis: u64, sums: u64, rows: u32, n: u32, k: u32, splits: u32, grid_z: u32) !void {
    const tile_b: u64 = ref.tileWordsOf(bits) * 2;
    var a: cuda.Args = .{};
    for ([_]u64{ x_rot, trellis, sums }) |p| a.add(p);
    a.add(DenseArgs{ .rows = rows, .n = n, .k = k, .splits = splits, .ks = (n / 16) * tile_b, .ns = tile_b });
    const fk = switch (bits) {
        6 => if (rows <= 4) f.k6_m4 else if (rows <= 8) f.k6_m8 else f.k6_m16,
        3 => if (rows <= 4) f.k3_m4 else if (rows <= 8) f.k3_m8 else f.k3_m16,
        4 => if (rows <= 4) f.k4_m4 else if (rows <= 8) f.k4_m8 else f.k4_m16,
        else => unreachable,
    };
    try cuda.launch.launch(fk, .{ .grid = .{ .x = n >> 5, .y = 1, .z = grid_z }, .block = .{ .x = 128 } }, s, &a);
}

pub fn launchP64(f: *const Fns, s: cuda.Stream, bits: u8, x_rot: u64, trellis: u64, sums: u64, rows: u32, n: u32, k: u32, splits: u32) !void {
    const tile_b: u64 = ref.tileWordsOf(bits) * 2;
    var a: cuda.Args = .{};
    for ([_]u64{ x_rot, trellis, sums }) |p| a.add(p);
    a.add(DenseArgs{ .rows = rows, .n = n, .k = k, .splits = splits, .ks = (n / 16) * tile_b, .ns = tile_b });
    const fk = switch (bits) {
        6 => f.k6_p64,
        3 => f.k3_p64,
        4 => f.k4_p64,
        else => unreachable,
    };
    try cuda.launch.launch(fk, .{ .grid = .{ .x = n >> 7, .y = (rows + 63) / 64, .z = splits }, .block = .{ .x = 256 } }, s, &a);
}

pub fn launchDenseP64(f: *const Fns, s: cuda.Stream, bits: u8, d_in: [6]u64, d_scr: [10]u64, d_out: u64, rows: u32, n: u32, k: u32, drop_tail: bool) !void {
    const splits = ref.chooseSplits(n, k);
    const strip = prefill_f32_strip / splits;
    try launchRotIn(f, s, d_in[0], d_in[1], d_scr[0], rows, k);
    var r0: u32 = 0;
    while (r0 < rows) {
        const chunk = @min(strip, rows - r0);
        const x_ptr = d_scr[0] + @as(u64, r0) * k * 2;
        try launchP64(f, s, bits, x_ptr, d_in[3], d_scr[2], chunk, n, k, splits);
        const emit = if (drop_tail and chunk >= 8) (chunk & ~@as(u32, 7)) else chunk;
        try launchRotOut(f, s, d_scr[2], d_in[2], d_out + @as(u64, r0) * n * 2, emit, n, splits);
        r0 += chunk;
    }
}

pub fn launchDenseDispatch(f: *const Fns, s: cuda.Stream, bits: u8, d_in: [6]u64, d_scr: [10]u64, d_out: u64, rows: u32, n: u32, k: u32) !void {
    if (rows > 48) {
        try launchDenseP64(f, s, bits, d_in, d_scr, d_out, rows, n, k, false);
        return;
    }
    try launchRotIn(f, s, d_in[0], d_in[1], d_scr[0], rows, k);
    const splits = ref.chooseSplits(n, k);
    var r0: u32 = 0;
    while (r0 < rows) {
        const chunk = @min(@as(u32, 16), rows - r0);
        try launchSmall(f, s, bits, d_scr[0] + @as(u64, r0) * k * 2, d_in[3], d_scr[2], chunk, n, k, splits, splits);
        try launchRotOut(f, s, d_scr[2], d_in[2], d_out + @as(u64, r0) * n * 2, chunk, n, splits);
        r0 += chunk;
    }
}

pub fn launchMoe(f: *const Fns, s: cuda.Stream, bits: u8, is_pre: bool, d_in: [6]u64, d_scr: [10]u64, d_out: u64, rows: u32, L: u32) !void {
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
        const fw1_p = switch (bits) {
            25 => f.k2p5_w1_p64,
            3 => f.k3_w1_p64,
            35 => f.k3p5_w1_p64,
            4 => f.w1_p64,
            else => unreachable,
        };
        try cuda.launch.launch(fw1_p, .{ .grid = .{ .x = (ref.moe_max_pad + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w1a);
        var w2a: cuda.Args = .{};
        for ([_]u64{ d_scr[3], d_in[4], d_scr[5], d_scr[8], d_scr[4] }) |p| w2a.add(p);
        w2a.add(ma);
        const fw2_p = switch (bits) {
            25 => f.k2p5_w2_p64,
            3 => f.k3_w2_p64,
            35 => f.k3p5_w2_p64,
            4 => f.w2_p64,
            else => unreachable,
        };
        try cuda.launch.launch(fw2_p, .{ .grid = .{ .x = (L + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w2a);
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
        const fw1 = switch (bits) {
            25 => if (rows <= 4) f.k2p5_w1_m4 else if (rows <= 8) f.k2p5_w1_m8 else f.k2p5_w1_m16,
            3 => if (rows <= 4) f.k3_w1_m4 else if (rows <= 8) f.k3_w1_m8 else f.k3_w1_m16,
            35 => if (rows <= 4) f.k3p5_w1_m4 else if (rows <= 8) f.k3p5_w1_m8 else f.k3p5_w1_m16,
            4 => if (rows <= 4) f.w1_m4 else if (rows <= 8) f.w1_m8 else f.w1_m16,
            else => unreachable,
        };
        try cuda.launch.launch(fw1, .{ .grid = .{ .x = ref.moe_max_pad >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w1a);
        var aa: cuda.Args = .{};
        for ([_]u64{ d_scr[2], d_in[4], d_in[2], d_scr[6], d_scr[8], d_scr[3] }) |p| aa.add(p);
        aa.add(ma);
        try cuda.launch.launch(f.act_rot_in, .{ .grid = .{ .x = ((ref.moe_max_pad >> 7) + 3) / 4, .y = pairs }, .block = .{ .x = 128 } }, s, &aa);
        var w2a: cuda.Args = .{};
        for ([_]u64{ d_scr[3], d_in[4], d_scr[5], d_scr[8], d_scr[2] }) |p| w2a.add(p);
        w2a.add(ma);
        const fw2 = switch (bits) {
            25 => if (rows <= 4) f.k2p5_w2_m4 else if (rows <= 8) f.k2p5_w2_m8 else f.k2p5_w2_m16,
            3 => if (rows <= 4) f.k3_w2_m4 else if (rows <= 8) f.k3_w2_m8 else f.k3_w2_m16,
            35 => if (rows <= 4) f.k3p5_w2_m4 else if (rows <= 8) f.k3p5_w2_m8 else f.k3p5_w2_m16,
            4 => if (rows <= 4) f.w2_m4 else if (rows <= 8) f.w2_m8 else f.w2_m16,
            else => unreachable,
        };
        try cuda.launch.launch(fw2, .{ .grid = .{ .x = L >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w2a);
        var ca: cuda.Args = .{};
        for ([_]u64{ d_scr[2], d_in[4], d_in[2], d_scr[7], d_in[3], d_out }) |p| ca.add(p);
        ca.add(ma);
        try cuda.launch.launch(f.w2_comb, .{ .grid = .{ .x = rows, .y = L >> 7 }, .block = .{ .x = 32 } }, s, &ca);
    }
}
