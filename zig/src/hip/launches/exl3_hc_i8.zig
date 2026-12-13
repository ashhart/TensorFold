//! Opt-in gfx1201 INT8 WMMA hyper-connection launches (--policy exl3_int8=on).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

pub const max_group: usize = 4;
pub const hc_down_bn: usize = 256;
pub const hc_down_n128_bn: usize = 128;
pub const hc_up_bm: usize = 64;
pub const hc_up_bn: usize = 128;
pub const hc_down_m64_max_rows: usize = 2048;

pub const Fns = struct {
    quant_rows: Function,
    down_n128_bf16: Function,
    down_n128_f16: Function,
    down_n128_diag: Function,
    down_n256_bf16: Function,
    down_n256_f16: Function,
    down_n256_diag: Function,
    down_m64_bf16: Function,
    down_m64_f16: Function,
    down_m64_diag: Function,
    up_qact_bf16: Function,
    up_qact_f16: Function,
    up_qact_diag: Function,

    pub fn load(hc_mod: Module) Error!Fns {
        return .{
            .quant_rows = try hc_mod.function("tf_exl3_hc_quant_rows_i8"),
            .down_n128_bf16 = try hc_mod.function("tf_exl3_hc_down_i8_n128_bf16"),
            .down_n128_f16 = try hc_mod.function("tf_exl3_hc_down_i8_n128_f16"),
            .down_n128_diag = try hc_mod.function("tf_exl3_hc_down_i8_n128_diag"),
            .down_n256_bf16 = try hc_mod.function("tf_exl3_hc_down_i8_n256_bf16"),
            .down_n256_f16 = try hc_mod.function("tf_exl3_hc_down_i8_n256_f16"),
            .down_n256_diag = try hc_mod.function("tf_exl3_hc_down_i8_n256_diag"),
            .down_m64_bf16 = try hc_mod.function("tf_exl3_hc_down_i8_m64_bf16"),
            .down_m64_f16 = try hc_mod.function("tf_exl3_hc_down_i8_m64_f16"),
            .down_m64_diag = try hc_mod.function("tf_exl3_hc_down_i8_m64_diag"),
            .up_qact_bf16 = try hc_mod.function("tf_exl3_hc_up_i8_qact_bf16"),
            .up_qact_f16 = try hc_mod.function("tf_exl3_hc_up_i8_qact_f16"),
            .up_qact_diag = try hc_mod.function("tf_exl3_hc_up_i8_qact_diag"),
        };
    }
};

pub const HcQuantArgs = extern struct {
    src: u64,
    dst_q: u64,
    dst_sc: u64,
    kind: c_int,
    rows: c_int,
    k: c_int,
};

pub const HcDownI8Args = extern struct {
    h: u64,
    part_sq: u64,
    scale: u64,
    rinv_out: u64,
    w_q: u64,
    w_sc: u64,
    w_raw: u64,
    act: u64,
    act_q: u64,
    act_sc: u64,
    inject: u64,
    z_out: u64,
    kind: c_int,
    w_kind: c_int,
    m: c_int,
    streams: c_int,
    hidden: c_int,
    low: c_int,
    nb_h: c_int,
    eps: f32,
    m0: c_int,
    m_count: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub const HcUpI8Args = extern struct {
    act: u64,
    act_q: u64,
    act_sc: u64,
    w_up_q: u64,
    w_up_sc: u64,
    h: u64,
    rinv: u64,
    scale: u64,
    mixed_out: u64,
    g_out: u64,
    suh: [max_group]u64,
    xh: [max_group]u64,
    rot_count: c_int,
    kind: c_int,
    m: c_int,
    streams: c_int,
    hidden: c_int,
    low: c_int,
    m0: c_int,
    m_count: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub const HcDownI8Mode = enum { auto, n128, n256, m64 };

pub fn hcDownI8Pick(mode: HcDownI8Mode, low: usize, m_count: usize) HcDownI8Mode {
    if (low < hc_down_bn) return .n128;
    if (mode != .auto) return mode;
    return if (m_count <= hc_down_m64_max_rows) .m64 else .n256;
}

/// Quantizes [rows, k] fp16/bf16 matrix into per-128-block symmetric int8 [-127..127] + fp32 scales.
pub fn hcQuantRowsI8(l: *const Launcher, args: HcQuantArgs, s: S) Error!void {
    if (args.rows <= 0 or args.k <= 0 or @rem(args.k, 128) != 0 or (args.kind != 1 and args.kind != 2))
        return invalid("exl3 hc_quant_rows_i8");
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.k)), 128);
    const ny = cdiv(@as(usize, @intCast(args.rows)), 16);
    try l.go(l.exl3_hc.i8_hc.quant_rows, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

/// Opt-in INT8 WMMA HC down+gates (gfx1201, gated by --policy exl3_int8=on in production callers).
pub fn hcDownGatesI8(l: *const Launcher, mode: HcDownI8Mode, args: HcDownI8Args, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_down_i8");
    if (args.hidden <= 0 or @rem(args.hidden, 128) != 0 or args.low <= 0 or @rem(args.low, 128) != 0)
        return invalid("exl3 hc_down_i8 shape");
    if ((args.kind != 1 and args.kind != 2) or (args.w_kind != 1 and args.w_kind != 2)) return invalid("exl3 hc_down_i8 kind");
    const diag = args.z_out != 0;
    const eff = hcDownI8Pick(mode, @intCast(args.low), @intCast(args.m_count));
    const bm: usize = if (eff == .n256) 32 else 64;
    const bn: usize = if (eff == .n128) hc_down_n128_bn else hc_down_bn;
    const nth: usize = if (eff == .m64) 512 else 256;
    const nx = cdiv(@as(usize, @intCast(args.low)), bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), bm);
    const bf = args.kind == 2;
    const ef = l.exl3_hc.i8_hc;
    const f = switch (eff) {
        .n128 => if (diag) ef.down_n128_diag else if (bf) ef.down_n128_bf16 else ef.down_n128_f16,
        .m64 => if (diag) ef.down_m64_diag else if (bf) ef.down_m64_bf16 else ef.down_m64_f16,
        .auto, .n256 => if (diag) ef.down_n256_diag else if (bf) ef.down_n256_bf16 else ef.down_n256_f16,
    };
    var a: Args = .{};
    try a.add(args);
    try l.go(f, dim(nx, ny, 1), dim(nth, 1, 1), 0, s, &a);
}

/// Opt-in INT8 WMMA HC up+mix+rot (gfx1201, per-128 pre-quantized act_q/w_up_q, 2 WGs/CU).
pub fn hcUpMixRotI8(l: *const Launcher, args: HcUpI8Args, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_up_i8");
    if (args.hidden <= 0 or @rem(args.hidden, 128) != 0 or args.low <= 0 or @rem(args.low, 128) != 0)
        return invalid("exl3 hc_up_i8 shape");
    if (args.rot_count < 0 or args.rot_count > max_group or (args.kind != 1 and args.kind != 2))
        return invalid("exl3 hc_up_i8 kind");
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_up_bm);
    const diag = args.g_out != 0;
    const bf = args.kind == 2;
    const ef = l.exl3_hc.i8_hc;
    const f = if (diag) ef.up_qact_diag else if (bf) ef.up_qact_bf16 else ef.up_qact_f16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}
