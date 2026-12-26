//! Prefill gfx12 2-WG/CU HC down/up+mix+rot and embed_sq launchers (F16 weights, exact BF16 activations).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const caps = @import("../caps.zig");
const kernels = @import("../kernels.zig");
const launch = @import("../launch.zig");
const util = @import("util.zig");
const fus = @import("exl3_hc.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const most_yz: usize = launch.most_yz;

fn invalid(what: []const u8) Error {
    return if (@import("builtin").is_test) error.Invalid else util.invalid(what);
}

const wmma12 = if (caps.Caps.of(kernels.arch)) |c| c.matrix == .wmma12 else false;

pub const Fns = struct {
    down_f16: Function,
    up_f16: Function,
    embed_sq: Function,

    pub fn load(hc_mod: Module) Error!Fns {
        return .{
            .down_f16 = try hc_mod.function("tf_exl3_hc_down_gates_w12p_f16"),
            .up_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12p_f16"),
            .embed_sq = try hc_mod.function("tf_exl3_hc_embed_sq"),
        };
    }
};

pub fn useDown(w_kind: c_int, args: fus.HcDownArgs) bool {
    return wmma12 and w_kind == 1 and args.h_row_stride > 0 and args.m_count >= fus.hc_down_wide_min_rows and
        args.low > fus.hc_down_n128_bn and args.hidden > 0 and @rem(args.hidden, 64) == 0;
}

pub fn launchDown(l: *const Launcher, args: fus.HcDownArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 hc_down_w12p arch");
    if (!fus.validHcDown(1, args) or @rem(args.hidden, 64) != 0) return invalid("exl3 hc_down_w12p");
    const ny = cdiv(@as(usize, @intCast(args.m_count)), fus.hc_down_bm);
    if (ny > most_yz) return invalid("exl3 hc_down_w12p grid");
    var a: Args = .{};
    try a.add(args);
    const nx = cdiv(@as(usize, @intCast(args.low)), fus.hc_down_bn);
    try l.go(l.exl3_hc.prefill.down_f16, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn useUp(w_kind: c_int, kind: c_int, streams: c_int, hidden: c_int, low: c_int) bool {
    return wmma12 and w_kind == 1 and kind == 2 and streams == 4 and
        hidden > 0 and @rem(hidden, 128) == 0 and low > 0 and @rem(low, 64) == 0;
}

pub fn launchUp(l: *const Launcher, args: fus.HcUpMixRotArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 hc_up_w12p arch");
    if (!fus.validHcUp(1, args) or args.kind != 2 or args.streams != 4 or @rem(args.low, 64) != 0)
        return invalid("exl3 hc_up_w12p");
    const ny = cdiv(@as(usize, @intCast(args.m_count)), fus.hc_up_bm);
    if (ny > most_yz) return invalid("exl3 hc_up_w12p grid");
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), fus.hc_up_bn);
    try l.go(l.exl3_hc.prefill.up_f16, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

/// L2-striped HC pre-block: interleaves (hcDownGates, hcUpMixRot) on `stripe` rows so 4-stream h stays hot in L2.
pub fn hcPreStriped(
    l: *const Launcher,
    w_kind: c_int,
    down: fus.HcDownArgs,
    up: fus.HcUpMixRotArgs,
    stripe: usize,
    s: S,
) Error!usize {
    if (stripe == 0) return invalid("exl3 hc_pre_striped stripe");
    if (!fus.validHcDown(w_kind, down) or !fus.validHcUp(w_kind, up)) return invalid("exl3 hc_pre_striped");
    if (down.m0 != up.m0 or down.m_count != up.m_count) return invalid("exl3 hc_pre_striped window");
    const step = @max(fus.hc_down_bm, cdiv(stripe, fus.hc_down_bm) * fus.hc_down_bm);
    const m_total: usize = @intCast(down.m_count);
    var launches: usize = 0;
    var r: usize = @intCast(down.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += step) {
        const cur_m = @min(step, r_end - r);
        var d = down;
        d.m0 = @intCast(r);
        d.m_count = @intCast(cur_m);
        try fus.hcDownGates(l, w_kind, d, s);
        var u = up;
        u.m0 = @intCast(r);
        u.m_count = @intCast(cur_m);
        try fus.hcUpMixRot(l, w_kind, u, s);
        launches += 2;
    }
    return launches;
}

pub fn embedSq(
    l: *const Launcher,
    table: u64,
    ids: u64,
    h: u64,
    part_sq: u64,
    rows: usize,
    streams: usize,
    hidden: usize,
    layout: fus.HcLayout,
    s: S,
) Error!void {
    if (table == 0 or ids == 0 or h == 0 or part_sq == 0) return invalid("exl3 hc_embed_sq ptr");
    if (table % 8 != 0 or ids % 4 != 0 or h % 8 != 0 or part_sq % 4 != 0) return invalid("exl3 hc_embed_sq align");
    if (rows == 0 or streams == 0 or streams > 8 or hidden == 0 or hidden % 128 != 0)
        return invalid("exl3 hc_embed_sq shape");
    const row_stride = layout.rowStride(streams, hidden);
    const stream_stride = layout.streamStride(hidden);
    if (row_stride < hidden or row_stride % 4 != 0 or stream_stride % 4 != 0) return invalid("exl3 hc_embed_sq stride");
    if (streams > 1 and stream_stride < hidden) return invalid("exl3 hc_embed_sq stride");
    _ = std.math.cast(c_int, rows) orelse return invalid("exl3 hc_embed_sq rows");
    const streams_i = std.math.cast(c_int, streams) orelse return invalid("exl3 hc_embed_sq streams");
    const hidden_i = std.math.cast(c_int, hidden) orelse return invalid("exl3 hc_embed_sq hidden");
    const rs_i = std.math.cast(c_int, row_stride) orelse return invalid("exl3 hc_embed_sq stride");
    const ss_i = std.math.cast(c_int, stream_stride) orelse return invalid("exl3 hc_embed_sq stride");
    const nb_1k: usize = @min(hidden, 1024) / 128;
    const slice = @min(most_yz, @max(1, 32768 / @max(1, nb_1k)));
    var r: usize = 0;
    while (r < rows) : (r += slice) {
        var a: Args = .{};
        inline for (.{ table, ids, h, part_sq }) |addr| try a.add(addr);
        inline for (.{ streams_i, hidden_i, rs_i, ss_i, @as(c_int, @intCast(r)) }) |size| try a.add(size);
        try l.go(l.exl3_hc.prefill.embed_sq, dim(cdiv(nb_1k, 4), @min(slice, rows - r), 1), dim(128, 1, 1), 0, s, &a);
    }
}
