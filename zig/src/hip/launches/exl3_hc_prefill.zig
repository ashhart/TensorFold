//! Prefill gfx12 2-WG/CU HC up+mix+rot launchers (F16 weights, BF16 act, 4 streams, replacing w12 on prefill).

const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const caps = @import("../caps.zig");
const kernels = @import("../kernels.zig");
const util = @import("util.zig");
const fus = @import("exl3_hc.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;

const wmma12 = if (caps.Caps.of(kernels.arch)) |c| c.matrix == .wmma12 else false;

pub const Fns = struct {
    down_f16: Function,
    up_f16: Function,
    up_fp8_f16: Function,
    embed_sq: Function,

    pub fn load(hc_mod: Module) Error!Fns {
        return .{
            .down_f16 = try hc_mod.function("tf_exl3_hc_down_gates_w12p_f16"),
            .up_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12p_f16"),
            .up_fp8_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12p_fp8_f16"),
            .embed_sq = try hc_mod.function("tf_exl3_hc_embed_sq"),
        };
    }
};

pub fn useDown(w_kind: c_int, args: fus.HcDownArgs) bool {
    return wmma12 and w_kind == 1 and args.h_row_stride > 0 and args.m_count >= fus.hc_down_wide_min_rows and
        args.low > fus.hc_down_n128_bn and args.hidden > 0 and @rem(args.hidden, 64) == 0;
}

pub fn launchDown(l: *const Launcher, args: fus.HcDownArgs, s: S) Error!void {
    var a: Args = .{};
    try a.add(args);
    const nx = cdiv(@as(usize, @intCast(args.low)), fus.hc_down_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), fus.hc_down_bm);
    try l.go(l.exl3_hc.prefill.down_f16, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn useUp(w_kind: c_int, kind: c_int, streams: c_int, hidden: c_int, low: c_int) bool {
    return wmma12 and w_kind == 1 and kind == 2 and streams == 4 and
        hidden > 0 and @rem(hidden, 128) == 0 and low > 0 and @rem(low, 64) == 0;
}

pub fn launchUp(l: *const Launcher, args: fus.HcUpMixRotArgs, s: S) Error!void {
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), fus.hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), fus.hc_up_bm);
    try l.go(l.exl3_hc.prefill.up_f16, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn launchUpFp8(l: *const Launcher, args: fus.HcUpMixRotFp8Args, s: S) Error!void {
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), fus.hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), fus.hc_up_bm);
    try l.go(l.exl3_hc.prefill.up_fp8_f16, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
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
    const nb_h = hidden / 128;
    const slice = @max(1, 32768 / @max(1, nb_h));
    var r: usize = 0;
    while (r < rows) : (r += slice) {
        var a: Args = .{};
        inline for (.{ table, ids, h, part_sq }) |addr| try a.add(addr);
        inline for (.{ streams, hidden, layout.row_stride, layout.stream_stride, r }) |size| {
            try a.add(@as(c_int, @intCast(size)));
        }
        try l.go(l.exl3_hc.prefill.embed_sq, dim(cdiv(nb_h, 4), @min(slice, rows - r), 1), dim(128, 1, 1), 0, s, &a);
    }
}
