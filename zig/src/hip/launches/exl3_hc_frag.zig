//! Short-prompt gfx12 HC down: one wave per 16x16 output, for the latency-bound tail chunks of a prefill.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const caps = @import("../caps.zig");
const kernels = @import("../kernels.zig");
const launch_mod = @import("../launch.zig");
const util = @import("util.zig");
const fus = @import("exl3_hc.zig");
const HcDownArgs = fus.HcDownArgs;

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const most_yz: usize = launch_mod.most_yz;

fn invalid(what: []const u8) Error {
    return if (@import("builtin").is_test) error.Invalid else util.invalid(what);
}

/// Prompts below this many rows take the frag tile; from here up the 64x128 tile fills the card.
pub const max_rows: usize = 512;
const wmma12 = if (caps.Caps.of(kernels.arch)) |c| c.matrix == .wmma12 else false;

pub const Fns = struct {
    f16: Function,
    bf16: Function,

    pub fn load(hc_mod: Module) Error!Fns {
        return .{
            .f16 = try hc_mod.function("tf_exl3_hc_down_gates_w12f_f16"),
            .bf16 = try hc_mod.function("tf_exl3_hc_down_gates_w12f_bf16"),
        };
    }
};

fn checkedWide(args: HcDownArgs) ?usize {
    if (args.streams <= 0 or args.hidden <= 0) return null;
    const wide = std.math.mul(i64, args.streams, args.hidden) catch return null;
    if (wide <= 0 or wide > 8192 or @rem(wide, 128) != 0) return null;
    return @intCast(wide);
}

/// The tile's ring takes 128-column K steps and its LDS holds the whole norm scale (8192 floats).
pub fn use(args: HcDownArgs) bool {
    if (!wmma12 or args.m_count <= 0) return false;
    const rows: usize = @intCast(args.m_count);
    return rows < max_rows and checkedWide(args) != null;
}

/// One 4-wave block per 4 outputs of a 16-row slab; the inject columns are the last output when present.
pub fn launch(l: *const Launcher, w_kind: c_int, args: HcDownArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 hc_down_frag arch");
    if (!fus.validHcDown(w_kind, args) or checkedWide(args) == null) return invalid("exl3 hc_down_frag");
    const ny = cdiv(@as(usize, @intCast(args.m_count)), 16);
    if (ny > most_yz) return invalid("exl3 hc_down_frag grid");
    var a: Args = .{};
    try a.add(args);
    const outs = cdiv(@as(usize, @intCast(args.low)), 16) + @intFromBool(args.inject != 0);
    const f = if (w_kind == 1) l.exl3_hc.down_frag.f16 else l.exl3_hc.down_frag.bf16;
    try l.go(f, dim(cdiv(outs, 4), ny, 1), dim(128, 1, 1), 0, s, &a);
}
