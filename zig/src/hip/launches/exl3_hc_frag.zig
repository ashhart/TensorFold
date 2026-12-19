//! Short-prompt gfx12 HC down: one wave per 16x16 output, for the latency-bound tail chunks of a prefill.

const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const caps = @import("../caps.zig");
const kernels = @import("../kernels.zig");
const util = @import("util.zig");
const HcDownArgs = @import("exl3_hc.zig").HcDownArgs;

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;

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

/// The tile's ring takes 128-column K steps and its LDS holds the whole norm scale (8192 floats).
pub fn use(args: HcDownArgs) bool {
    const wide: usize = @intCast(args.streams * args.hidden);
    const rows: usize = @intCast(args.m_count);
    return wmma12 and rows < max_rows and wide % 128 == 0 and wide <= 8192;
}

/// One 4-wave block per 4 outputs of a 16-row slab; the inject columns are the last output when present.
pub fn launch(l: *const Launcher, w_kind: c_int, args: HcDownArgs, s: S) Error!void {
    var a: Args = .{};
    try a.add(args);
    const outs = cdiv(@as(usize, @intCast(args.low)), 16) + @intFromBool(args.inject != 0);
    const f = if (w_kind == 1) l.exl3_hc.down_frag.f16 else l.exl3_hc.down_frag.bf16;
    try l.go(f, dim(cdiv(outs, 4), cdiv(@as(usize, @intCast(args.m_count)), 16), 1), dim(128, 1, 1), 0, s, &a);
}
