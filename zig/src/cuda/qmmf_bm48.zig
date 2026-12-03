//! 48-row MXFP8 and BF16 decode tiles (qmmf.cu BM=48): identical m16n8k16 sums and slice order as BM=64, avoiding
//! 25-44% padded row work on M in 33..48 concurrent verify windows. On by default; TF_THOR_QMMF_BM48=0 keeps BM=64.
const std = @import("std");
const q = @import("qmmf.zig");
const Function = @import("module.zig").Function;

pub const env = "TF_THOR_QMMF_BM48";
/// Per mode (MXFP8, BF16), Out (.bf16, .f32), then plain / cluster / fused.
pub const Set = [2][2][3]Function;

pub fn enabled() bool {
    const v = std.c.getenv(env) orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

pub fn symbol(comptime mode: q.Mode, comptime cluster: bool, comptime fused: bool, comptime wide: bool) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi48ELi64ELi1ELi4ELi4ELb{d}ELb{d}ELb{d}" ++
        "EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), @intFromBool(wide), @intFromBool(cluster), @intFromBool(fused) });
}

/// Load the 12 BM=48 instances from qmmf's module when enabled (returns null if disabled or absent from an older cubin).
pub fn apply(l: *q.Lane) void {
    if (!enabled()) return;
    var set: Set = undefined;
    inline for (.{ q.Mode.mxfp8, q.Mode.bf16 }, 0..) |mode, mi| {
        const sm = q.sharedBytes(mode, 48);
        inline for (.{ false, true }, 0..) |wide, oi| {
            inline for (.{ .{ false, false }, .{ true, false }, .{ false, true } }, 0..) |cf, ci| {
                const f = l.mod.function(symbol(mode, cf[0], cf[1], wide)) catch return;
                f.allowDynamicShared(sm) catch return;
                set[mi][oi][ci] = f;
            }
        }
    }
    l.bm48 = set;
}

pub fn pick(set: Set, hm: usize, out: q.Out, cluster: bool, fs: bool) Function {
    const ci: usize = if (fs) 2 else @intFromBool(cluster);
    return set[hm][@backingInt(out)][ci];
}

test "bm48 symbols and shared bytes match qmmf.cu Tile<MODE, 48, 64, 1, 4, 4>" {
    const t = std.testing;
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi48ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.mxfp8, false, false, false));
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi48ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.mxfp8, false, true, true));
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi4ELi48ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.bf16, true, false, true));
    try t.expectEqual(@as(u32, 41472), q.sharedBytes(.mxfp8, 48));
    try t.expectEqual(@as(u32, 57344), q.sharedBytes(.bf16, 48));
}
