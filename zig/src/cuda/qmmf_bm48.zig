//! 48-row MXFP8/BF16 decode tiles (BM=48), MXFP8 strided shared_down, and cc 11.0 PDL enable (all 100% bit-exact).
const std = @import("std");
const q = @import("qmmf.zig");
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;

pub const env = "TF_THOR_QMMF_BM48";
pub const pdl_env = "TF_THOR_QMMF_PDL";
pub const shared_mx_env = "TF_THOR_SHARED_MX";

pub const shared_mx_symbols = [5][:0]const u8{
    "tf_qmmf_shared_mx16_half", "tf_qmmf_shared_mx16", "tf_qmmf_shared_mx32", "tf_qmmf_shared_mx48", "tf_qmmf_shared_mx64",
};

/// Holds the 12 BM=48 kernels plus optional MXFP8 strided shared_down kernels (avoids growing qmmf.zig).
pub const Set = struct {
    fns: [2][2][3]Function,
    has_bm48: bool = false,
    shared_mx: ?[5]Function = null,
};

fn envOn(name: [:0]const u8) bool {
    const v = std.c.getenv(name) orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

pub fn enabled() bool {
    return envOn(env);
}

pub fn symbol(comptime mode: q.Mode, comptime cluster: bool, comptime fused: bool, comptime wide: bool) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi48ELi64ELi1ELi4ELi4ELb{d}ELb{d}ELb{d}" ++
        "EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), @intFromBool(wide), @intFromBool(cluster), @intFromBool(fused) });
}

/// Load BM=48, MXFP8 strided shared_down, and enable Blackwell PDL on cc 11.0 (all kill-switched and bit-exact).
pub fn apply(l: *q.Lane, d: *const Driver) void {
    const cap = d.currentCapability() catch 0;
    if (cap == 110 and envOn(pdl_env)) l.pdl = true;
    var set: Set = .{ .fns = undefined };
    if (enabled()) blk: {
        inline for (.{ q.Mode.mxfp8, q.Mode.bf16 }, 0..) |mode, mi| {
            const sm = q.sharedBytes(mode, 48);
            inline for (.{ false, true }, 0..) |wide, oi| {
                inline for (.{ .{ false, false }, .{ true, false }, .{ false, true } }, 0..) |cf, ci| {
                    const f = l.mod.function(symbol(mode, cf[0], cf[1], wide)) catch break :blk;
                    f.allowDynamicShared(sm) catch break :blk;
                    set.fns[mi][oi][ci] = f;
                }
            }
        }
        set.has_bm48 = true;
    }
    if (envOn(shared_mx_env)) blk2: {
        var smx: [5]Function = undefined;
        const sms = [5]u32{ q.halfShared(.mxfp8), q.sharedBytes(.mxfp8, 16), q.sharedBytes(.mxfp8, 32), q.sharedBytes(.mxfp8, 48), q.sharedBytes(.mxfp8, 64) };
        for (shared_mx_symbols, sms, &smx) |name, sm, *dst| {
            dst.* = l.mod.function(name) catch break :blk2;
            dst.allowDynamicShared(sm) catch break :blk2;
        }
        set.shared_mx = smx;
    }
    if (set.has_bm48 or set.shared_mx != null) l.bm48 = set;
}

pub fn hasBm48(s: ?Set) bool {
    return if (s) |x| x.has_bm48 else false;
}

pub fn pick(set: Set, hm: usize, out: q.Out, cluster: bool, fs: bool) Function {
    const ci: usize = if (fs) 2 else @intFromBool(cluster);
    return set.fns[hm][@backingInt(out)][ci];
}

test "bm48 symbols and shared bytes match qmmf.cu Tile<MODE, 48, 64, 1, 4, 4>" {
    const t = std.testing;
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi48ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.mxfp8, false, false, false));
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi48ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.mxfp8, false, true, true));
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi4ELi48ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.bf16, true, false, true));
    try t.expectEqual(@as(u32, 41472), q.sharedBytes(.mxfp8, 48));
    try t.expectEqual(@as(u32, 57344), q.sharedBytes(.bf16, 48));
}
