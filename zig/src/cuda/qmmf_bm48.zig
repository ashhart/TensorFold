//! 48-row MXFP8/BF16 decode tiles (BM=48), MXFP8 strided shared_down, BN=32 fused decode, unclustered HC down slices, and cc 11.0 PDL (all bit-exact).
const std = @import("std");
const q = @import("qmmf.zig");
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;

pub const env = "TF_THOR_QMMF_BM48";
pub const pdl_env = "TF_THOR_QMMF_PDL";
pub const shared_mx_env = "TF_THOR_SHARED_MX";
pub const fuse_half_env = "TF_THOR_FUSE_HALF";
pub const hc_uncluster_env = "TF_THOR_HC_UNCLUSTER";

pub const shared_mx_symbols = [5][:0]const u8{
    "tf_qmmf_shared_mx16_half", "tf_qmmf_shared_mx16", "tf_qmmf_shared_mx32", "tf_qmmf_shared_mx48", "tf_qmmf_shared_mx64",
};

/// Holds BM=48, MXFP8 strided shared_down, BN=32 fused decode, and cc 11.0 unclustered HC down flag (keeps qmmf.zig <= 600).
pub const Set = struct {
    fns: [2][2][3]Function,
    has_bm48: bool = false,
    shared_mx: ?[5]Function = null,
    fuse_half: ?[2][2]Function = null,
    hc_uncluster: bool = false,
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

pub fn fuseHalfSymbol(comptime mode: q.Mode, comptime wide: bool) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi16ELi32ELi1ELi4ELi4ELb{d}ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), @intFromBool(wide) });
}

/// Load BM=48, MXFP8 strided shared_down, BN=32 fused decode, and enable Blackwell PDL/uncluster on cc 11.0.
pub fn apply(l: *q.Lane, d: *const Driver) void {
    const cap = d.currentCapability() catch 0;
    if (cap == 110 and envOn(pdl_env)) l.pdl = true;
    var set: Set = .{ .fns = undefined, .hc_uncluster = cap == 110 and envOn(hc_uncluster_env) };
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
    if (cap == 110 and envOn(fuse_half_env)) blk3: {
        var fh: [2][2]Function = undefined;
        inline for (.{ q.Mode.mxfp8, q.Mode.bf16 }, 0..) |mode, mi| {
            const sm = q.halfShared(mode);
            inline for (.{ false, true }, 0..) |wide, oi| {
                const f = l.mod.function(fuseHalfSymbol(mode, wide)) catch break :blk3;
                f.allowDynamicShared(sm) catch break :blk3;
                fh[mi][oi] = f;
            }
        }
        set.fuse_half = fh;
    }
    if (set.has_bm48 or set.shared_mx != null or set.fuse_half != null or set.hc_uncluster) l.bm48 = set;
}

pub fn hasBm48(s: ?Set) bool {
    return if (s) |x| x.has_bm48 else false;
}

pub fn hasFuseHalf(s: ?Set) bool {
    return if (s) |x| x.fuse_half != null else false;
}

pub fn pickFuseHalf(s: Set, hm: usize, out: q.Out) Function {
    return s.fuse_half.?[hm][@backingInt(out)];
}

pub fn hcUncluster(s: ?Set) bool {
    return if (s) |x| x.hc_uncluster else false;
}

/// Unclustered split-K FP32 slice matmul writing `[sk, m, n]` directly into `part` (no cluster barriers, no reduce_kernel).
/// Eliminates 8-CTA cluster wave quantization on 20-SM Thor for HC down (`fn_hc_reduce_act` sums the SK slices bit-identically).
pub fn matmulF32Slices(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, part: u64) !u32 {
    const sk = q.slices(w);
    const hm = q.halfModeIndex(w.mode) orelse return error.UnsupportedQuantization;
    const use48 = m > 32 and m <= 48 and hasBm48(l.bm48);
    const bm: usize = if (use48) 48 else q.bucket(m);
    const rows_t = (m + bm - 1) / bm;
    const half = bm == 16 and rows_t * ((w.n + 63) / 64) * sk < l.half_below;
    const cols: usize = if (half) 32 else 64;
    const ti: usize = if (bm == 16) 0 else if (bm == 32) 1 else 2;
    const mi: usize = if (w.mode == .mxfp8) 2 else 4;
    const f = if (use48) pick(l.bm48.?, hm, .f32, false, false) else if (half) l.half[hm][1][0] else l.f32_fns[mi][ti * 2];
    const band = @max(1, @min(rows_t, (12 << 20) / (bm * w.k * 2)));
    var args: launch_.Args = .{};
    args.add(x);
    args.add(w.codes);
    args.add(w.scales);
    args.add(w.scale);
    args.add(@as(u64, 0));
    args.add(part);
    args.add(@as(i32, @intCast(m)));
    args.add(@as(i32, @intCast(w.n)));
    args.add(@as(i32, @intCast(w.k)));
    args.add(@as(i32, @intCast(sk)));
    args.add(@as(i32, @intCast(w.npad)));
    args.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
    args.add(@as(i32, @intCast(band)));
    try launch_.launch(f, .{
        .grid = .{ .x = @intCast(rows_t * ((w.n + cols - 1) / cols)), .y = 1, .z = sk },
        .block = .{ .x = 128, .y = 1, .z = 1 },
        .shared = if (half) q.halfShared(w.mode) else q.sharedBytes(w.mode, @intCast(bm)),
        .cluster = null,
        .pdl = l.pdl,
    }, s, &args);
    return sk;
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
