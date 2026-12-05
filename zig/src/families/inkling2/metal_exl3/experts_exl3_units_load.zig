//! EXL3 units pipeline bundle, routing group handles and Metal library loader.
const std = @import("std");
const mtl = @import("metal");
const exl3 = @import("../../../core/exl3_projection.zig");
const load_sort_mod = @import("experts_exl3_load_sort.zig");
pub const cb_w7_mod = @import("experts_exl3_cb_w7.zig");
pub const small_m_mod = @import("experts_exl3_small_m.zig");
pub const prefill_2d_mod = @import("experts_exl3_prefill_2d.zig");
pub const prefill_slc_mod = @import("experts_exl3_prefill_slc.zig");
pub const View = exl3.View;
const base = @import("experts_exl3.zig");
const env_mod = @import("experts_exl3_env.zig");
const max_halves = base.max_halves;
const default_group_cap = base.default_group_cap;
const v3Threads = env_mod.v3Threads;
const Format = env_mod.Format;
const v3KernelName = env_mod.v3KernelName;

/// The tensor-unit (or pre-M5 Metal 3 simdgroup_matrix) grouped path's device state.
pub const Units = struct {
    gu: mtl.Pipeline,
    down: mtl.Pipeline,
    compact: mtl.Pipeline,
    /// Fused epilogues (rotate_out folded into SwiGLU/combine).
    swiglu_epi: ?mtl.Pipeline = null,
    swiglu_rot_epi: ?mtl.Pipeline = null,
    swiglu_rot_zero: ?mtl.Pipeline = null,
    combine_epi: ?mtl.Pipeline = null,
    combine_zero: ?mtl.Pipeline = null,
    v3: ?mtl.Pipeline = null,
    v3_gu: ?mtl.Pipeline = null,
    small_m: small_m_mod.Set = .{},
    /// By halves: the kernels compiled for that format alone.
    per_halves: [max_halves + 1]?Format = @splat(null),
    swiglu_rot_pfast: ?mtl.Pipeline = null,
    combine_pfast: ?mtl.Pipeline = null,
    compact_w6: ?mtl.Pipeline = null,
    prefill_w6: ?mtl.Pipeline = null,
    prefill_w6_halves: [max_halves + 1]?mtl.Pipeline = @splat(null),
    compact_2d: ?mtl.Pipeline = null,
    prefill_2d: ?prefill_2d_mod.Pair = null,
    prefill_2d_halves: [max_halves + 1]?prefill_2d_mod.Pair = @splat(null),
    meta_2d: ?mtl.Buffer = null,
    epi_vec4: ?prefill_2d_mod.EpiVec4 = null,
    sorted_io: ?prefill_2d_mod.SortedIo = null,
    prefill_slc: ?prefill_slc_mod.PrefillSlc = null,
    group_par: bool = false,
    meta_w3: ?mtl.Buffer = null,
    load_sort: ?load_sort_mod.Pipelines = null,
    group_w7: ?cb_w7_mod.GroupW7 = null,
    default_threads: usize = 256,
    group_cap: u32 = default_group_cap,
    groups: mtl.Buffer,
    meta: mtl.Buffer,

    pub fn deinit(u: *Units) void {
        if (u.group_w7) |*gw| gw.deinit();
        if (u.load_sort) |*ls| ls.deinit();
        if (u.meta_w3) |b| b.deinit();
        if (u.prefill_slc) |*ps| ps.deinit();
        if (u.sorted_io) |*si| si.deinit();
        if (u.epi_vec4) |*ep| ep.deinit();
        if (u.meta_2d) |b| b.deinit();
        for (u.prefill_2d_halves) |p| if (p) |v| v.deinit();
        if (u.prefill_2d) |p| p.deinit();
        if (u.compact_2d) |p| p.deinit();
        for (u.prefill_w6_halves) |p| if (p) |v| v.deinit();
        if (u.prefill_w6) |p| p.deinit();
        if (u.compact_w6) |p| p.deinit();
        if (u.combine_pfast) |p| p.deinit();
        if (u.swiglu_rot_pfast) |p| p.deinit();
        for (&u.per_halves) |*f| if (f.*) |*v| {
            v.gu.deinit();
            v.down.deinit();
            if (v.v3) |p| p.deinit();
            v.small_m.deinit();
        };
        u.small_m.deinit();
        if (u.v3_gu) |*p| p.deinit();
        if (u.v3) |*p| p.deinit();
        if (u.swiglu_epi) |*p| p.deinit();
        if (u.combine_zero) |*p| p.deinit();
        if (u.swiglu_rot_zero) |*p| p.deinit();
        if (u.swiglu_rot_epi) |*p| p.deinit();
        if (u.combine_epi) |*p| p.deinit();
        u.gu.deinit();
        u.down.deinit();
        u.compact.deinit();
        u.groups.deinit();
        u.meta.deinit();
    }
};

/// Views into a Store's group plan for the shared tf_ink2_group kernels and encodeUnitsIndexed.
pub const Groups = struct {
    counts: View,
    members: View,
    cap: u32 = default_group_cap,
    compacted: bool = false,
    w3_compacted: bool = false,
    sorted_compacted: bool = false,
    rotated_gu: bool = false,
};

pub const UnitsFlags = struct {
    v3: u32 = 0,
    v3_gu: bool = false,
    small_m: bool = false,
    cb_batch: bool = false,
    fuse_swiglu_rot: bool = false,
    prefill_epi_fast: bool = false,
    epi_zero: bool = false,
};

pub fn loadUnits(d: mtl.Device, source: []const u8, experts_n: u32, cap: u32, fl: UnitsFlags) !Units {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var u: Units = undefined;
    u.swiglu_epi = null;
    u.swiglu_rot_epi = null;
    u.swiglu_rot_zero = null;
    u.combine_epi = null;
    u.combine_zero = null;
    u.v3 = null;
    u.v3_gu = null;
    u.small_m = .{};
    u.per_halves = @splat(null);
    u.swiglu_rot_pfast = null;
    u.combine_pfast = null;
    u.compact_w6 = null;
    u.prefill_w6 = null;
    u.prefill_w6_halves = @splat(null);
    u.compact_2d = null;
    u.prefill_2d = null;
    u.prefill_2d_halves = @splat(null);
    u.meta_2d = null;
    u.epi_vec4 = null;
    u.sorted_io = null;
    u.prefill_slc = null;
    u.group_par = false;
    u.meta_w3 = null;
    u.load_sort = null;
    u.group_w7 = null;
    u.default_threads = 256;
    u.group_cap = cap;
    u.gu = try mtl.Pipeline.init(d, lib, "tf_exl3_gu_units", false);
    errdefer u.gu.deinit();
    u.down = try mtl.Pipeline.init(d, lib, "tf_exl3_down_units", false);
    errdefer u.down.deinit();
    u.compact = try mtl.Pipeline.init(d, lib, "tf_exl3_units_compact", false);
    errdefer u.compact.deinit();
    if (u.gu.maxThreads() < 256 or u.down.maxThreads() < 256 or u.compact.maxThreads() < 32)
        return error.ExpertLaunchLimit;
    if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu", false) catch null) |p| {
        if (p.maxThreads() >= 64) u.swiglu_epi = p else p.deinit();
    }
    if (fl.fuse_swiglu_rot) if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot", false) catch null) |p| {
        if (p.maxThreads() >= 64) u.swiglu_rot_epi = p else p.deinit();
    };
    if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine", false) catch null) |p| {
        if (p.maxThreads() >= 256) u.combine_epi = p else p.deinit();
    }
    if (v3KernelName(fl.v3)) |name| {
        if (mtl.Pipeline.init(d, lib, name, false) catch null) |p| {
            if (p.maxThreads() >= v3Threads(fl.v3)) u.v3 = p else p.deinit();
        }
    }
    if (fl.small_m) u.small_m = small_m_mod.Set.load(d, lib);
    if (fl.prefill_epi_fast) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot_pfast", false) catch null) |p| {
            if (p.maxThreads() >= 128) u.swiglu_rot_pfast = p else p.deinit();
        }
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine_pfast", false) catch null) |p| {
            if (p.maxThreads() >= 128) u.combine_pfast = p else p.deinit();
        }
    }
    if (fl.cb_batch) {
        u.group_w7 = try cb_w7_mod.GroupW7.load(d);
        std.log.info("exl3 units: O(1) simd_match 4KB-TG group+compact enabled (rows<=64, 0-ULP)", .{});
    }
    errdefer if (u.group_w7) |*gw| gw.deinit();
    const groups_bytes = (@as(usize, experts_n) + @as(usize, experts_n) * @as(usize, cap)) * @sizeOf(u32);
    u.groups = try d.buffer(groups_bytes, mtl.ResourceOptions.shared);
    errdefer u.groups.deinit();
    u.meta = try d.buffer(exl3.units_meta_words * @sizeOf(u32), mtl.ResourceOptions.shared);
    errdefer u.meta.deinit();
    return u;
}

/// Pre-M5 Metal 3 simdgroup_matrix EXL3 grouped pipelines (M1-M4, applegpu family 7+): 128 threads, 6.27 KB TG.
pub fn loadPreM5Units(d: mtl.Device, source: []const u8, experts_n: u32, cap: u32, fl: UnitsFlags) !Units {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var u: Units = undefined;
    u.swiglu_epi = null;
    u.swiglu_rot_epi = null;
    u.swiglu_rot_zero = null;
    u.combine_epi = null;
    u.combine_zero = null;
    u.v3 = null;
    u.v3_gu = null;
    u.small_m = .{};
    u.per_halves = @splat(null);
    u.swiglu_rot_pfast = null;
    u.combine_pfast = null;
    u.compact_w6 = null;
    u.prefill_w6 = null;
    u.prefill_w6_halves = @splat(null);
    u.compact_2d = null;
    u.prefill_2d = null;
    u.prefill_2d_halves = @splat(null);
    u.meta_2d = null;
    u.epi_vec4 = null;
    u.sorted_io = null;
    u.prefill_slc = null;
    u.group_par = false;
    u.meta_w3 = null;
    u.load_sort = null;
    u.group_w7 = null;
    u.default_threads = 128;
    u.group_cap = cap;
    u.gu = try mtl.Pipeline.init(d, lib, "tf_exl3_pre_m5_matmul", false);
    errdefer u.gu.deinit();
    u.down = try mtl.Pipeline.init(d, lib, "tf_exl3_pre_m5_matmul", false);
    errdefer u.down.deinit();
    u.compact = try mtl.Pipeline.init(d, lib, "tf_exl3_units_compact", false);
    errdefer u.compact.deinit();
    if (u.gu.maxThreads() < 128 or u.down.maxThreads() < 128 or u.compact.maxThreads() < 32 or
        u.gu.simdWidth() != 32 or u.compact.simdWidth() != 32) return error.ExpertLaunchLimit;
    if (fl.v3_gu) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_pre_m5_gu", false) catch null) |p| {
            if (p.maxThreads() >= 128) u.v3_gu = p else p.deinit();
        }
    }
    errdefer if (u.v3_gu) |*p| p.deinit();
    if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu", false) catch null) |p| {
        if (p.maxThreads() >= 64) u.swiglu_epi = p else p.deinit();
    }
    errdefer if (u.swiglu_epi) |*p| p.deinit();
    if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine", false) catch null) |p| {
        if (p.maxThreads() >= 256) u.combine_epi = p else p.deinit();
    }
    errdefer if (u.combine_epi) |*p| p.deinit();
    if (fl.fuse_swiglu_rot) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot", false) catch null) |p| {
            if (p.maxThreads() >= 64) u.swiglu_rot_epi = p else p.deinit();
        }
    }
    errdefer if (u.swiglu_rot_epi) |*p| p.deinit();
    if (fl.epi_zero) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot_zero", false) catch null) |p| {
            if (p.maxThreads() >= 32) u.swiglu_rot_zero = p else p.deinit();
        }
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine_zero", false) catch null) |p| {
            if (p.maxThreads() >= 32) u.combine_zero = p else p.deinit();
        }
    }
    errdefer if (u.swiglu_rot_zero) |*p| p.deinit();
    errdefer if (u.combine_zero) |*p| p.deinit();
    if (fl.cb_batch) {
        u.group_w7 = try cb_w7_mod.GroupW7.load(d);
        std.log.info("exl3 pre-M5: O(1) simd_match 4KB-TG group+compact enabled (rows<=64, 0-ULP)", .{});
    }
    errdefer if (u.group_w7) |*gw| gw.deinit();
    const groups_bytes = (@as(usize, experts_n) + @as(usize, experts_n) * @as(usize, cap)) * @sizeOf(u32);
    u.groups = try d.buffer(groups_bytes, mtl.ResourceOptions.shared);
    errdefer u.groups.deinit();
    u.meta = try d.buffer(exl3.units_meta_words * @sizeOf(u32), mtl.ResourceOptions.shared);
    errdefer u.meta.deinit();
    return u;
}
