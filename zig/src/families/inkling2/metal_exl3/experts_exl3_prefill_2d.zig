//! 2D-tiled M=128xN=64 8-SG 8KB-TG EXL3 prefill NAX kernel, contiguous sorted-IO grouping, and vec4 FP32 epilogues.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");

pub const groups: u32 = 32;
pub const max_experts: u32 = 128;
pub const gu_tile_width: u32 = 64;
pub const down_tile_width: u32 = 32;
pub const tile_shift: u32 = 7;
pub const gu_kernel_threads: usize = 512;
pub const down_kernel_threads: usize = 256;
pub const swiglu_threads: usize = 256;
pub const gu_arg_word: u32 = 0;
pub const down_arg_word: u32 = 4;
pub const work_word: u32 = 8;
pub const max_work: u32 = 1016;
pub const offsets_word: u32 = 1024;
pub const swiglu_arg_word: u32 = 1152;
pub const meta_words: usize = 1280;
pub const x_sorted_div: u32 = 0x8000;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Pair = struct {
    n32: mtl.Pipeline,
    n64: mtl.Pipeline,
    pub fn deinit(pr: Pair) void {
        pr.n64.deinit();
        pr.n32.deinit();
    }
};
pub const Gen = struct { pair: Pair, compact: mtl.Pipeline };

pub const SortedArgs = extern struct {
    pairs: u32,
    experts: u32,
    cap: u32,
    gu_tiles: u32,
    down_tiles: u32,
    shift: u32,
};

comptime {
    std.debug.assert(@sizeOf(SortedArgs) == 24);
}

pub fn fitsWorkCap(pairs: u64, experts_n: u32) bool {
    return (pairs / 128) + experts_n <= max_work;
}

pub fn canUseSortedIo(pairs: u32, experts_n: u32) bool {
    return pairs > 512 and experts_n > 0 and experts_n <= max_experts and fitsWorkCap(pairs, experts_n);
}

pub fn prefill2dSource(gpa: std.mem.Allocator, halves: u8, source: []const u8) ![]u8 {
    var hbuf: [48]u8 = undefined;
    const hdef = if (halves != 0) try std.fmt.bufPrint(&hbuf, "#define TF_INK_UNITS_HALVES {d}u\n", .{halves}) else "";
    return std.fmt.allocPrint(gpa, "#define TF_INK_EXL3_PREFILL_2D 1\n{s}{s}", .{ hdef, source });
}

pub fn loadPrefill2dGen(d: mtl.Device, source: []const u8) !Gen {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const n32 = try mtl.Pipeline.init(d, lib, "tf_exl3_prefill_2d_m128_n32", false);
    errdefer n32.deinit();
    const n64 = try mtl.Pipeline.init(d, lib, "tf_exl3_prefill_2d_m128_n64", false);
    errdefer n64.deinit();
    const compact = try mtl.Pipeline.init(d, lib, "tf_exl3_units_compact_2d_m128", false);
    errdefer compact.deinit();
    if (n32.maxThreads() < down_kernel_threads or n64.maxThreads() < gu_kernel_threads or compact.maxThreads() < 32) return error.ExpertLaunchLimit;
    return .{ .pair = .{ .n32 = n32, .n64 = n64 }, .compact = compact };
}

pub fn loadPrefill2d(d: mtl.Device, source: []const u8) !Pair {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const n32 = try mtl.Pipeline.init(d, lib, "tf_exl3_prefill_2d_m128_n32", false);
    errdefer n32.deinit();
    const n64 = try mtl.Pipeline.init(d, lib, "tf_exl3_prefill_2d_m128_n64", false);
    errdefer n64.deinit();
    if (n32.maxThreads() < down_kernel_threads or n64.maxThreads() < gu_kernel_threads) return error.ExpertLaunchLimit;
    return .{ .n32 = n32, .n64 = n64 };
}

pub const EpiVec4 = struct {
    swiglu_f32: mtl.Pipeline,
    combine_sorted_f32: mtl.Pipeline,

    pub fn deinit(ep: *EpiVec4) void {
        ep.combine_sorted_f32.deinit();
        ep.swiglu_f32.deinit();
    }
};

pub fn epiVec4Source(gpa: std.mem.Allocator, source: []const u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "#define TF_INK_EXL3_PREFILL_EPI_VEC4 1\n{s}", .{source});
}

pub fn loadEpiVec4(d: mtl.Device, source: []const u8) !EpiVec4 {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const s32 = try mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot_vec4_f32", false);
    errdefer s32.deinit();
    const cs32 = try mtl.Pipeline.init(d, lib, "tf_exl3_units_combine_vec4_sorted_f32", false);
    errdefer cs32.deinit();
    if (s32.maxThreads() < swiglu_threads or cs32.maxThreads() < 128) return error.ExpertLaunchLimit;
    return .{ .swiglu_f32 = s32, .combine_sorted_f32 = cs32 };
}

pub const SortedIo = struct {
    hist_multi: mtl.Pipeline,
    prefix_compact: mtl.Pipeline,
    scatter_sorted: mtl.Pipeline,
    compact_counts: mtl.Pipeline,
    invert_groups: mtl.Pipeline,
    tg_counts: mtl.Buffer,
    inv_pos: mtl.Buffer,
    sorted_ids: mtl.Buffer,
    sorted_pairs: mtl.Buffer,

    pub fn load(device: mtl.Device, max_pairs: usize) !SortedIo {
        const lib = try mtl.Library.fromSource(device, src.experts_exl3_sorted_io, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const hist = try mtl.Pipeline.init(device, lib, "tf_ink2_sio_hist_multi", false);
        errdefer hist.deinit();
        const pref = try mtl.Pipeline.init(device, lib, "tf_ink2_sio_prefix_compact", false);
        errdefer pref.deinit();
        const scat = try mtl.Pipeline.init(device, lib, "tf_ink2_sio_scatter_sorted", false);
        errdefer scat.deinit();
        const comp = try mtl.Pipeline.init(device, lib, "tf_ink2_sio_compact_counts", false);
        errdefer comp.deinit();
        const inv = try mtl.Pipeline.init(device, lib, "tf_ink2_sio_invert_groups", false);
        errdefer inv.deinit();
        if (hist.maxThreads() < 256 or pref.maxThreads() < 128 or scat.maxThreads() < 256 or comp.maxThreads() < 128 or inv.maxThreads() < 256)
            return error.ExpertLaunchLimit;
        const priv = mtl.ResourceOptions.private;
        const pair_bytes = @max(max_pairs, 1) * @sizeOf(u32);
        const tg_counts = try device.buffer(@as(usize, groups) * max_experts * @sizeOf(u32), priv);
        errdefer tg_counts.deinit();
        const inv_pos = try device.buffer(pair_bytes, priv);
        errdefer inv_pos.deinit();
        const sorted_ids = try device.buffer(pair_bytes, priv);
        errdefer sorted_ids.deinit();
        const sorted_pairs = try device.buffer(pair_bytes, priv);
        errdefer sorted_pairs.deinit();
        return .{
            .hist_multi = hist,
            .prefix_compact = pref,
            .scatter_sorted = scat,
            .compact_counts = comp,
            .invert_groups = inv,
            .tg_counts = tg_counts,
            .inv_pos = inv_pos,
            .sorted_ids = sorted_ids,
            .sorted_pairs = sorted_pairs,
        };
    }

    pub fn deinit(s: *SortedIo) void {
        s.sorted_pairs.deinit();
        s.sorted_ids.deinit();
        s.inv_pos.deinit();
        s.tg_counts.deinit();
        s.invert_groups.deinit();
        s.compact_counts.deinit();
        s.scatter_sorted.deinit();
        s.prefix_compact.deinit();
        s.hist_multi.deinit();
    }

    pub fn bytes(s: *const SortedIo) usize {
        return s.tg_counts.length() + s.inv_pos.length() + s.sorted_ids.length() + s.sorted_pairs.length();
    }

    pub const SlcPlan = struct {
        pipeline: mtl.Pipeline,
        meta: mtl.Buffer,
        args: [5]u32,
    };

    pub fn encodeGroupSortedCompact(
        s: *const SortedIo,
        e: mtl.ComputeEncoder,
        ids: Ref,
        counts: Ref,
        members: Ref,
        meta: mtl.Buffer,
        pairs: u32,
        experts_n: u32,
        cap: u32,
        gu_tiles: u32,
        down_tiles: u32,
        shift: u32,
    ) void {
        s.encodeGroupSortedCompactSlc(e, ids, counts, members, meta, pairs, experts_n, cap, gu_tiles, down_tiles, shift, null);
    }

    pub fn encodeGroupSortedCompactSlc(
        s: *const SortedIo,
        e: mtl.ComputeEncoder,
        ids: Ref,
        counts: Ref,
        members: Ref,
        meta: mtl.Buffer,
        pairs: u32,
        experts_n: u32,
        cap: u32,
        gu_tiles: u32,
        down_tiles: u32,
        shift: u32,
        slc_plan: ?SlcPlan,
    ) void {
        const args = SortedArgs{
            .pairs = pairs,
            .experts = experts_n,
            .cap = cap,
            .gu_tiles = gu_tiles,
            .down_tiles = down_tiles,
            .shift = shift,
        };
        e.setPipeline(s.hist_multi);
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(s.tg_counts, 0, 1);
        e.setValue(args, 2);
        e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        e.setPipeline(s.prefix_compact);
        e.setBuffer(s.tg_counts, 0, 0);
        e.setBuffer(counts.buf, counts.off, 1);
        e.setBuffer(meta, 0, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        if (slc_plan) |sp| {
            e.setPipeline(sp.pipeline);
            e.setBuffer(counts.buf, counts.off, 0);
            e.setBuffer(meta, @as(usize, offsets_word) * @sizeOf(u32), 1);
            e.setBuffer(sp.meta, 0, 2);
            e.setValue(sp.args, 3);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
        }

        e.setPipeline(s.scatter_sorted);
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(s.tg_counts, 0, 1);
        e.setBuffer(members.buf, members.off, 2);
        e.setBuffer(meta, 0, 3);
        e.setBuffer(s.inv_pos, 0, 4);
        e.setBuffer(s.sorted_ids, 0, 5);
        e.setBuffer(s.sorted_pairs, 0, 6);
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeFallbackCompactInvert(
        s: *const SortedIo,
        e: mtl.ComputeEncoder,
        counts: Ref,
        members: Ref,
        meta: mtl.Buffer,
        pairs: u32,
        experts_n: u32,
        cap: u32,
        gu_tiles: u32,
        down_tiles: u32,
        shift: u32,
    ) void {
        const args = SortedArgs{
            .pairs = pairs,
            .experts = experts_n,
            .cap = cap,
            .gu_tiles = gu_tiles,
            .down_tiles = down_tiles,
            .shift = shift,
        };
        e.setPipeline(s.compact_counts);
        e.setBuffer(counts.buf, counts.off, 0);
        e.setBuffer(meta, 0, 1);
        e.setValue(args, 2);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        e.setPipeline(s.invert_groups);
        e.setBuffer(counts.buf, counts.off, 0);
        e.setBuffer(members.buf, members.off, 1);
        e.setBuffer(meta, 0, 2);
        e.setBuffer(s.inv_pos, 0, 3);
        e.setBuffer(s.sorted_ids, 0, 4);
        e.setBuffer(s.sorted_pairs, 0, 5);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of(experts_n, 1, 1), mtl.Size.of(256, 1, 1));
    }
};
