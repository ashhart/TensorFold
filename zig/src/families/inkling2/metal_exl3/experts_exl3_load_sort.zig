//! 32-TG parallel expert grouping + natural-order prefill compact.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");

pub const Ref = @import("inkling2_metal_ref").Ref;
pub const groups: u32 = 32;
pub const max_experts: u32 = 128;
pub const min_pairs: u32 = 257;

pub const Args = extern struct {
    pairs: u32,
    experts: u32,
    cap: u32,
    gu_tiles: u32,
    down_tiles: u32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(Args) != 24) @compileError("experts_exl3_load_sort ABI drift");
}

pub fn canUse(pairs: u32, experts_n: u32) bool {
    return pairs >= min_pairs and experts_n > 0 and experts_n <= max_experts;
}

pub const Pipelines = struct {
    hist_multi: mtl.Pipeline,
    prefix_compact_par: mtl.Pipeline,
    scatter_multi: mtl.Pipeline,
    tg_counts: mtl.Buffer,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.experts_exl3_load_sort, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const hist_multi = try mtl.Pipeline.init(device, lib, "tf_ink2_group_hist_multi", false);
        errdefer hist_multi.deinit();
        const prefix_par = try mtl.Pipeline.init(device, lib, "tf_ink2_group_prefix_compact_par", false);
        errdefer prefix_par.deinit();
        const scatter_multi = try mtl.Pipeline.init(device, lib, "tf_ink2_group_scatter_multi", false);
        errdefer scatter_multi.deinit();
        if (hist_multi.maxThreads() < 256 or prefix_par.maxThreads() < 128 or scatter_multi.maxThreads() < 256)
            return error.ExpertLaunchLimit;
        const tg_counts = try device.buffer(@as(usize, groups) * max_experts * @sizeOf(u32), mtl.ResourceOptions.private);
        return .{
            .hist_multi = hist_multi,
            .prefix_compact_par = prefix_par,
            .scatter_multi = scatter_multi,
            .tg_counts = tg_counts,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.tg_counts.deinit();
        p.scatter_multi.deinit();
        p.prefix_compact_par.deinit();
        p.hist_multi.deinit();
        p.* = undefined;
    }

    /// Runs 32-TG histogram, 128-thread natural-order prefix + compact (tile_shift 7=M128, 8=M256), and 32-TG scatter.
    pub fn encodeGroupParCompact(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        ids: Ref,
        counts: Ref,
        members: Ref,
        meta_w3: mtl.Buffer,
        pairs: u32,
        experts_n: u32,
        cap: u32,
        gu_tiles: u32,
        down_tiles: u32,
        tile_shift: u32,
    ) void {
        std.debug.assert(canUse(pairs, experts_n));
        const args = Args{
            .pairs = pairs,
            .experts = experts_n,
            .cap = cap,
            .gu_tiles = gu_tiles,
            .down_tiles = down_tiles,
            .pad = tile_shift,
        };
        e.setPipeline(p.hist_multi);
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(p.tg_counts, 0, 1);
        e.setValue(args, 2);
        e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(p.prefix_compact_par);
        e.setBuffer(p.tg_counts, 0, 0);
        e.setBuffer(counts.buf, counts.off, 1);
        e.setBuffer(meta_w3, 0, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        e.setPipeline(p.scatter_multi);
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(p.tg_counts, 0, 1);
        e.setBuffer(members.buf, members.off, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(256, 1, 1));
    }
};
