//! O(1) simd_match 4 KB-TG decode group+compact helper (0-ULP, pairs <= 512).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");

pub const threads: usize = 256;
pub const max_rows: u32 = 64;
pub const max_pairs: u32 = 512;
pub const max_experts: u32 = 128;

pub const View = struct { buf: mtl.Buffer, off: usize };

pub const GroupCompactArgs = extern struct {
    pairs: u32,
    cap: u32,
    experts: u32,
    gu_tiles: u32,
    down_tiles: u32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(GroupCompactArgs) != 24) @compileError("Exl3GroupW7 ABI drift");
}

pub const GroupW7 = struct {
    lib: mtl.Library,
    gc: mtl.Pipeline,

    pub fn load(device: mtl.Device) !GroupW7 {
        var lib = try mtl.Library.fromSource(device, src.experts_exl3_group_w7, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const gc = try mtl.Pipeline.init(device, lib, "tf_exl3_group_compact_w7", false);
        errdefer gc.deinit();
        if (gc.maxThreads() < threads) return error.ExpertLaunchLimit;
        return .{ .lib = lib, .gc = gc };
    }

    pub fn deinit(g: *GroupW7) void {
        g.gc.deinit();
        g.lib.deinit();
        g.* = undefined;
    }

    pub fn canUse(rows: u32, pairs: u32, experts: u32) bool {
        return rows > 0 and rows <= max_rows and pairs > 0 and pairs <= max_pairs and experts > 0 and experts <= max_experts;
    }

    pub fn encode(
        g: *const GroupW7,
        e: mtl.ComputeEncoder,
        ids: View,
        counts: View,
        members: View,
        meta: mtl.Buffer,
        pairs: u32,
        cap: u32,
        experts: u32,
        gu_tiles: u32,
        down_tiles: u32,
    ) void {
        std.debug.assert(pairs > 0 and pairs <= max_pairs and experts > 0 and experts <= max_experts);
        e.setPipeline(g.gc);
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(counts.buf, counts.off, 1);
        e.setBuffer(members.buf, members.off, 2);
        e.setBuffer(meta, 0, 3);
        e.setValue(GroupCompactArgs{
            .pairs = pairs,
            .cap = cap,
            .experts = experts,
            .gu_tiles = gu_tiles,
            .down_tiles = down_tiles,
        }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(threads, 1, 1));
    }
};
