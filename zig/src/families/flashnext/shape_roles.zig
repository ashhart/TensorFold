//! Dispatch grids and threadgroups of the recorded Flash Next roles at another shape; the recorded table is 125B's.
const std = @import("std");
const roles_gen = @import("roles_gen.zig");
const sources = @import("shape_sources.zig");
const shape_mod = @import("flashnext_memory").shape;
const Shape = shape_mod.Shape;

/// `e` as launched at shape `s`: the recorded entry for 125B, else its role's grid and threadgroup from the shape.
pub fn entryFor(s: Shape, e: roles_gen.Entry) roles_gen.Entry {
    if (s.id == .flashnext_125b) return e;
    return derived(s, e);
}

/// A site's row count (the width after its last bar) and whether it is the final hyper-connection mix.
const Site = struct {
    rows: usize,
    mix: bool,

    fn of(site: []const u8) Site {
        const bar = std.mem.lastIndexOfScalar(u8, site, '|').?;
        return .{ .rows = std.fmt.parseInt(usize, site[bar + 1 ..], 10) catch unreachable, .mix = std.mem.endsWith(u8, site[0..bar], "mix") };
    }
};

fn up(n: usize, per: usize) usize {
    return (n + per - 1) / per;
}

fn put(out: *roles_gen.Entry, grid: [3]usize, tg: [3]usize) void {
    for (0..3) |i| {
        out.grid[i] = @intCast(grid[i]);
        out.tg[i] = @intCast(tg[i]);
    }
}

/// The grid and threadgroup shape `s` gives the role of `e`, for any shape; roles that read no shape keep theirs.
pub fn derived(s: Shape, e: roles_gen.Entry) roles_gen.Entry {
    const kind = sources.roleKind(e.file) orelse return e;
    switch (kind) {
        .independent, .rms_rows => return e,
        else => {},
    }
    const site = Site.of(e.site);
    const r = site.rows;
    const wide = s.wide();
    const tiles = wide / 1024; // split-K tiles of the hyper-connection down projection
    const down = if (site.mix) s.hc_lowrank else s.hcDownWidth();
    var out = e;
    switch (kind) {
        .embed, .hc_norm_none, .hc_norm_plain, .hc_norm_grouped => put(&out, .{ s.hidden, r, 1 }, .{ 256, 1, 1 }),
        .ple_lookup => put(&out, .{ s.ngramRowDim(), s.ngramTotalHeads(), r }, .{ s.ngramRowDim(), 1, 1 }),
        .ple_gate => put(&out, .{ s.hc_count * 256, r, 1 }, .{ 256, 1, 1 }),
        .ple_conv => put(&out, .{ wide, r, 1 }, .{ 256, 1, 1 }),
        .hc_down_row => put(&out, .{ up(down, 32) * 1024, tiles, r }, .{ 1024, 1, 1 }),
        .hc_down_mma => put(&out, .{ up(down, 8) * 256, tiles, up(r, 8) }, .{ 256, 1, 1 }),
        .hc_up_row => put(&out, .{ s.hidden / 8 * s.hc_lowrank, 1, r }, .{ s.hc_lowrank, 1, 1 }),
        .hc_up_mma => put(&out, .{ s.hidden / @as(usize, if (r <= 4) 8 else 16) * 128, up(r, 8), 1 }, .{ 128, 1, 1 }),
        .gdn => put(&out, .{ s.value_heads * 1024, 1, 1 }, .{ 1024, 1, 1 }),
        .attn_prep => put(&out, .{ 256, s.heads + s.kv_heads + s.index_heads, r }, .{ 256, 1, 1 }),
        .attn_parts => put(&out, .{ s.heads * 256, r, 16 }, .{ 256, 1, 1 }),
        .attn_merge => put(&out, .{ 256, s.heads, r }, .{ 256, 1, 1 }),
        .router => put(&out, .{ up(s.routerRows(), 8) * 256, 1, 1 }, .{ 256, 1, 1 }),
        .expert_gateup => put(&out, .{ 64, s.expert_width / 8, r * s.expertSlots() }, .{ 64, 1, 1 }),
        .expert_down => put(&out, .{ 64, s.hidden / 8, up(r * s.expertSlots(), 2) }, .{ 64, 1, 1 }),
        .independent, .rms_rows => unreachable,
    }
    return out;
}
