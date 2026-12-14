//! Batch-invariant cross-lane MoE grouping planner, weight-shape-only K-reduction schedule, and overflow-safe sizing.
const std = @import("std");

pub const max_lanes: usize = 128;
pub const max_top_k: usize = 16;
pub const max_experts: usize = 512;
pub const k_tile_size: usize = 64;
pub fn add(a: usize, b: usize) error{Overflow}!usize {
    return std.math.add(usize, a, b) catch error.Overflow;
}
pub fn mul(a: usize, b: usize) error{Overflow}!usize {
    return std.math.mul(usize, a, b) catch error.Overflow;
}

pub const Shape = struct {
    hidden: usize,
    intermediate: usize,
    experts: usize,
    top_k: usize,

    pub fn validate(s: Shape) error{InvalidShape}!void {
        if (s.hidden == 0 or s.intermediate == 0) return error.InvalidShape;
        if (s.experts == 0 or s.experts > max_experts) return error.InvalidShape;
        if (s.top_k == 0 or s.top_k > s.experts or s.top_k > max_top_k) return error.InvalidShape;
    }
};

// Fixed solely by weight K dimension and tile width; independent of active lane count or batch index.
pub const KSchedule = struct {
    k_dim: usize,
    tile: usize,
    split_k: usize,
    tiles_per_split: usize,
    total_tiles: usize,

    pub fn fixed(k_dim: usize, tile: usize) error{ InvalidShape, Overflow }!KSchedule {
        if (k_dim == 0 or tile == 0) return error.InvalidShape;
        const total_tiles = (try add(k_dim, tile - 1)) / tile;
        const split_k: usize = if (total_tiles >= 4) 4 else if (total_tiles >= 2) 2 else 1;
        const tiles_per_split = (try add(total_tiles, split_k - 1)) / split_k;
        return .{
            .k_dim = k_dim,
            .tile = tile,
            .split_k = split_k,
            .tiles_per_split = tiles_per_split,
            .total_tiles = total_tiles,
        };
    }

    pub fn withSplits(sched: KSchedule, splits: usize) !KSchedule {
        if (splits == 0 or splits > 8) return error.InvalidShape;
        var out = sched;
        out.split_k = splits;
        out.tiles_per_split = (try add(sched.total_tiles, splits - 1)) / splits;
        return out;
    }

    pub fn sliceBounds(sched: KSchedule, split_idx: usize) !struct { start: usize, end: usize } {
        if (split_idx >= sched.split_k) return error.InvalidSplit;
        const start_tile = try mul(split_idx, sched.tiles_per_split);
        const start = @min(sched.k_dim, try mul(start_tile, sched.tile));
        const end_tile = try mul(try add(split_idx, 1), sched.tiles_per_split);
        const end = @min(sched.k_dim, try mul(end_tile, sched.tile));
        return .{ .start = start, .end = end };
    }
};

pub const Route = struct {
    expert_id: u32,
    weight: f32,
};

pub const GroupedItem = struct {
    row: u32,
    route_slot: u32,
    expert_id: u32,
    weight: f32,
};

pub const ScratchLayout = struct {
    max_batch: usize,
    max_assignments: usize,
    expert_counts_bytes: usize,
    expert_offsets_bytes: usize,
    grouped_items_bytes: usize,
    per_route_out_bytes: usize,
    final_out_bytes: usize,
    total_bytes: usize,

    pub fn compute(shape: Shape, max_batch: usize) error{ InvalidShape, Overflow }!ScratchLayout {
        try shape.validate();
        if (max_batch == 0 or max_batch > max_lanes) return error.InvalidShape;
        const max_assignments = std.math.mul(usize, max_batch, shape.top_k) catch return error.Overflow;
        const expert_counts_bytes = std.math.mul(usize, shape.experts, @sizeOf(u32)) catch return error.Overflow;
        const offset_elems = std.math.add(usize, shape.experts, 1) catch return error.Overflow;
        const expert_offsets_bytes = std.math.mul(usize, offset_elems, @sizeOf(u32)) catch return error.Overflow;
        const grouped_items_bytes = std.math.mul(usize, max_assignments, @sizeOf(GroupedItem)) catch return error.Overflow;
        const per_route_elems = std.math.mul(usize, max_assignments, shape.hidden) catch return error.Overflow;
        const per_route_out_bytes = std.math.mul(usize, per_route_elems, @sizeOf(f32)) catch return error.Overflow;
        const final_elems = std.math.mul(usize, max_batch, shape.hidden) catch return error.Overflow;
        const final_out_bytes = std.math.mul(usize, final_elems, @sizeOf(f32)) catch return error.Overflow;
        const a = std.math.add(usize, expert_counts_bytes, expert_offsets_bytes) catch return error.Overflow;
        const b = std.math.add(usize, a, grouped_items_bytes) catch return error.Overflow;
        const c = std.math.add(usize, b, per_route_out_bytes) catch return error.Overflow;
        const total_bytes = std.math.add(usize, c, final_out_bytes) catch return error.Overflow;
        return .{
            .max_batch = max_batch,
            .max_assignments = max_assignments,
            .expert_counts_bytes = expert_counts_bytes,
            .expert_offsets_bytes = expert_offsets_bytes,
            .grouped_items_bytes = grouped_items_bytes,
            .per_route_out_bytes = per_route_out_bytes,
            .final_out_bytes = final_out_bytes,
            .total_bytes = total_bytes,
        };
    }
};

fn routeExpertAsc(_: void, a: Route, b: Route) bool {
    return a.expert_id < b.expert_id;
}

pub const GroupedBatch = struct {
    gpa: std.mem.Allocator,
    active_lanes: usize,
    shape: Shape,
    canonical_routes: []Route,
    expert_counts: []u32,
    expert_offsets: []u32,
    items: []GroupedItem,
    active_experts: usize,

    pub fn deinit(g: *GroupedBatch) void {
        g.gpa.free(g.items);
        g.gpa.free(g.expert_offsets);
        g.gpa.free(g.expert_counts);
        g.gpa.free(g.canonical_routes);
        g.* = undefined;
    }

    pub fn expertSlice(g: *const GroupedBatch, expert_id: usize) ![]const GroupedItem {
        if (expert_id >= g.shape.experts) return error.ExpertOutOfRange;
        const start = g.expert_offsets[expert_id];
        const end = g.expert_offsets[try add(expert_id, 1)];
        return g.items[start..end];
    }

    pub fn rowCanonicalRoutes(g: *const GroupedBatch, row: usize) ![]const Route {
        if (row >= g.active_lanes) return error.InvalidRow;
        return g.canonical_routes[try mul(row, g.shape.top_k)..][0..g.shape.top_k];
    }
};

pub fn buildGroupedBatch(
    gpa: std.mem.Allocator,
    shape: Shape,
    routes_by_row: []const Route,
    active_lanes: usize,
) !GroupedBatch {
    try shape.validate();
    if (active_lanes == 0 or active_lanes > max_lanes) return error.InvalidBatchSize;
    const total_assignments = std.math.mul(usize, active_lanes, shape.top_k) catch return error.Overflow;
    if (routes_by_row.len != total_assignments) return error.InvalidRouteShape;

    const canonical = try gpa.alloc(Route, total_assignments);
    errdefer gpa.free(canonical);
    const counts = try gpa.alloc(u32, shape.experts);
    errdefer gpa.free(counts);
    @memset(counts, 0);
    const offsets = try gpa.alloc(u32, try add(shape.experts, 1));
    errdefer gpa.free(offsets);
    const items = try gpa.alloc(GroupedItem, total_assignments);
    errdefer gpa.free(items);

    for (0..active_lanes) |r| {
        const dst = canonical[try mul(r, shape.top_k)..][0..shape.top_k];
        @memcpy(dst, routes_by_row[try mul(r, shape.top_k)..][0..shape.top_k]);
        std.mem.sort(Route, dst, {}, routeExpertAsc);
        for (dst, 0..) |rt, slot| {
            if (rt.expert_id >= shape.experts) return error.ExpertOutOfRange;
            if (!std.math.isFinite(rt.weight)) return error.NonFiniteRouteWeight;
            if (slot > 0 and dst[slot - 1].expert_id == rt.expert_id) return error.DuplicateExpertRoute;
            counts[rt.expert_id] = std.math.add(u32, counts[rt.expert_id], 1) catch return error.Overflow;
        }
    }

    var active_experts: usize = 0;
    var cursor: u32 = 0;
    for (0..shape.experts) |e| {
        offsets[e] = cursor;
        if (counts[e] > 0) active_experts = try add(active_experts, 1);
        cursor = std.math.add(u32, cursor, counts[e]) catch return error.Overflow;
    }
    offsets[shape.experts] = cursor;

    const write_pos = try gpa.alloc(u32, shape.experts);
    defer gpa.free(write_pos);
    @memcpy(write_pos, offsets[0..shape.experts]);

    for (0..active_lanes) |r| {
        const row_routes = canonical[try mul(r, shape.top_k)..][0..shape.top_k];
        for (row_routes, 0..) |rt, slot| {
            const at = write_pos[rt.expert_id];
            write_pos[rt.expert_id] = std.math.add(u32, at, 1) catch return error.Overflow;
            items[at] = .{
                .row = @intCast(r),
                .route_slot = @intCast(slot),
                .expert_id = rt.expert_id,
                .weight = rt.weight,
            };
        }
    }

    return .{
        .gpa = gpa,
        .active_lanes = active_lanes,
        .shape = shape,
        .canonical_routes = canonical,
        .expert_counts = counts,
        .expert_offsets = offsets,
        .items = items,
        .active_experts = active_experts,
    };
}
