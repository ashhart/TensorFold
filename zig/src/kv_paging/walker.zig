//! A forward's layer walk: host pages staged into the ring layers ahead, each layer's table in the pages' own order.
const std = @import("std");
const cuda = @import("cuda");
const Pager = @import("pager.zig").Pager;
const Allocator = std.mem.Allocator;

pub const none = std.math.maxInt(u32);

/// One open walk: per table entry a frame or a ring index, the host slots streamed, and how far the walk has got.
pub const Step = struct {
    frames: std.ArrayList(u32) = .empty, // per entry: its frame, or `none` when the entry reads the ring
    ring_of: std.ArrayList(u32) = .empty, // per entry: its ring index, or `none`
    slots: std.ArrayList(u32) = .empty, // per ring index: the host slot it stages
    starts: std.ArrayList(u32) = .empty, // per lane of the walk: its first entry, and the end after the last
    table: std.ArrayList(u64) = .empty,
    next_layer: u32 = 0,
    next_prefetch: u32 = 0,
    failed: bool = false,

    pub fn deinit(s: *Step, gpa: Allocator) void {
        s.frames.deinit(gpa);
        s.ring_of.deinit(gpa);
        s.slots.deinit(gpa);
        s.starts.deinit(gpa);
        s.table.deinit(gpa);
    }

    /// Lane `i` of the walk's entries in a layer's table.
    pub fn lane(s: *const Step, table: []const u64, i: usize) []const u64 {
        return table[s.starts.items[i]..s.starts.items[i + 1]];
    }
};

/// Open a walk over `lanes`: their host pages must fit the ring (HostKvRingFull), and the first layers start staging.
pub fn begin(p: *Pager, lanes: []const u32) !void {
    if (p.step != null) return error.HostKvStepOpen;
    if (p.lost) return error.HostKvFenceLost;
    p.step = try walk(p, lanes);
    const first = @min(p.plan.groups(), p.plan.geometry.layers);
    while (p.step.?.next_prefetch < first) prefetchNext(p) catch |e| {
        abort(p);
        return e;
    };
}

fn walk(p: *Pager, lanes: []const u32) !Step {
    var s: Step = .{};
    errdefer s.deinit(p.gpa);
    for (lanes) |id| {
        const l = try laneOf(p, id);
        try s.starts.append(p.gpa, @intCast(s.frames.items.len));
        for (l) |pg| switch (pg.place) {
            .device => |f| try entry(p.gpa, &s, f, none),
            .spilling => |m| try entry(p.gpa, &s, m.frame, none), // the frame holds the rows until the copy is reaped
            .host => |slot| {
                try entry(p.gpa, &s, none, @intCast(s.slots.items.len));
                try s.slots.append(p.gpa, slot);
            },
        };
    }
    try s.starts.append(p.gpa, @intCast(s.frames.items.len));
    if (s.slots.items.len > p.plan.ring_pages) return error.HostKvRingFull;
    try s.table.resize(p.gpa, s.frames.items.len);
    return s;
}

fn laneOf(p: *Pager, id: u32) ![]const @import("pager.zig").Page {
    if (id >= p.lanes.items.len) return error.HostKvNoLane;
    if (!p.lanes.items[id].open) return error.HostKvLaneClosed;
    return p.lanes.items[id].pages.items;
}

fn entry(gpa: Allocator, s: *Step, frame: u32, ring: u32) !void {
    try s.frames.append(gpa, frame);
    try s.ring_of.append(gpa, ring);
}

fn ringAddress(p: *const Pager, group: usize, index: usize) u64 {
    return p.ring.ptr + (group * p.plan.ring_pages + index) * p.plan.geometry.layerBytes();
}

/// Stage the next layer's host rows into its ring group, after attention finished reading that group's last layer.
fn prefetchNext(p: *Pager) !void {
    const s = &p.step.?;
    const layer_index = s.next_prefetch;
    s.next_prefetch += 1;
    if (s.slots.items.len == 0) return;
    errdefer s.failed = true;
    const g = layer_index % p.plan.groups();
    try p.copy.wait(p.read[g]);
    const lb = p.plan.geometry.layerBytes();
    for (s.slots.items, 0..) |slot, j| {
        const src = p.store.page(slot)[@as(usize, layer_index) * lb ..][0..lb];
        try p.d.check(p.d.api.cuMemcpyHtoDAsync_v2(ringAddress(p, g, j), src.ptr, lb, p.copy.handle), "cuMemcpyHtoDAsync");
    }
    try p.copied[g].record(p.copy);
}

/// Layer `l`'s table, every walked lane's pages in order (Step.lane splits it); attention on compute reads after it.
pub fn layer(p: *Pager, l: u32) ![]const u64 {
    const s = &(p.step orelse return error.HostKvNoStep);
    if (s.failed) return error.HostKvStepFailed;
    if (l != s.next_layer or l >= p.plan.geometry.layers) return error.HostKvLayerOrder;
    const g = l % p.plan.groups();
    if (s.slots.items.len > 0) p.compute.wait(p.copied[g]) catch |e| {
        s.failed = true;
        return e;
    };
    const lb = p.plan.geometry.layerBytes();
    for (s.table.items, s.frames.items, s.ring_of.items) |*out, f, r| {
        out.* = if (f != none) p.frameAddress(f) + @as(u64, l) * lb else ringAddress(p, g, r);
    }
    return s.table.items;
}

/// Attention for layer `l` is queued on compute: its ring group may be refilled once those reads finish.
pub fn done(p: *Pager, l: u32) !void {
    const s = &(p.step orelse return error.HostKvNoStep);
    if (s.failed) return error.HostKvStepFailed;
    if (l != s.next_layer) return error.HostKvLayerOrder;
    if (s.slots.items.len > 0) p.read[l % p.plan.groups()].record(p.compute) catch |e| {
        s.failed = true;
        return e;
    };
    s.next_layer += 1;
    if (s.next_prefetch < p.plan.geometry.layers) prefetchNext(p) catch |e| return e;
}

/// Close a walk whose every layer is done.
pub fn end(p: *Pager) !void {
    const s = &(p.step orelse return error.HostKvNoStep);
    if (s.next_layer != p.plan.geometry.layers) return error.HostKvLayerOrder;
    s.deinit(p.gpa);
    p.step = null;
}

/// Close a walk that stopped early: each ring group's next refill waits for the reads already queued.
pub fn abort(p: *Pager) void {
    var s = p.step orelse return;
    if (s.slots.items.len > 0) for (p.read) |e| e.record(p.compute) catch {
        p.lost = true; // the ring cannot be refilled safely until both streams drain
    };
    s.deinit(p.gpa);
    p.step = null;
}
