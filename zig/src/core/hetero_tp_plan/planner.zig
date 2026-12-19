const std = @import("std");
const topology = @import("topology.zig");
const DeviceNode = topology.DeviceNode;
const FabricLink = topology.FabricLink;

pub const ModelSpec = struct {
    num_layers: u32,
    layer_weight_bytes: u64,
    embed_head_bytes: u64,
    kv_bytes_per_layer: u64,
    head_count: u32,
    kv_head_count: u32,
    reserve_headroom_bps: u16,
};

pub const Options = struct {
    tp_min_bw_gbps: u32 = 200,
    tp_max_rtt_us: u32 = 10,
};

pub const Mode = enum { tp, asymmetric_pp, hybrid };
pub const Error = topology.Error || std.mem.Allocator.Error || error{
    InvalidModel,
    InvalidOptions,
    InsufficientDeviceMemory,
    InsufficientClusterMemory,
};

pub const Diagnostics = struct {
    required_bytes: u128 = 0,
    usable_bytes: u128 = 0,
    // Exact aggregate deficit; zero on placement fragmentation despite sufficient aggregate memory.
    deficit_bytes: u128 = 0,
    placement_limited: bool = false,
};

pub const Placement = struct {
    device_id: u32,
    rank: u32,
    stage_index: u32,
    tp_rank: u32,
    tp_size: u32,
    start_layer: u32,
    end_layer: u32,
    usable_vram_bytes: u64,
    planned_vram_bytes: u64,
};

pub const Stage = struct {
    start_layer: u32,
    end_layer: u32,
    member_offset: u32,
    member_count: u32,
    owns_embed_head: bool,
};

pub const Plan = struct {
    mode: Mode,
    placements: []Placement,
    stages: []Stage,
    member_ranks: []u32,
    // These are canonical ranks, always 0 -> 1 -> ... -> N-1, including hybrid plans.
    reduction_order: []u32,

    pub fn deinit(self: *Plan, allocator: std.mem.Allocator) void {
        allocator.free(self.reduction_order);
        allocator.free(self.member_ranks);
        allocator.free(self.stages);
        allocator.free(self.placements);
        self.* = undefined;
    }
};

const Group = struct {
    offset: usize,
    count: usize,
    capacity: u32 = 0,
    layers: u32 = 0,
    weight: u128 = 0,
    remainder: u128 = 0,
    awarded: bool = false,
};

const Layout = union(enum) {
    admission_refused,
    capacity_refused,
    anchor: usize,
};

// Seals attest runtime arithmetic; this opt-in planner neither executes nor qualifies GPU reductions.
pub fn plan(
    allocator: std.mem.Allocator,
    model: ModelSpec,
    devices: []const DeviceNode,
    links: []const FabricLink,
    options: Options,
    diagnostics: *Diagnostics,
) Error!Plan {
    diagnostics.* = .{};
    try topology.validate(devices, links);
    if (model.num_layers == 0 or model.layer_weight_bytes == 0 or model.head_count == 0 or
        model.kv_head_count == 0 or model.kv_head_count > model.head_count or
        model.head_count % model.kv_head_count != 0 or model.reserve_headroom_bps > 10000)
        return error.InvalidModel;
    if (options.tp_min_bw_gbps == 0) return error.InvalidOptions;
    const layer_bytes = std.math.add(u64, model.layer_weight_bytes, model.kv_bytes_per_layer) catch
        return error.ArithmeticOverflow;
    diagnostics.required_bytes = @as(u128, layer_bytes) * model.num_layers + model.embed_head_bytes;
    const sorted = try topology.canonical(allocator, devices);
    defer allocator.free(sorted);
    const usable = try allocator.alloc(u64, sorted.len);
    defer allocator.free(usable);
    for (sorted, usable) |device, *bytes| {
        bytes.* = try topology.usableBytes(device, model.reserve_headroom_bps);
        diagnostics.usable_bytes += bytes.*;
    }
    diagnostics.deficit_bytes = diagnostics.required_bytes -| diagnostics.usable_bytes;
    for (usable) |bytes| if (bytes == 0) {
        diagnostics.placement_limited = diagnostics.deficit_bytes == 0;
        return error.InsufficientDeviceMemory;
    };
    const seen = try allocator.alloc(bool, sorted.len);
    defer allocator.free(seen);
    try connected(sorted, links, seen);
    if (diagnostics.deficit_bytes != 0) return error.InsufficientClusterMemory;
    const groups = try allocator.alloc(Group, sorted.len);
    defer allocator.free(groups);
    const members = try allocator.alloc(u32, sorted.len);
    errdefer allocator.free(members);
    for (members, 0..) |*member, i| member.* = @intCast(i);
    groups[0] = .{ .offset = 0, .count = sorted.len };
    var count: usize = 1;
    var mode: Mode = .tp;
    var chosen: Layout = .capacity_refused;
    if (sorted.len > 1 and divisible(model, sorted.len) and clique(sorted, links, members, options)) {
        chosen = try layout(model, sorted, usable, groups[0..1], members);
    }
    if (chosen != .anchor) {
        count = makeGroups(model, sorted, links, options, groups, members, seen);
        mode = if (count < sorted.len) .hybrid else .asymmetric_pp;
        chosen = try layout(model, sorted, usable, groups[0..count], members);
    }
    if (chosen != .anchor and count < sorted.len) {
        for (groups, members, 0..) |*group, *member, i| {
            group.* = .{ .offset = i, .count = 1 };
            member.* = @intCast(i);
        }
        count = sorted.len;
        mode = .asymmetric_pp;
        chosen = try layout(model, sorted, usable, groups, members);
    }
    const anchor = switch (chosen) {
        .anchor => |value| value,
        else => {
            diagnostics.placement_limited = true;
            return if (chosen == .admission_refused) error.InsufficientDeviceMemory else error.InsufficientClusterMemory;
        },
    };
    const placements = try allocator.alloc(Placement, sorted.len);
    errdefer allocator.free(placements);
    const stages = try allocator.alloc(Stage, count);
    errdefer allocator.free(stages);
    const order = try allocator.alloc(u32, sorted.len);
    errdefer allocator.free(order);
    var start: u32 = 0;
    for (groups[0..count], stages, 0..) |group, *stage, g| {
        const end = start + group.layers;
        const embed = if (g == anchor) ceil(model.embed_head_bytes, group.count) else 0;
        const per_layer = try shardBytes(model, group.count);
        stage.* = .{
            .start_layer = start,
            .end_layer = end,
            .member_offset = @intCast(group.offset),
            .member_count = @intCast(group.count),
            .owns_embed_head = g == anchor,
        };
        for (members[group.offset..][0..group.count], 0..) |rank, tp_rank| {
            placements[rank] = .{
                .device_id = sorted[rank].device_id,
                .rank = rank,
                .stage_index = @intCast(g),
                .tp_rank = @intCast(tp_rank),
                .tp_size = @intCast(group.count),
                .start_layer = start,
                .end_layer = end,
                .usable_vram_bytes = usable[rank],
                .planned_vram_bytes = @intCast(@as(u128, per_layer) * group.layers + embed),
            };
        }
        start = end;
    }
    for (order, 0..) |*rank, i| rank.* = @intCast(i);
    return .{ .mode = mode, .placements = placements, .stages = stages, .member_ranks = members, .reduction_order = order };
}

fn connected(devices: []const DeviceNode, links: []const FabricLink, seen: []bool) Error!void {
    @memset(seen, false);
    seen[0] = true;
    var changed = true;
    while (changed) {
        changed = false;
        for (devices, 0..) |a, i| {
            if (!seen[i]) continue;
            for (devices, 0..) |b, j| {
                if (!seen[j] and topology.findLink(links, a.device_id, b.device_id) != null) {
                    seen[j] = true;
                    changed = true;
                }
            }
        }
    }
    for (seen) |present| if (!present) return error.DisconnectedTopology;
}

fn fast(a: DeviceNode, b: DeviceNode, links: []const FabricLink, options: Options) bool {
    const link = topology.findLink(links, a.device_id, b.device_id) orelse return false;
    if (link.bw_gbps < options.tp_min_bw_gbps or link.rtt_us > options.tp_max_rtt_us) return false;
    if ((link.kind == .pcie_p2p or link.kind == .roce_rdma) and
        (a.pcie_relaxed_ordering or b.pcie_relaxed_ordering)) return false;
    return true;
}

fn clique(devices: []const DeviceNode, links: []const FabricLink, members: []const u32, options: Options) bool {
    for (members, 0..) |a, i| {
        for (members[0..i]) |b| if (!fast(devices[a], devices[b], links, options)) return false;
    }
    return true;
}

fn divisible(model: ModelSpec, count: usize) bool {
    return model.head_count % count == 0 and model.kv_head_count % count == 0;
}

// Canonical greedy cliques avoid an exponential topology search; singleton PP remains a fallback.
fn makeGroups(
    model: ModelSpec,
    devices: []const DeviceNode,
    links: []const FabricLink,
    options: Options,
    groups: []Group,
    members: []u32,
    assigned: []bool,
) usize {
    @memset(assigned, false);
    var offset: usize = 0;
    var count: usize = 0;
    for (devices, 0..) |_, first| {
        if (assigned[first]) continue;
        var n: usize = 0;
        for (first..devices.len) |candidate| {
            if (assigned[candidate]) continue;
            var fits = true;
            for (members[offset..][0..n]) |rank| {
                if (!fast(devices[rank], devices[candidate], links, options)) fits = false;
            }
            if (fits) {
                members[offset + n] = @intCast(candidate);
                n += 1;
            }
        }
        while (!divisible(model, n)) n -= 1;
        groups[count] = .{ .offset = offset, .count = n };
        for (members[offset..][0..n]) |rank| assigned[rank] = true;
        offset += n;
        count += 1;
    }
    return count;
}

fn ceil(bytes: u64, count: usize) u64 {
    const n: u64 = @intCast(count);
    return bytes / n + @intFromBool(bytes % n != 0);
}

fn shardBytes(model: ModelSpec, count: usize) Error!u64 {
    return std.math.add(u64, ceil(model.layer_weight_bytes, count), ceil(model.kv_bytes_per_layer, count)) catch
        error.ArithmeticOverflow;
}

fn capacity(model: ModelSpec, usable: []const u64, group: Group, members: []const u32, embed: bool) Error!u32 {
    const per_layer = try shardBytes(model, group.count);
    const fixed = if (embed) ceil(model.embed_head_bytes, group.count) else 0;
    var layers: u64 = model.num_layers;
    for (members[group.offset..][0..group.count]) |rank| {
        if (usable[rank] < fixed) return 0;
        layers = @min(layers, (usable[rank] - fixed) / per_layer);
    }
    return @intCast(layers);
}

fn layout(model: ModelSpec, devices: []const DeviceNode, usable: []const u64, groups: []Group, members: []const u32) Error!Layout {
    var best: ?usize = null;
    var best_capacity: u64 = 0;
    for (groups, 0..) |_, anchor| {
        var fits = true;
        var total: u64 = 0;
        for (groups, 0..) |group, i| {
            const available = try capacity(model, usable, group, members, i == anchor);
            if (available == 0) {
                fits = false;
                break;
            }
            total += available;
        }
        if (!fits) continue;
        if (best == null or total > best_capacity) {
            best = anchor;
            best_capacity = total;
        }
    }
    if (best == null) return .admission_refused;
    if (best_capacity < model.num_layers) return .capacity_refused;
    for (groups, 0..) |*group, i| {
        group.capacity = try capacity(model, usable, group.*, members, i == best.?);
        group.layers = 0;
        group.weight = 0;
        for (members[group.offset..][0..group.count]) |rank| {
            group.weight = std.math.add(u128, group.weight, @as(u128, usable[rank]) * devices[rank].mem_bw_gbps) catch
                return error.ArithmeticOverflow;
        }
    }
    try apportion(groups, model.num_layers);
    return .{ .anchor = best.? };
}

// Capped Hamilton apportionment repeats only when a stage saturates, with canonical remainder ties.
fn apportion(groups: []Group, layers: u32) Error!void {
    var remaining = layers;
    while (remaining > 0) {
        var weight: u128 = 0;
        for (groups) |group| if (group.layers < group.capacity) {
            weight = std.math.add(u128, weight, group.weight) catch return error.ArithmeticOverflow;
        };
        var saturated = false;
        for (groups) |*group| {
            if (group.layers == group.capacity) continue;
            const numerator = std.math.mul(u128, remaining, group.weight) catch return error.ArithmeticOverflow;
            if (numerator / weight >= group.capacity - group.layers) {
                group.awarded = true;
                saturated = true;
            } else group.awarded = false;
        }
        if (saturated) {
            for (groups) |*group| if (group.layers < group.capacity and group.awarded) {
                remaining -= group.capacity - group.layers;
                group.layers = group.capacity;
            };
            continue;
        }
        const round_layers = remaining;
        for (groups) |*group| {
            group.awarded = group.layers == group.capacity;
            if (group.awarded) continue;
            const numerator = std.math.mul(u128, round_layers, group.weight) catch return error.ArithmeticOverflow;
            const share: u32 = @intCast(numerator / weight);
            group.layers += share;
            remaining -= share;
            group.remainder = numerator % weight;
        }
        while (remaining > 0) : (remaining -= 1) {
            var best: ?usize = null;
            for (groups, 0..) |group, i| {
                if (!group.awarded and (best == null or group.remainder > groups[best.?].remainder)) best = i;
            }
            groups[best.?].layers += 1;
            groups[best.?].awarded = true;
        }
    }
}
