const std = @import("std");
const h = @import("root.zig");
const t = std.testing;
const gb: u64 = 1_000_000_000;

fn node(id: u32, bytes: u64) h.DeviceNode {
    return .{
        .device_id = id,
        .vendor = .nvidia,
        .free_vram_bytes = bytes,
        .mem_bw_gbps = 1000,
        .compute_tflops = 100,
        .exactness_seal = @splat(7),
        .pcie_relaxed_ordering = false,
    };
}

fn model(layers: u32, bytes: u64) h.ModelSpec {
    return .{
        .num_layers = layers,
        .layer_weight_bytes = bytes,
        .embed_head_bytes = 0,
        .kv_bytes_per_layer = 0,
        .head_count = 32,
        .kv_head_count = 8,
        .reserve_headroom_bps = 0,
    };
}

fn link(a: u32, b: u32, kind: h.FabricKind, bw: u32) h.FabricLink {
    return .{ .from_device_id = a, .to_device_id = b, .kind = kind, .bw_gbps = bw, .rtt_us = 2 };
}

fn make(m: h.ModelSpec, nodes: []const h.DeviceNode, links: []const h.FabricLink) !h.Plan {
    var diagnostic: h.Diagnostics = .{};
    return h.plan(t.allocator, m, nodes, links, .{}, &diagnostic);
}

// The oracle recomputes charges, coverage, rank membership and divisibility from public output alone.
fn verify(p: h.Plan, m: h.ModelSpec, nodes: []const h.DeviceNode) !void {
    try t.expectEqual(nodes.len, p.placements.len);
    try t.expectEqual(nodes.len, p.member_ranks.len);
    var cursor: u32 = 0;
    var embeds: u32 = 0;
    var members: usize = 0;
    for (p.stages, 0..) |stage, stage_index| {
        try t.expectEqual(cursor, stage.start_layer);
        try t.expect(stage.end_layer >= stage.start_layer);
        try t.expectEqual(members, stage.member_offset);
        try t.expect(stage.member_count > 0);
        try t.expectEqual(@as(u32, 0), m.kv_head_count % stage.member_count);
        try t.expectEqual(@as(u32, 0), m.head_count % stage.member_count);
        embeds += @intFromBool(stage.owns_embed_head);
        const n = stage.member_count;
        const per_layer = m.layer_weight_bytes / n + @intFromBool(m.layer_weight_bytes % n != 0) +
            m.kv_bytes_per_layer / n + @intFromBool(m.kv_bytes_per_layer % n != 0);
        const fixed = if (stage.owns_embed_head)
            m.embed_head_bytes / n + @intFromBool(m.embed_head_bytes % n != 0)
        else
            0;
        for (p.member_ranks[stage.member_offset..][0..n], 0..) |rank, tp_rank| {
            const place = p.placements[rank];
            try t.expectEqual(stage_index, place.stage_index);
            try t.expectEqual(tp_rank, place.tp_rank);
            try t.expectEqual(n, place.tp_size);
            try t.expectEqual(cursor, place.start_layer);
            try t.expectEqual(stage.end_layer, place.end_layer);
            const charge: u128 = @as(u128, per_layer) * (stage.end_layer - cursor) + fixed;
            try t.expectEqual(charge, place.planned_vram_bytes);
            try t.expect(charge <= place.usable_vram_bytes);
            try t.expect(@as(u128, per_layer) + fixed <= place.usable_vram_bytes);
        }
        members += n;
        cursor = stage.end_layer;
    }
    try t.expectEqual(m.num_layers, cursor);
    try t.expectEqual(@as(u32, 1), embeds);
    try t.expectEqual(nodes.len, members);
    for (p.placements, p.reduction_order, 0..) |place, rank, i| {
        try t.expectEqual(i, rank);
        try t.expectEqual(i, place.rank);
        if (i > 0) try t.expect(p.placements[i - 1].device_id < place.device_id);
        var found = false;
        for (nodes) |device| {
            if (place.device_id != device.device_id) continue;
            found = true;
            const usable = @as(u128, device.free_vram_bytes) * (10000 - @as(u128, m.reserve_headroom_bps)) / 10000;
            try t.expectEqual(usable, place.usable_vram_bytes);
        }
        try t.expect(found);
        var occurrences: usize = 0;
        for (p.member_ranks) |member| occurrences += @intFromBool(member == rank);
        try t.expectEqual(@as(usize, 1), occurrences);
    }
}

fn ranges(p: h.Plan, ends: []const u32) !void {
    try t.expectEqual(ends.len, p.stages.len);
    for (p.stages, ends) |stage, end| try t.expectEqual(end, stage.end_layer);
}

test "heterogeneous plan: asymmetric 32 GB and 128 GB exact ranges and headroom" {
    var nodes = [_]h.DeviceNode{ node(20, 128 * gb), node(10, 32 * gb) };
    nodes[0].vendor = .apple;
    const links = [_]h.FabricLink{link(20, 10, .thunderbolt5, 80)};
    var m = model(80, gb);
    m.embed_head_bytes = 2 * gb;
    m.reserve_headroom_bps = 1000;
    var p = try make(m, &nodes, &links);
    defer p.deinit(t.allocator);
    try t.expectEqual(h.Mode.asymmetric_pp, p.mode);
    try ranges(p, &.{ 16, 80 });
    try t.expect(p.stages[1].owns_embed_head);
    try verify(p, m, &nodes);
}

test "heterogeneous plan: four 96 GB cards with 24 GB occupied exact saturated assignment" {
    const nodes = [_]h.DeviceNode{ node(4, 96 * gb), node(2, 96 * gb), node(3, 72 * gb), node(1, 96 * gb) };
    const links = [_]h.FabricLink{
        link(1, 2, .ethernet, 10), link(2, 3, .usb4, 40), link(3, 4, .thunderbolt5, 80),
    };
    var m = model(120, 2 * gb);
    m.kv_bytes_per_layer = gb;
    var p = try make(m, &nodes, &links);
    defer p.deinit(t.allocator);
    try t.expectEqual(h.Mode.asymmetric_pp, p.mode);
    try ranges(p, &.{ 32, 64, 88, 120 });
    try verify(p, m, &nodes);
}

test "heterogeneous plan: fast fabric admits TP at inclusive bandwidth and RTT thresholds" {
    const nodes = [_]h.DeviceNode{ node(8, 1000), node(2, 1000) };
    const kinds = [_]h.FabricKind{ .nvlink, .pcie_p2p, .roce_rdma };
    for (kinds) |kind| {
        var links = [_]h.FabricLink{link(8, 2, kind, 200)};
        links[0].rtt_us = 10;
        var m = model(4, 101);
        m.kv_bytes_per_layer = 11;
        m.embed_head_bytes = 13;
        var p = try make(m, &nodes, &links);
        defer p.deinit(t.allocator);
        try t.expectEqual(h.Mode.tp, p.mode);
        try t.expectEqual(@as(u64, 235), p.placements[0].planned_vram_bytes);
        try verify(p, m, &nodes);
    }
}

test "heterogeneous plan: slow fabric latency missing edges indivisible KV and relaxed PCIe refuse TP" {
    var nodes = [_]h.DeviceNode{ node(1, 1000), node(2, 1000) };
    const m = model(4, 100);
    var links = [_]h.FabricLink{link(1, 2, .nvlink, 200)};
    for ([_]h.FabricKind{ .usb4, .ethernet, .thunderbolt5 }) |kind| {
        links[0] = link(1, 2, kind, 80);
        var p = try make(m, &nodes, &links);
        defer p.deinit(t.allocator);
        try t.expectEqual(h.Mode.asymmetric_pp, p.mode);
        try verify(p, m, &nodes);
    }
    links[0] = link(1, 2, .nvlink, 199);
    var bandwidth = try make(m, &nodes, &links);
    defer bandwidth.deinit(t.allocator);
    try t.expectEqual(h.Mode.asymmetric_pp, bandwidth.mode);
    links[0] = link(1, 2, .nvlink, 200);
    links[0].rtt_us = 11;
    var latency = try make(m, &nodes, &links);
    defer latency.deinit(t.allocator);
    try t.expectEqual(h.Mode.asymmetric_pp, latency.mode);
    links[0] = link(1, 2, .pcie_p2p, 200);
    nodes[0].pcie_relaxed_ordering = true;
    var relaxed = try make(m, &nodes, &links);
    defer relaxed.deinit(t.allocator);
    try t.expectEqual(h.Mode.asymmetric_pp, relaxed.mode);
    nodes[0].pcie_relaxed_ordering = false;
    var odd = m;
    odd.head_count = 21;
    odd.kv_head_count = 7;
    var indivisible = try make(odd, &nodes, &links);
    defer indivisible.deinit(t.allocator);
    try t.expectEqual(h.Mode.asymmetric_pp, indivisible.mode);
    const three = [_]h.DeviceNode{ node(1, 1000), node(2, 1000), node(3, 1000) };
    const chain = [_]h.FabricLink{ link(1, 2, .nvlink, 200), link(2, 3, .nvlink, 200) };
    var partial = try make(model(6, 100), &three, &chain);
    defer partial.deinit(t.allocator);
    try t.expect(partial.mode != .tp);
    try verify(partial, model(6, 100), &three);
}

test "heterogeneous plan: per-rank fit refuses empty PP fallback despite large aggregate memory" {
    const nodes = [_]h.DeviceNode{ node(1, 60), node(2, 1000) };
    const links = [_]h.FabricLink{link(1, 2, .nvlink, 200)};
    const m = model(8, 100);
    try t.expectError(error.InsufficientDeviceMemory, make(m, &nodes, &links));
}

test "heterogeneous plan: hybrid nonadjacent canonical ranks and slow stage boundary" {
    const nodes = [_]h.DeviceNode{ node(1, 10), node(2, 10), node(3, 10), node(4, 10) };
    const links = [_]h.FabricLink{
        link(1, 3, .nvlink, 200), link(2, 4, .roce_rdma, 200), link(1, 2, .ethernet, 10),
    };
    var m = model(4, 8);
    m.kv_bytes_per_layer = 2;
    var p = try make(m, &nodes, &links);
    defer p.deinit(t.allocator);
    try t.expectEqual(h.Mode.hybrid, p.mode);
    try ranges(p, &.{ 2, 4 });
    try t.expectEqualSlices(u32, &.{ 0, 2, 1, 3 }, p.member_ranks);
    try t.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, p.reduction_order);
    try verify(p, m, &nodes);
}

test "heterogeneous plan: hybrid embeds charged once and rounded shard padding can force singleton PP" {
    const nodes = [_]h.DeviceNode{ node(1, 6), node(2, 6), node(3, 6) };
    const links = [_]h.FabricLink{ link(1, 2, .nvlink, 200), link(2, 3, .usb4, 40) };
    var m = model(3, 3);
    m.embed_head_bytes = 3;
    var p = try make(m, &nodes, &links);
    defer p.deinit(t.allocator);
    try t.expectEqual(h.Mode.hybrid, p.mode);
    try verify(p, m, &nodes);
    m.num_layers = 3;
    m.embed_head_bytes = 0;
    const uneven = [_]h.DeviceNode{ node(1, 5), node(2, 3), node(3, 5) };
    var fallback = try make(m, &uneven, &links);
    defer fallback.deinit(t.allocator);
    try t.expectEqual(h.Mode.asymmetric_pp, fallback.mode);
    try verify(fallback, m, &uneven);
}

test "heterogeneous plan: bandwidth weights Hamilton remainders and saturation" {
    var nodes = [_]h.DeviceNode{ node(1, 100), node(2, 100), node(3, 100) };
    nodes[0].mem_bw_gbps = 1;
    nodes[1].mem_bw_gbps = 2;
    nodes[2].mem_bw_gbps = 3;
    const links = [_]h.FabricLink{ link(1, 2, .usb4, 40), link(2, 3, .usb4, 40) };
    var p = try make(model(5, 1), &nodes, &links);
    defer p.deinit(t.allocator);
    try ranges(p, &.{ 1, 3, 5 });
    nodes[2].free_vram_bytes = 1;
    nodes[2].mem_bw_gbps = 10000;
    var saturated = try make(model(10, 1), &nodes, &links);
    defer saturated.deinit(t.allocator);
    try ranges(saturated, &.{ 3, 9, 10 });
    try verify(saturated, model(10, 1), &nodes);
}

fn same(a: h.Plan, b: h.Plan) !void {
    try t.expectEqual(a.mode, b.mode);
    try t.expectEqualDeep(a.placements, b.placements);
    try t.expectEqualDeep(a.stages, b.stages);
    try t.expectEqualSlices(u32, a.member_ranks, b.member_ranks);
    try t.expectEqualSlices(u32, a.reduction_order, b.reduction_order);
}

fn permutations(nodes: []h.DeviceNode, depth: usize, m: h.ModelSpec, links: []const h.FabricLink, reference: h.Plan, n: *u32) !void {
    if (depth == nodes.len) {
        var p = try make(m, nodes, links);
        defer p.deinit(t.allocator);
        try same(reference, p);
        try verify(p, m, nodes);
        n.* += 1;
        return;
    }
    for (depth..nodes.len) |i| {
        std.mem.swap(h.DeviceNode, &nodes[depth], &nodes[i]);
        try permutations(nodes, depth + 1, m, links, reference, n);
        std.mem.swap(h.DeviceNode, &nodes[depth], &nodes[i]);
    }
}

test "heterogeneous plan: all 24 device permutations in TP PP and hybrid with reversed links" {
    var nodes = [_]h.DeviceNode{ node(40, 100), node(10, 100), node(30, 75), node(20, 100) };
    const ids = [_]u32{ 10, 20, 30, 40 };
    const m = model(8, 10);
    for ([_]h.Mode{ .tp, .asymmetric_pp, .hybrid }) |mode| {
        var links: [6]h.FabricLink = undefined;
        var at: usize = 0;
        for (ids, 0..) |a, i| {
            for (ids[i + 1 ..]) |b| {
                const fast_pair = mode == .tp or (mode == .hybrid and ((a == 10 and b == 30) or (a == 20 and b == 40)));
                links[at] = link(a, b, if (fast_pair) .nvlink else .usb4, if (fast_pair) 200 else 40);
                at += 1;
            }
        }
        var reference = try make(m, &nodes, &links);
        defer reference.deinit(t.allocator);
        try t.expectEqual(mode, reference.mode);
        std.mem.reverse(h.FabricLink, &links);
        for (&links) |*edge| std.mem.swap(u32, &edge.from_device_id, &edge.to_device_id);
        var n: u32 = 0;
        try permutations(&nodes, 0, m, &links, reference, &n);
        try t.expectEqual(@as(u32, 24), n);
    }
}

test "heterogeneous plan: exact aggregate deficits include KV embeddings and floored headroom" {
    const nodes = [_]h.DeviceNode{ node(1, 101), node(2, 101) };
    const links = [_]h.FabricLink{link(1, 2, .ethernet, 10)};
    var m = model(10, 20);
    m.kv_bytes_per_layer = 2;
    m.embed_head_bytes = 10;
    m.reserve_headroom_bps = 1000;
    var d: h.Diagnostics = .{};
    try t.expectError(error.InsufficientClusterMemory, h.plan(t.allocator, m, &nodes, &links, .{}, &d));
    try t.expectEqual(@as(u128, 230), d.required_bytes);
    try t.expectEqual(@as(u128, 180), d.usable_bytes);
    try t.expectEqual(@as(u128, 50), d.deficit_bytes);
    m = model(1, 100);
    const fragments = [_]h.DeviceNode{ node(1, 60), node(2, 60) };
    try t.expectError(error.InsufficientDeviceMemory, h.plan(t.allocator, m, &fragments, &links, .{}, &d));
    try t.expectEqual(@as(u128, 0), d.deficit_bytes);
    try t.expect(d.placement_limited);
    const max = std.math.maxInt(u64);
    const single = [_]h.DeviceNode{node(1, 1)};
    m = model(std.math.maxInt(u32), max);
    try t.expectError(error.InsufficientClusterMemory, h.plan(t.allocator, m, &single, &.{}, .{}, &d));
    try t.expectEqual(@as(u128, max) * std.math.maxInt(u32) - 1, d.deficit_bytes);
}

test "heterogeneous plan: fail closed validation overflow and zero negative controls" {
    var nodes = [_]h.DeviceNode{ node(1, 100), node(2, 100) };
    var links = [_]h.FabricLink{link(1, 2, .nvlink, 200)};
    const m = model(1, 10);
    try t.expectError(error.EmptyCluster, make(m, &.{}, &.{}));
    nodes[1].device_id = 1;
    try t.expectError(error.DuplicateDeviceId, make(m, &nodes, &links));
    nodes[1] = node(2, 100);
    nodes[1].exactness_seal[31] = 8;
    try t.expectError(error.ExactnessSealMismatch, make(m, &nodes, &links));
    nodes[1] = node(2, 0);
    try t.expectError(error.InvalidDeviceMemory, make(m, &nodes, &links));
    nodes[1] = node(2, 100);
    nodes[1].mem_bw_gbps = 0;
    try t.expectError(error.InvalidDeviceMemory, make(m, &nodes, &links));
    nodes[1] = node(2, 100);
    for (0..7) |case| {
        var bad = m;
        switch (case) {
            0 => bad.num_layers = 0,
            1 => bad.layer_weight_bytes = 0,
            2 => bad.head_count = 0,
            3 => bad.kv_head_count = 0,
            4 => bad.kv_head_count = 33,
            5 => bad.kv_head_count = 3,
            6 => bad.reserve_headroom_bps = 10001,
            else => unreachable,
        }
        try t.expectError(error.InvalidModel, make(bad, &nodes, &links));
    }
    var overflow = m;
    overflow.layer_weight_bytes = std.math.maxInt(u64);
    overflow.kv_bytes_per_layer = 1;
    try t.expectError(error.ArithmeticOverflow, make(overflow, &nodes, &links));
    var d: h.Diagnostics = .{};
    try t.expectError(error.InvalidOptions, h.plan(t.allocator, m, &nodes, &links, .{ .tp_min_bw_gbps = 0 }, &d));
    try t.expectError(error.DisconnectedTopology, make(m, &nodes, &.{}));
    for (0..3) |case| {
        links[0] = link(1, 2, .nvlink, 200);
        switch (case) {
            0 => links[0].to_device_id = 1,
            1 => links[0].to_device_id = 3,
            2 => links[0].bw_gbps = 0,
            else => unreachable,
        }
        try t.expectError(error.InvalidFabricLink, make(m, &nodes, &links));
    }
    const duplicates = [_]h.FabricLink{ link(1, 2, .nvlink, 200), link(2, 1, .usb4, 40) };
    try t.expectError(error.DuplicateFabricLink, make(m, &nodes, &duplicates));
    var reserved = m;
    reserved.reserve_headroom_bps = 10000;
    try t.expectError(error.InsufficientDeviceMemory, make(reserved, &nodes, &.{link(1, 2, .usb4, 40)}));
}

fn allocations(allocator: std.mem.Allocator, mode: h.Mode) !void {
    const nodes = [_]h.DeviceNode{ node(1, 100), node(2, 100), node(3, 100), node(4, 100) };
    var links = [_]h.FabricLink{
        link(1, 2, .nvlink, 200), link(1, 3, .nvlink, 200), link(1, 4, .nvlink, 200),
        link(2, 3, .nvlink, 200), link(2, 4, .nvlink, 200), link(3, 4, .nvlink, 200),
    };
    for (&links) |*edge| {
        if (mode == .asymmetric_pp or (mode == .hybrid and !(edge.from_device_id == 1 and edge.to_device_id == 2)))
            edge.bw_gbps = 40;
    }
    var d: h.Diagnostics = .{};
    var p = try h.plan(allocator, model(8, 10), &nodes, &links, .{}, &d);
    defer p.deinit(allocator);
    try t.expectEqual(mode, p.mode);
    try verify(p, model(8, 10), &nodes);
}

test "heterogeneous plan: allocation failures on every successful mode" {
    for ([_]h.Mode{ .tp, .asymmetric_pp, .hybrid }) |mode|
        try t.checkAllAllocationFailures(t.allocator, allocations, .{mode});
}

test "heterogeneous plan: exhaustive small PP capacity oracle" {
    const links = [_]h.FabricLink{link(1, 2, .ethernet, 10)};
    var checked: usize = 0;
    for (1..9) |a| {
        for (1..9) |b| {
            const nodes = [_]h.DeviceNode{ node(1, a), node(2, b) };
            for (1..4) |layer| {
                for (0..7) |embed| {
                    for (1..5) |layers| {
                        var m = model(@intCast(layers), layer);
                        m.embed_head_bytes = embed;
                        const admit_a = a >= embed and (a - embed) / layer > 0 and b / layer > 0;
                        const admit_b = b >= embed and a / layer > 0 and (b - embed) / layer > 0;
                        const feasible = (admit_a and (a - embed) / layer + b / layer >= layers) or
                            (admit_b and a / layer + (b - embed) / layer >= layers);
                        if (feasible) {
                            var p = try make(m, &nodes, &links);
                            defer p.deinit(t.allocator);
                            try verify(p, m, &nodes);
                        } else {
                            const expected = if (a + b < layers * layer + embed or admit_a or admit_b)
                                error.InsufficientClusterMemory
                            else
                                error.InsufficientDeviceMemory;
                            try t.expectError(expected, make(m, &nodes, &links));
                        }
                        checked += 1;
                    }
                }
            }
        }
    }
    try t.expectEqual(@as(usize, 5376), checked);
}

test "heterogeneous plan: full width memory totals ceil rounding and one device" {
    const max = std.math.maxInt(u64);
    const nodes = [_]h.DeviceNode{ node(1, max), node(2, max) };
    const links = [_]h.FabricLink{link(1, 2, .nvlink, 200)};
    const m = model(2, max - 1);
    var p = try make(m, &nodes, &links);
    defer p.deinit(t.allocator);
    try t.expectEqual(h.Mode.tp, p.mode);
    try verify(p, m, &nodes);
    var singleton = try make(model(1, max), nodes[0..1], &.{});
    defer singleton.deinit(t.allocator);
    try t.expectEqual(h.Mode.asymmetric_pp, singleton.mode);
    try verify(singleton, model(1, max), nodes[0..1]);
    var reserved = model(1, 1);
    reserved.reserve_headroom_bps = 9999;
    const tiny = [_]h.DeviceNode{node(1, 10000)};
    var edge = try make(reserved, &tiny, &.{});
    defer edge.deinit(t.allocator);
    try t.expectEqual(@as(u64, 1), edge.placements[0].usable_vram_bytes);
    try verify(edge, reserved, &tiny);
}

fn failingAllocations(allocator: std.mem.Allocator, fragmented: bool) !void {
    const nodes = [_]h.DeviceNode{ node(1, 60), node(2, 60) };
    const links = [_]h.FabricLink{link(1, 2, .ethernet, 10)};
    var d: h.Diagnostics = .{ .required_bytes = 1234, .placement_limited = true };
    const result = h.plan(allocator, model(if (fragmented) 1 else 2, 100), &nodes, &links, .{}, &d);
    if (result) |value| {
        var p = value;
        p.deinit(allocator);
        return error.TestUnexpectedResult;
    } else |err| {
        if (err == error.OutOfMemory) return err;
        try t.expectEqual(if (fragmented) error.InsufficientDeviceMemory else error.InsufficientClusterMemory, err);
        try t.expectEqual(@as(u128, if (fragmented) 0 else 80), d.deficit_bytes);
        try t.expectEqual(fragmented, d.placement_limited);
    }
}

test "heterogeneous plan: allocation failures also clean up memory refusals" {
    try t.checkAllAllocationFailures(t.allocator, failingAllocations, .{false});
    try t.checkAllAllocationFailures(t.allocator, failingAllocations, .{true});
}

fn fallbackAllocations(allocator: std.mem.Allocator) !void {
    const nodes = [_]h.DeviceNode{ node(1, 5), node(2, 3), node(3, 5) };
    const links = [_]h.FabricLink{ link(1, 2, .nvlink, 200), link(2, 3, .usb4, 40) };
    var d: h.Diagnostics = .{};
    var p = try h.plan(allocator, model(3, 3), &nodes, &links, .{}, &d);
    defer p.deinit(allocator);
    try t.expectEqual(h.Mode.asymmetric_pp, p.mode);
    try verify(p, model(3, 3), &nodes);
}

test "heterogeneous plan: allocation failures cover hybrid to singleton fallback" {
    try t.checkAllAllocationFailures(t.allocator, fallbackAllocations, .{});
}

test "heterogeneous plan: both asymmetric device orders produce the same plan" {
    var nodes = [_]h.DeviceNode{ node(10, 32 * gb), node(20, 128 * gb) };
    const links = [_]h.FabricLink{link(10, 20, .usb4, 40)};
    const m = model(80, gb);
    var reference = try make(m, &nodes, &links);
    defer reference.deinit(t.allocator);
    var n: u32 = 0;
    try permutations(&nodes, 0, m, &links, reference, &n);
    try t.expectEqual(@as(u32, 2), n);
}

fn admissionRefusal(free_bytes: u64) !void {
    var nodes = [_]h.DeviceNode{ node(1, free_bytes), node(2, 1000) };
    const links = [_]h.FabricLink{link(1, 2, .usb4, 40)};
    var m = model(1, 100);
    m.reserve_headroom_bps = 1000;
    var admitted: u32 = 0;
    for (0..2) |order| {
        const result = make(m, &nodes, &links);
        if (result) |value| {
            var p = value;
            defer p.deinit(t.allocator);
            const first = p.placements[0];
            std.debug.print("unexpected admission: free={d}, order={d}, usable={d}, range=[{d},{d}), " ++
                "members={any}, reduction={any}\n", .{
                free_bytes,
                order,
                first.usable_vram_bytes,
                first.start_layer,
                first.end_layer,
                p.member_ranks,
                p.reduction_order,
            });
            admitted += 1;
        } else |err| try t.expectEqual(error.InsufficientDeviceMemory, err);
        std.mem.swap(h.DeviceNode, &nodes[0], &nodes[1]);
    }
    try t.expectEqual(@as(u32, 0), admitted);
}

test "heterogeneous plan: headroom flooring to zero refuses either device order" {
    try admissionRefusal(1);
}

test "heterogeneous plan: positive usable memory below one layer refuses either device order" {
    try admissionRefusal(2);
}

test "heterogeneous plan: minimum TP and hybrid shards fit below a whole layer" {
    const nodes = [_]h.DeviceNode{ node(1, 60), node(2, 60), node(3, 1000) };
    const links = [_]h.FabricLink{ link(1, 2, .nvlink, 200), link(2, 3, .usb4, 40) };
    var tp = try make(model(1, 100), nodes[0..2], links[0..1]);
    defer tp.deinit(t.allocator);
    try t.expectEqual(h.Mode.tp, tp.mode);
    try verify(tp, model(1, 100), nodes[0..2]);
    var hybrid = try make(model(2, 100), &nodes, &links);
    defer hybrid.deinit(t.allocator);
    try t.expectEqual(h.Mode.hybrid, hybrid.mode);
    try verify(hybrid, model(2, 100), &nodes);
}

test "heterogeneous plan: embedding owner must retain minimum layer capacity" {
    const nodes = [_]h.DeviceNode{ node(1, 100), node(2, 200) };
    const links = [_]h.FabricLink{link(1, 2, .usb4, 40)};
    var m = model(1, 100);
    m.embed_head_bytes = 100;
    var p = try make(m, &nodes, &links);
    defer p.deinit(t.allocator);
    try t.expect(p.stages[1].owns_embed_head);
    try verify(p, m, &nodes);
    const small = [_]h.DeviceNode{ node(1, 100), node(2, 100) };
    try t.expectError(error.InsufficientDeviceMemory, make(m, &small, &links));
}

test "heterogeneous plan: minimum shard charges weight and KV rounding independently" {
    var nodes = [_]h.DeviceNode{ node(1, 1), node(2, 1000) };
    const links = [_]h.FabricLink{link(1, 2, .nvlink, 200)};
    var m = model(1, 1);
    m.kv_bytes_per_layer = 1;
    for (0..2) |_| {
        try t.expectError(error.InsufficientDeviceMemory, make(m, &nodes, &links));
        std.mem.swap(h.DeviceNode, &nodes[0], &nodes[1]);
    }
}
