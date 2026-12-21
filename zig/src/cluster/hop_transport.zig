//! Per-hop heterogeneous RoCEv2 vs pipelined TCP transport negotiation across pipeline edges.
const std = @import("std");
const fabric = @import("fabric");
const dw = @import("disagg_wire.zig");
const pw = @import("pipelined_wire.zig");

const Allocator = std.mem.Allocator;

pub const decision_bytes: usize = 28;
pub const decision_magic = "TFHP";

pub const Error = error{
    TooFewNodes,
    DuplicateRank,
    SameRankEdge,
    MalformedDecision,
    OutOfMemory,
} || pw.Error || fabric.driverkit_roce.Error;

pub const HopKind = enum(u8) {
    roce = 1,
    tcp = 2,
};

pub const Reason = enum(u8) {
    mutually_roce_direct = 1,
    roce_peer_unreachable = 2,
    roce_unavailable_or_disabled = 3,
    roce_mtu_incompatible = 4,
};

/// RoCEv2 endpoint capabilities advertised by one rank for per-hop negotiation.
pub const RoceCap = struct {
    available: bool = false,
    driverkit: bool = false,
    m1_ultra_26: bool = false,
    active_mtu: u32 = 4096,
    operational_pmtu: ?u32 = null,
    gid_index: u8 = 0,
    persistent_qp_pool: bool = true,
    link_gbps: u32 = 100,
};

/// Complete transport advertisement for a rank participating in a heterogeneous pipeline chain.
pub const NodeEdgeCaps = struct {
    rank: u32,
    name: []const u8,
    roce: RoceCap = .{},
    tcp: pw.Offer = .{},
    prefer_roce: bool = true,
    direct_roce_peers: []const u32 = &.{},

    pub fn hasRocePeer(n: NodeEdgeCaps, peer_rank: u32) bool {
        for (n.direct_roce_peers) |p| if (p == peer_rank) return true;
        return false;
    }
};

/// Resolved transport contract for one directed pipeline hop `(src_rank -> dst_rank)`.
pub const HopDecision = struct {
    src_rank: u32,
    dst_rank: u32,
    kind: HopKind,
    path_mtu: u32,
    persistent_qp: bool,
    tcp_mode: ?pw.Negotiated,
    reason: Reason,
};

/// Resolved per-hop transport table across an ordered pipeline chain with deterministic agreement digest.
pub const ChainPlan = struct {
    edges: []HopDecision,
    roce_hops: u32,
    tcp_hops: u32,
    digest: u64,

    pub fn deinit(p: *ChainPlan, a: Allocator) void {
        a.free(p.edges);
    }
};

/// Negotiate one directed edge `(src -> dst)` independently: selects RoCEv2 when mutually reachable, else TCP.
pub fn negotiateEdge(src: NodeEdgeCaps, dst: NodeEdgeCaps) Error!HopDecision {
    if (src.rank == dst.rank) return error.SameRankEdge;
    if (src.prefer_roce and dst.prefer_roce and src.roce.available and dst.roce.available) {
        if (!src.hasRocePeer(dst.rank) or !dst.hasRocePeer(src.rank)) {
            const tcp_mode = try pw.negotiate(src.tcp, dst.tcp);
            return .{
                .src_rank = src.rank,
                .dst_rank = dst.rank,
                .kind = .tcp,
                .path_mtu = 0,
                .persistent_qp = false,
                .tcp_mode = tcp_mode,
                .reason = .roce_peer_unreachable,
            };
        }
        const uses_dk = src.roce.driverkit or dst.roce.driverkit;
        const uses_m1u = src.roce.m1_ultra_26 or dst.roce.m1_ultra_26;
        const op_pmtu: ?u32 = blk: {
            if (src.roce.operational_pmtu != null and dst.roce.operational_pmtu != null) {
                break :blk @min(src.roce.operational_pmtu.?, dst.roce.operational_pmtu.?);
            }
            if (uses_dk or uses_m1u) break :blk null;
            break :blk src.roce.operational_pmtu orelse dst.roce.operational_pmtu;
        };
        if (fabric.driverkit_roce.selectPathMtu(.{
            .local_active_mtu = src.roce.active_mtu,
            .peer_active_mtu = dst.roce.active_mtu,
            .operational_pmtu = op_pmtu,
            .driverkit_adapter = uses_dk,
            .m1_ultra_26 = uses_m1u,
        })) |mtu| {
            return .{
                .src_rank = src.rank,
                .dst_rank = dst.rank,
                .kind = .roce,
                .path_mtu = mtu,
                .persistent_qp = src.roce.persistent_qp_pool and dst.roce.persistent_qp_pool,
                .tcp_mode = null,
                .reason = .mutually_roce_direct,
            };
        } else |_| {
            const tcp_mode = try pw.negotiate(src.tcp, dst.tcp);
            return .{
                .src_rank = src.rank,
                .dst_rank = dst.rank,
                .kind = .tcp,
                .path_mtu = 0,
                .persistent_qp = false,
                .tcp_mode = tcp_mode,
                .reason = .roce_mtu_incompatible,
            };
        }
    }
    const tcp_mode = try pw.negotiate(src.tcp, dst.tcp);
    return .{
        .src_rank = src.rank,
        .dst_rank = dst.rank,
        .kind = .tcp,
        .path_mtu = 0,
        .persistent_qp = false,
        .tcp_mode = tcp_mode,
        .reason = .roce_unavailable_or_disabled,
    };
}

/// Negotiate every consecutive pipeline hop `(nodes[r] -> nodes[r+1])` independently in one heterogeneous cluster.
pub fn negotiateChain(a: Allocator, nodes: []const NodeEdgeCaps) Error!ChainPlan {
    if (nodes.len < 2) return error.TooFewNodes;
    for (nodes, 0..) |n, i| {
        for (nodes[0..i]) |prev| if (prev.rank == n.rank) return error.DuplicateRank;
    }
    const edges = try a.alloc(HopDecision, nodes.len - 1);
    errdefer a.free(edges);
    var roce_hops: u32 = 0;
    var tcp_hops: u32 = 0;
    var h = std.hash.Wyhash.init(0x484F_5054_5241_4E53);
    for (0..nodes.len - 1) |i| {
        const dec = try negotiateEdge(nodes[i], nodes[i + 1]);
        edges[i] = dec;
        if (dec.kind == .roce) roce_hops += 1 else tcp_hops += 1;
        const enc = encodeDecision(dec);
        h.update(&enc);
    }
    return .{
        .edges = edges,
        .roce_hops = roce_hops,
        .tcp_hops = tcp_hops,
        .digest = h.final(),
    };
}

/// Fixed 28-byte wire codec carrying per-hop decisions including exact negotiated `max_chunk_bytes`.
pub fn encodeDecision(d: HopDecision) [decision_bytes]u8 {
    var out: [decision_bytes]u8 = @splat(0);
    @memcpy(out[0..4], decision_magic);
    std.mem.writeInt(u32, out[4..8], d.src_rank, .little);
    std.mem.writeInt(u32, out[8..12], d.dst_rank, .little);
    out[12] = @backingInt(d.kind);
    out[13] = @backingInt(d.reason);
    out[14] = @intFromBool(d.persistent_qp);
    out[15] = if (d.tcp_mode) |t| t.wires else 0;
    std.mem.writeInt(u32, out[16..20], d.path_mtu, .little);
    if (d.tcp_mode) |t| {
        out[20] = @intFromBool(t.ack_free_pipelined);
        out[21] = @intFromBool(t.sha256_commit);
        std.mem.writeInt(u16, out[22..24], t.max_in_flight, .little);
        std.mem.writeInt(u32, out[24..28], t.max_chunk_bytes, .little);
    }
    return out;
}

/// Decode and validate a 28-byte per-hop transport decision frame.
pub fn decodeDecision(raw: []const u8) Error!HopDecision {
    if (raw.len != decision_bytes or !std.mem.eql(u8, raw[0..4], decision_magic)) {
        return error.MalformedDecision;
    }
    const kind = std.enums.fromInt(HopKind, raw[12]) orelse return error.MalformedDecision;
    const reason = std.enums.fromInt(Reason, raw[13]) orelse return error.MalformedDecision;
    const path_mtu = std.mem.readInt(u32, raw[16..20], .little);
    const max_chunk = std.mem.readInt(u32, raw[24..28], .little);
    const tcp_mode: ?pw.Negotiated = if (kind == .tcp) blk: {
        const ack_free = raw[20] != 0;
        const wires = raw[15];
        const max_in_flight = std.mem.readInt(u16, raw[22..24], .little);
        if (wires < pw.min_wires or wires > pw.max_wires) return error.MalformedDecision;
        if (max_in_flight == 0 or max_in_flight > pw.max_in_flight_limit) return error.MalformedDecision;
        if (!ack_free and max_in_flight != 1) return error.MalformedDecision;
        if (max_chunk == 0 or max_chunk > dw.max_chunk_payload_bytes) return error.MalformedDecision;
        break :blk .{
            .ack_free_pipelined = ack_free,
            .wires = wires,
            .max_in_flight = max_in_flight,
            .max_chunk_bytes = max_chunk,
            .sha256_commit = raw[21] != 0,
        };
    } else blk: {
        if (raw[15] != 0 or max_chunk != 0) return error.MalformedDecision;
        if (path_mtu != 1024 and path_mtu != 2048 and path_mtu != 4096) return error.MalformedDecision;
        break :blk null;
    };
    return .{
        .src_rank = std.mem.readInt(u32, raw[4..8], .little),
        .dst_rank = std.mem.readInt(u32, raw[8..12], .little),
        .kind = kind,
        .path_mtu = path_mtu,
        .persistent_qp = raw[14] != 0,
        .tcp_mode = tcp_mode,
        .reason = reason,
    };
}

test "heterogeneous pipeline negotiates RoCEv2 hop and pipelined multi-wire TCP hop independently" {
    const a = std.testing.allocator;
    const studio: NodeEdgeCaps = .{
        .rank = 0,
        .name = "node-studio",
        .roce = .{
            .available = true,
            .driverkit = true,
            .m1_ultra_26 = true,
            .active_mtu = 4096,
            .operational_pmtu = null,
            .persistent_qp_pool = true,
        },
        .tcp = .{ .max_wires = 4, .max_in_flight = 32 },
        .direct_roce_peers = &.{1},
    };
    const gpu_node: NodeEdgeCaps = .{
        .rank = 1,
        .name = "node-gpu",
        .roce = .{
            .available = true,
            .driverkit = false,
            .active_mtu = 4096,
            .operational_pmtu = 4096,
            .persistent_qp_pool = true,
        },
        .tcp = .{ .max_wires = 4, .max_in_flight = 24 },
        .direct_roce_peers = &.{0},
    };
    const lan_node: NodeEdgeCaps = .{
        .rank = 2,
        .name = "node-lan",
        .roce = .{ .available = false },
        .tcp = .{ .max_wires = 2, .max_in_flight = 16 },
    };

    var plan = try negotiateChain(a, &.{ studio, gpu_node, lan_node });
    defer plan.deinit(a);

    try std.testing.expectEqual(@as(usize, 2), plan.edges.len);
    try std.testing.expectEqual(@as(u32, 1), plan.roce_hops);
    try std.testing.expectEqual(@as(u32, 1), plan.tcp_hops);

    // Hop 0 -> 1: Studio (DriverKit M1 Ultra) to GPU box negotiates RoCEv2 with conservative 1024 MTU.
    try std.testing.expectEqual(HopKind.roce, plan.edges[0].kind);
    try std.testing.expectEqual(@as(u32, 1024), plan.edges[0].path_mtu);
    try std.testing.expect(plan.edges[0].persistent_qp);
    try std.testing.expectEqual(Reason.mutually_roce_direct, plan.edges[0].reason);

    // Hop 1 -> 2: GPU box to LAN node negotiates ack-free pipelined 2-wire TCP independently.
    try std.testing.expectEqual(HopKind.tcp, plan.edges[1].kind);
    try std.testing.expect(plan.edges[1].tcp_mode != null);
    try std.testing.expect(plan.edges[1].tcp_mode.?.ack_free_pipelined);
    try std.testing.expectEqual(@as(u8, 2), plan.edges[1].tcp_mode.?.wires);
    try std.testing.expectEqual(@as(u16, 16), plan.edges[1].tcp_mode.?.max_in_flight);

    const enc = encodeDecision(plan.edges[1]);
    const dec = try decodeDecision(&enc);
    try std.testing.expectEqual(plan.edges[1].kind, dec.kind);
    try std.testing.expectEqual(plan.edges[1].tcp_mode.?.wires, dec.tcp_mode.?.wires);
    try std.testing.expectEqual(plan.edges[1].tcp_mode.?.ack_free_pipelined, dec.tcp_mode.?.ack_free_pipelined);
}

test "unconnected RoCE peers or invalid MTU degrade cleanly to negotiated TCP on that edge only" {
    const a_node: NodeEdgeCaps = .{
        .rank = 0,
        .name = "a",
        .roce = .{ .available = true, .active_mtu = 4096 },
        .direct_roce_peers = &.{2},
    };
    const b_node: NodeEdgeCaps = .{
        .rank = 1,
        .name = "b",
        .roce = .{ .available = true, .active_mtu = 4096 },
        .direct_roce_peers = &.{},
    };
    const dec = try negotiateEdge(a_node, b_node);
    try std.testing.expectEqual(HopKind.tcp, dec.kind);
    try std.testing.expectEqual(Reason.roce_peer_unreachable, dec.reason);

    var bad_mtu_a = a_node;
    bad_mtu_a.direct_roce_peers = &.{1};
    bad_mtu_a.roce.active_mtu = 512;
    var bad_mtu_b = b_node;
    bad_mtu_b.direct_roce_peers = &.{0};
    const dec2 = try negotiateEdge(bad_mtu_a, bad_mtu_b);
    try std.testing.expectEqual(HopKind.tcp, dec2.kind);
    try std.testing.expectEqual(Reason.roce_mtu_incompatible, dec2.reason);
}

test "hop decision codec preserves negotiated max_chunk_bytes, hashes it in digest, and rejects invalid limits" {
    const a = std.testing.allocator;
    const n0: NodeEdgeCaps = .{
        .rank = 0,
        .name = "a",
        .tcp = .{ .max_wires = 2, .max_in_flight = 8, .max_chunk_bytes = 4096 },
    };
    const n1: NodeEdgeCaps = .{
        .rank = 1,
        .name = "b",
        .tcp = .{ .max_wires = 4, .max_in_flight = 16, .max_chunk_bytes = 65536 },
    };
    var p4k = try negotiateChain(a, &.{ n0, n1 });
    defer p4k.deinit(a);
    try std.testing.expectEqual(@as(u32, 4096), p4k.edges[0].tcp_mode.?.max_chunk_bytes);

    var enc = encodeDecision(p4k.edges[0]);
    const dec = try decodeDecision(&enc);
    try std.testing.expectEqual(@as(u32, 4096), dec.tcp_mode.?.max_chunk_bytes);

    // Changing negotiated max_chunk_bytes must alter the chain agreement digest.
    var n0_8k = n0;
    n0_8k.tcp.max_chunk_bytes = 8192;
    var p8k = try negotiateChain(a, &.{ n0_8k, n1 });
    defer p8k.deinit(a);
    try std.testing.expect(p4k.digest != p8k.digest);

    // Corrupting max_chunk_bytes to 0 or above protocol cap fails closed.
    std.mem.writeInt(u32, enc[24..28], 0, .little);
    try std.testing.expectError(error.MalformedDecision, decodeDecision(&enc));
    std.mem.writeInt(u32, enc[24..28], dw.max_chunk_payload_bytes + 1, .little);
    try std.testing.expectError(error.MalformedDecision, decodeDecision(&enc));
}
