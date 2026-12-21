//! Concrete cluster up plan: interconnect detection, pairwise MCDMA link construction, and JSON serialization.
const std = @import("std");
const fabric = @import("fabric");
const config = @import("config.zig");
const node = @import("node.zig");
const store = @import("pair_store.zig");

pub const Interconnect = struct {
    id: []const u8,
    label: []const u8,
    gbps: u32,
    transport: config.Transport,
    fallback_reason: ?[]const u8 = null,
};

pub const UpPlan = struct {
    cfg: config.Config,
    model: config.Model,
    ic: Interconnect,
    leader: []const u8,
    tp: u32,
    pipeline: u32,
    tp_groups: []const []const []const u8,
    loaded: store.PairedCluster,
    resolved_ifaces: []const ?[]const u8 = &.{},
};

pub const McdmaBuilt = struct {
    links: []config.Link,
    ifaces: []const ?[]const u8,
};

pub fn usableBytes(inv: node.Inventory) u64 {
    return if (inv.gpu_limit > 0) inv.gpu_limit else inv.memory;
}

/// Selects candidate interconnect from preference, probed ports, and node backends.
pub fn detectInterconnect(pref: store.PairTransport, invs: []const node.Inventory, cuda_count: u32, metal_count: u32) Interconnect {
    if (pref == .tcp) return .{ .id = "tcp", .label = "Authenticated TCP (HMAC+AEAD)", .gbps = 10, .transport = .tcp };
    var cx7_nodes: usize = 0;
    var cx_gbps: u32 = 0;
    var tb5_nodes: usize = 0;
    var tb_gbps: u32 = 0;
    for (invs) |inv| {
        var has_cx = false;
        var has_tb = false;
        for (inv.ports()) |p| {
            if (!p.up) continue;
            if (p.kind == .cx7 or p.kind == .cx5) {
                has_cx = true;
                cx_gbps = @max(cx_gbps, p.gbps);
            } else if (p.kind == .tb5) {
                has_tb = true;
                tb_gbps = @max(tb_gbps, p.gbps);
            }
        }
        if (has_cx) cx7_nodes += 1;
        if (has_tb) tb5_nodes += 1;
    }
    if (pref == .roce) {
        return .{ .id = "roce", .label = "ConnectX-7 RoCEv2", .gbps = if (cx_gbps > 0) cx_gbps else 100, .transport = .mcdma };
    }
    if (pref == .tb5) {
        return .{ .id = "tb5", .label = "Thunderbolt 5 RDMA", .gbps = if (tb_gbps > 0) tb_gbps else 80, .transport = .mcdma };
    }
    if (metal_count == 0 and cuda_count > 0 and cx7_nodes == invs.len) {
        return .{ .id = "roce", .label = "ConnectX-7 RoCEv2", .gbps = if (cx_gbps > 0) cx_gbps else 100, .transport = .mcdma };
    }
    if (cuda_count == 0 and metal_count > 0 and tb5_nodes == invs.len) {
        return .{ .id = "tb5", .label = "Thunderbolt 5 RDMA", .gbps = if (tb_gbps > 0) tb_gbps else 80, .transport = .mcdma };
    }
    const reason = if (cuda_count > 0 and metal_count > 0)
        "mixed CUDA and Metal backends; using authenticated TCP"
    else if (cuda_count > 0)
        "no active ConnectX RoCE RDMA ports detected on all paired nodes"
    else
        "no active Thunderbolt 5 RDMA ports detected on all paired nodes";
    return .{ .id = "tcp", .label = "Authenticated TCP (HMAC+AEAD)", .gbps = 10, .transport = .tcp, .fallback_reason = reason };
}

/// Builds pairwise MCDMA links from probed active RDMA ports and configured library/interface metadata.
pub fn buildMcdmaLinks(
    a: std.mem.Allocator,
    cfg_nodes: []const config.Node,
    invs: []const node.Inventory,
    peers: []const store.PairedPeer,
    ic_id: []const u8,
    iface_override: ?[]const u8,
    why: *[]const u8,
) !?McdmaBuilt {
    const is_tb5 = std.mem.eql(u8, ic_id, "tb5");
    const kind: fabric.rdma.LinkKind = if (is_tb5) .tb5 else .cx5;
    const need_ports: usize = @max(@as(usize, 1), if (cfg_nodes.len > 0) cfg_nodes.len - 1 else 0);
    const port_lists = try a.alloc([]const node.Port, cfg_nodes.len);
    const ifaces = try a.alloc([]const u8, cfg_nodes.len);
    const resolved_ifaces = try a.alloc(?[]const u8, cfg_nodes.len);
    const used = try a.alloc(usize, cfg_nodes.len);
    @memset(used, 0);

    for (cfg_nodes, invs, peers, 0..) |cn, inv, p, i| {
        if (is_tb5 and cn.backend == .cuda) {
            why.* = try std.fmt.allocPrint(a, "node {s} is CUDA; tb5 links require Metal nodes", .{cn.name});
            return null;
        }
        var active: std.ArrayList(node.Port) = .empty;
        for (inv.ports()) |port| {
            if (!port.up) continue;
            const ok = if (is_tb5) port.kind == .tb5 else (port.kind == .cx7 or port.kind == .cx5);
            if (ok) try active.append(a, port);
        }
        if (active.items.len < need_ports) {
            why.* = try std.fmt.allocPrint(a, "node {s} has {d} active {s} port(s), need {d}", .{ cn.name, active.items.len, ic_id, need_ports });
            return null;
        }
        if (cn.library == null or cn.library.?.len == 0) {
            why.* = try std.fmt.allocPrint(a, "node {s} has no MCDMA library configured", .{cn.name});
            return null;
        }
        port_lists[i] = active.items;
        const derived_tb: ?[]const u8 = if (is_tb5 and active.items.len > 0 and std.mem.startsWith(u8, active.items[0].device.str(), "rdma_")) blk: {
            const cand = active.items[0].device.str()["rdma_".len..];
            store.validateIface(cand) catch break :blk null;
            break :blk cand;
        } else null;
        const chosen = iface_override orelse p.rdma_iface orelse derived_tb orelse {
            why.* = try std.fmt.allocPrint(a, "node {s} has no RDMA network interface configured (--rdma-iface)", .{cn.name});
            return null;
        };
        ifaces[i] = try a.dupe(u8, chosen);
        resolved_ifaces[i] = ifaces[i];
    }

    var links: std.ArrayList(config.Link) = .empty;
    var port_cursor: u16 = config.default_tcp_data_port;
    for (0..cfg_nodes.len) |i| {
        for (i + 1..cfg_nodes.len) |j| {
            const pa = port_lists[i][used[i]];
            const pb = port_lists[j][used[j]];
            used[i] += 1;
            used[j] += 1;
            const end_a: config.End = .{
                .node = cfg_nodes[i].name,
                .device = try a.dupe(u8, pa.device.str()),
                .via = try std.fmt.allocPrint(a, "{s}/{s}", .{ ifaces[i], cfg_nodes[j].address }),
                .port = port_cursor,
                .gid = if (kind == .cx5 and cfg_nodes[i].backend == .metal) 0 else @intCast(pa.gid_index),
            };
            const end_b: config.End = .{
                .node = cfg_nodes[j].name,
                .device = try a.dupe(u8, pb.device.str()),
                .via = try std.fmt.allocPrint(a, "{s}/{s}", .{ ifaces[j], cfg_nodes[i].address }),
                .port = port_cursor + 1,
                .gid = if (kind == .cx5 and cfg_nodes[j].backend == .metal) 0 else @intCast(pb.gid_index),
            };
            port_cursor += 2;
            try links.append(a, .{ .name = try std.fmt.allocPrint(a, "l{d}-{d}", .{ i, j }), .kind = kind, .mtu = 4096, .ends = .{ end_a, end_b } });
        }
    }
    return .{ .links = links.items, .ifaces = resolved_ifaces };
}

/// Serializes the concrete `tensorfold-cluster/1` JSON with transport, nodes, links, pairing, plan, and models.
pub fn writePlanJson(w: *std.Io.Writer, up: UpPlan) !void {
    try w.print("{{\n  \"schema\": \"{s}\",\n  \"cluster\": ", .{config.schema});
    try std.json.Stringify.value(up.cfg.name, .{}, w);
    try w.print(",\n  \"transport\": \"{s}\",\n", .{@tagName(up.cfg.transport)});
    if (up.cfg.rank_secret) |rs| {
        try w.writeAll("  \"rank_secret\": ");
        try std.json.Stringify.value(rs, .{}, w);
        try w.writeAll(",\n");
    }
    try w.writeAll("  \"nodes\": [\n");
    for (up.cfg.nodes, 0..) |n, idx| {
        try w.print("    {{ \"name\": \"{s}\", \"address\": ", .{n.name});
        try std.json.Stringify.value(n.address, .{}, w);
        try w.print(", \"backend\": \"{s}\"", .{@tagName(n.backend)});
        if (n.chip) |ch| {
            try w.writeAll(", \"chip\": ");
            try std.json.Stringify.value(ch, .{}, w);
        }
        if (n.memory) |m| try w.print(", \"memory_gb\": {d}", .{m / node.gib});
        if (n.gpu_limit) |g| try w.print(", \"gpu_limit_gb\": {d}", .{g / node.gib});
        if (n.library) |lib| {
            try w.writeAll(", \"library\": ");
            try std.json.Stringify.value(lib, .{}, w);
        }
        if (n.bin) |b| {
            try w.writeAll(", \"bin\": ");
            try std.json.Stringify.value(b, .{}, w);
        }
        if (n.data_port) |dp| try w.print(", \"data_port\": {d}", .{dp});
        if (n.kv_port) |kp| try w.print(", \"kv_port\": {d}", .{kp});
        try w.print(" }}{s}\n", .{if (idx + 1 < up.cfg.nodes.len) "," else ""});
    }
    try w.writeAll("  ],\n");
    if (up.cfg.links.len > 0) {
        try w.writeAll("  \"links\": [\n");
        for (up.cfg.links, 0..) |l, idx| {
            try w.print("    {{ \"name\": \"{s}\"", .{l.name});
            if (l.kind) |k| try w.print(", \"kind\": \"{s}\"", .{@tagName(k)});
            try w.print(", \"mtu\": {d}, \"ends\": [", .{l.mtu});
            for (l.ends, 0..) |e, k| {
                try w.print("{s}{{ \"node\": \"{s}\", \"device\": ", .{ if (k == 0) "" else ", ", e.node });
                try std.json.Stringify.value(e.device, .{}, w);
                try w.writeAll(", \"via\": ");
                try std.json.Stringify.value(e.via, .{}, w);
                try w.print(", \"port\": {d}", .{e.port});
                if (e.gid) |g| try w.print(", \"gid\": {d}", .{g});
                try w.writeAll(" }");
            }
            try w.print("] }}{s}\n", .{if (idx + 1 < up.cfg.links.len) "," else ""});
        }
        try w.writeAll("  ],\n");
    }
    try w.print("  \"pairing\": {{\n    \"preferred_transport\": \"{s}\",\n    \"peers\": {{\n", .{up.ic.id});
    for (up.loaded.peers, 0..) |p, idx| {
        try w.print("      \"{s}\": {{ \"role\": \"{s}\", \"transport\": \"{s}\", \"port\": {d}, \"fingerprint\": ", .{ p.name, @tagName(p.role), p.transport.label(), p.port });
        try std.json.Stringify.value(p.fingerprint, .{}, w);
        const eff_iface = if (idx < up.resolved_ifaces.len) (up.resolved_ifaces[idx] orelse p.rdma_iface) else p.rdma_iface;
        if (eff_iface) |iface| {
            try w.writeAll(", \"rdma_iface\": ");
            try std.json.Stringify.value(iface, .{}, w);
        }
        try w.print(" }}{s}\n", .{if (idx + 1 < up.loaded.peers.len) "," else ""});
    }
    try w.writeAll("    }\n  },\n  \"plan\": ");
    try std.json.Stringify.value(.{
        .leader = up.leader,
        .interconnect = up.ic.id,
        .interconnect_label = up.ic.label,
        .link_gbps = up.ic.gbps,
        .mode = @tagName(up.model.mode),
        .tp = up.tp,
        .pipeline = up.pipeline,
        .tp_groups = up.tp_groups,
        .prefill = up.model.prefill,
        .decode = up.model.decode,
    }, .{}, w);
    try w.writeAll(",\n  \"models\": {\n    ");
    try std.json.Stringify.value(up.model.id, .{}, w);
    try w.writeAll(": { \"path\": ");
    try std.json.Stringify.value(up.model.path orelse up.model.id, .{}, w);
    try w.writeAll(", \"nodes\": ");
    try std.json.Stringify.value(up.model.nodes, .{}, w);
    try w.print(", \"mode\": \"{s}\"", .{@tagName(up.model.mode)});
    if (up.model.mode == .disaggregated) {
        try w.writeAll(", \"prefill\": ");
        try std.json.Stringify.value(up.model.prefill, .{}, w);
        try w.writeAll(", \"decode\": ");
        try std.json.Stringify.value(up.model.decode, .{}, w);
    } else {
        try w.print(", \"parallel\": {{ \"tensor\": {d}, \"pipeline\": {d} }}", .{ up.tp, up.pipeline });
    }
    try w.writeAll(" }\n  }\n}\n");
}
