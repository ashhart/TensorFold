//! Speed-up mode's settings file: this rank, the MCDMA library and the link to the peer.
const std = @import("std");
const fabric = @import("fabric");
const stagger = @import("stagger.zig");

pub const Settings = struct {
    rank: u32,
    library: []const u8,
    links: []const fabric.mcdma.Link,
    /// Optional N-rank & heterogeneous TP/PP fields (omitted defaults to a 2-rank even TP pair).
    ranks: u32 = 0,
    tp: u32 = 0,
    pp: u32 = 1,
    tp_rank: ?u32 = null,
    pp_rank: ?u32 = null,
    layer_range: ?[2]u32 = null,
    head_range: ?[2]u32 = null,
    moe_half_range: ?[2]u32 = null,
    dense_range: ?[2]u32 = null,
    vocab_range: ?[2]u32 = null,
    load_limit_gb: ?f64 = null,

    pub fn worldSize(s: Settings) u32 {
        if (s.ranks > 0) return s.ranks;
        var max_rank = s.rank;
        for (s.links) |l| max_rank = @max(max_rank, l.peer);
        return max_rank + 1;
    }

    pub fn tpSize(s: Settings) u32 {
        const w = s.worldSize();
        const pp_n = if (s.pp > 0) s.pp else 1;
        return if (s.tp > 0) s.tp else @max(1, w / pp_n);
    }

    pub fn ppSize(s: Settings) u32 {
        return if (s.pp > 0) s.pp else 1;
    }

    pub fn tpRank(s: Settings) u32 {
        return s.tp_rank orelse (s.rank % s.tpSize());
    }

    pub fn ppRank(s: Settings) u32 {
        return s.pp_rank orelse (s.rank / s.tpSize());
    }
};

/// Settings file read through JSON: a typed parse links compiler-rt's quad floats and its memcpy over libSystem's.
pub fn read(gpa: std.mem.Allocator, bytes: []const u8) !Settings {
    const root = try std.json.parseFromSliceLeaky(std.json.Value, gpa, bytes, .{ .allocate = .alloc_always });
    if (root != .object) return error.BadTpSettings;
    const list = root.object.get("links") orelse return error.BadTpSettings;
    if (list != .array) return error.BadTpSettings;
    const links = try gpa.alloc(fabric.mcdma.Link, list.array.items.len);
    for (links, list.array.items) |*l, v| {
        if (v != .object) return error.BadTpSettings;
        const o = v.object;
        const device = try joined(gpa, o, "devices", "device");
        const parts = fabric.verbs.deviceParts(gpa, device) catch return error.BadTpSettings;
        defer gpa.free(parts);
        const via = try joined(gpa, o, "vias", "via");
        const vias = std.mem.count(u8, via, "+") + 1;
        if (vias != 1 and vias != parts.len) return error.BadTpSettings;
        var vi = std.mem.splitScalar(u8, via, '+');
        while (vi.next()) |one| if (one.len == 0) return error.BadTpSettings;
        const ports = try portList(gpa, o, "ports", parts.len);
        const peer_ports = try portList(gpa, o, "peer_ports", parts.len);
        const port = if (ports.len > 0) ports[0] else try int(u16, o, "port", null);
        const peer_port = try int(u16, o, "peer_port", 0);
        if (port == 0 or (ports.len == 0 and @as(usize, port) + parts.len > 65536) or
            (peer_ports.len == 0 and peer_port > 0 and @as(usize, peer_port) + parts.len > 65536)) return error.BadTpSettings;
        const gid = try int(c_int, o, "gid", if (parts.len > 2) -1 else 1);
        if (gid < -1) return error.BadTpSettings;
        // a ConnectX link through a switch may need path MTU 1024; absent, 4096 and whichever kind connects, as before
        const mtu = try int(c_int, o, "mtu", 4096);
        if (std.mem.indexOfScalar(c_int, &fabric.mcdma.path_mtus, mtu) == null) return error.BadTpSettings;
        l.* = .{ .peer = try int(u32, o, "peer", null), .device = device, .via = via, .port = port, .peer_port = peer_port, .name = try text(gpa, o, "name"), .gid = gid, .ports = ports, .peer_ports = peer_ports, .mtu = mtu, .kind = try linkKind(o) };
    }
    const rank = try int(u32, root.object, "rank", null);
    const ranks = try int(u32, root.object, "ranks", 0);
    const tp = try int(u32, root.object, "tp", 0);
    const pp = try int(u32, root.object, "pp", 1);
    if (pp == 0) return error.BadTpSettings;
    const lib_path = if (root.object.get("library") == null and links.len == 0)
        try gpa.dupeSentinel(u8, "", 0)
    else
        try text(gpa, root.object, "library");
    var out: Settings = .{
        .rank = rank,
        .library = lib_path,
        .links = links,
        .ranks = ranks,
        .tp = tp,
        .pp = pp,
        .tp_rank = try optInt(u32, root.object, "tp_rank"),
        .pp_rank = try optInt(u32, root.object, "pp_rank"),
        .layer_range = try rangePair(root.object, "layer_range"),
        .head_range = try rangePair(root.object, "head_range"),
        .moe_half_range = try rangePair(root.object, "moe_half_range"),
        .dense_range = try rangePair(root.object, "dense_range"),
        .vocab_range = try rangePair(root.object, "vocab_range"),
        .load_limit_gb = try loadLimit(root.object),
    };
    const w = out.worldSize();
    const tp_n = out.tpSize();
    if (w == 0 or w > 8 or out.rank >= w or tp_n == 0 or tp_n * out.ppSize() != w) return error.BadTpSettings;
    if (out.tpRank() >= tp_n or out.ppRank() >= out.ppSize()) return error.BadTpSettings;
    out.ranks = w;
    out.tp = tp_n;
    return out;
}

fn optInt(comptime T: type, o: std.json.ObjectMap, key: []const u8) !?T {
    const v = o.get(key) orelse return null;
    if (v == .null) return null;
    if (v != .integer) return error.BadTpSettings;
    return std.math.cast(T, v.integer) orelse return error.BadTpSettings;
}

/// `load_limit_gb` in GiB: absent or null keeps the caller's limit, else it must pass `load_limit_gb.bytes`.
fn loadLimit(o: std.json.ObjectMap) !?f64 {
    const v = o.get("load_limit_gb") orelse return null;
    const gb: f64 = switch (v) {
        .null => return null,
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        .number_string => |t| std.fmt.parseFloat(f64, t) catch return error.BadLoadLimit,
        else => return error.BadLoadLimit,
    };
    _ = try @import("load_limit_gb.zig").bytes(gb);
    return gb;
}

fn rangePair(o: std.json.ObjectMap, key: []const u8) !?[2]u32 {
    const v = o.get(key) orelse return null;
    if (v == .null) return null;
    if (v != .array or v.array.items.len != 2) return error.BadTpSettings;
    const a = v.array.items[0];
    const b = v.array.items[1];
    if (a != .integer or b != .integer) return error.BadTpSettings;
    const lo = std.math.cast(u32, a.integer) orelse return error.BadTpSettings;
    const hi = std.math.cast(u32, b.integer) orelse return error.BadTpSettings;
    if (lo >= hi) return error.BadTpSettings;
    return .{ lo, hi };
}

/// Rows each Mac takes before a prompt call splits (FZ_PAIR_MIN): a positive u32, else `default`.
pub fn pairMin(env: ?[]const u8, default: u32) u32 {
    const v = std.fmt.parseInt(u32, env orelse return default, 10) catch return default;
    return if (v > 0) v else default;
}

/// Arrays describe physical members of one peer; the old plus-joined string retains its meaning.
fn joined(gpa: std.mem.Allocator, o: std.json.ObjectMap, plural: []const u8, singular: []const u8) ![:0]const u8 {
    const list = o.get(plural) orelse return text(gpa, o, singular);
    if (o.contains(singular) or list != .array or list.array.items.len == 0 or list.array.items.len > fabric.verbs.max_links) return error.BadTpSettings;
    const items = try gpa.alloc([]const u8, list.array.items.len);
    defer gpa.free(items);
    for (items, list.array.items) |*out, v| {
        if (v != .string or v.string.len == 0 or std.mem.indexOfAny(u8, v.string, "+\x00") != null) return error.BadTpSettings;
        out.* = v.string;
    }
    const value = try std.mem.join(gpa, "+", items);
    defer gpa.free(value);
    return gpa.dupeSentinel(u8, value, 0);
}

fn portList(gpa: std.mem.Allocator, o: std.json.ObjectMap, key: []const u8, n: usize) ![]const u16 {
    const v = o.get(key) orelse return &.{};
    if (v != .array or v.array.items.len != n) return error.BadTpSettings;
    const ports = try gpa.alloc(u16, n);
    for (ports, v.array.items, 0..) |*p, item, i| {
        if (item != .integer) return error.BadTpSettings;
        p.* = std.math.cast(u16, item.integer) orelse return error.BadTpSettings;
        if (p.* == 0) return error.BadTpSettings;
        for (ports[0..i]) |old| if (old == p.*) return error.BadTpSettings;
    }
    return ports;
}

fn int(comptime T: type, o: std.json.ObjectMap, key: []const u8, default: ?T) !T {
    const v = o.get(key) orelse return default orelse error.BadTpSettings;
    if (v != .integer) return error.BadTpSettings;
    return std.math.cast(T, v.integer) orelse error.BadTpSettings;
}

/// The link kind MCDMA must report, "tb5" or "cx5"; absent takes whichever connects.
fn linkKind(o: std.json.ObjectMap) !?fabric.rdma.LinkKind {
    const v = o.get("kind") orelse return null;
    if (v != .string) return error.BadTpSettings;
    const kind = std.meta.stringToEnum(fabric.rdma.LinkKind, v.string) orelse return error.BadTpSettings;
    return if (kind == .tb5 or kind == .cx5) kind else error.BadTpSettings;
}

fn text(gpa: std.mem.Allocator, o: std.json.ObjectMap, key: []const u8) ![:0]const u8 {
    const v = o.get(key) orelse return error.BadTpSettings;
    if (v != .string) return error.BadTpSettings;
    if (std.mem.indexOfScalar(u8, v.string, 0) != null) return error.BadTpSettings;
    return gpa.dupeSentinel(u8, v.string, 0);
}

test "speed-up settings accept four devices, one meeting via, explicit ports and automatic per-device GIDs" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s = try read(arena.allocator(),
        \\{"rank":0,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":1,"devices":["rdma_en4","rdma_en3","rdma_en2","rdma_en13"],"via":"en4/192.0.2.2","ports":[7400,7410,7420,7430],"peer_ports":[7500,7510,7520,7530],"name":"pair"}]}
    );
    try std.testing.expectEqualStrings("rdma_en4+rdma_en3+rdma_en2+rdma_en13", s.links[0].device);
    try std.testing.expectEqual(@as(c_int, -1), s.links[0].gid);
    try std.testing.expectEqualSlices(u16, &.{ 7400, 7410, 7420, 7430 }, s.links[0].ports);
    try std.testing.expectEqualSlices(u16, &.{ 7500, 7510, 7520, 7530 }, s.links[0].peer_ports);
}

test "speed-up settings validate N devices, vias, ports and port-range overflow" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "\"devices\":[\"a\",\"a\"],\"via\":\"en4/192.0.2.2\",\"port\":7400",
        "\"devices\":[\"a\",\"b\",\"c\"],\"vias\":[\"en3\",\"en4\"],\"port\":7400",
        "\"devices\":[\"a\",\"b\",\"c\"],\"via\":\"en4\",\"ports\":[7400,7410]",
        "\"devices\":[\"a\",\"b\"],\"via\":\"en4\",\"ports\":[7400,7400]",
        "\"device\":\"a+b\",\"via\":\"en4\",\"port\":65535",
    }) |bad| {
        const json = try std.fmt.allocPrint(a, "{{\"rank\":0,\"library\":\"/opt/mcdma/libmcdma-fabric.dylib\",\"links\":[{{\"peer\":1,\"name\":\"pair\",{s}}}]}}", .{bad});
        try std.testing.expectError(error.BadTpSettings, read(a, json));
    }
    const s = try read(a,
        \\{"rank":1,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":0,"devices":["a","b","c"],"vias":["en3","en4","en2"],"ports":[7400,7401,7402],"name":"pair"}]}
    );
    try std.testing.expectEqualStrings("en3+en4+en2", s.links[0].via);
}

test "speed-up settings carry a ConnectX link's path MTU and kind, and refuse any other" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = try read(a,
        \\{"rank":0,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":1,"device":"rdma_mcrdma0","via":"en0/192.0.2.2","port":7490,"name":"pair","gid":0,"mtu":1024,"kind":"cx5"}]}
    );
    try std.testing.expectEqual(@as(c_int, 1024), s.links[0].mtu);
    try std.testing.expectEqual(@as(?fabric.rdma.LinkKind, .cx5), s.links[0].kind);
    try std.testing.expectEqual(@as(c_int, 0), s.links[0].gid);
    for ([_][]const u8{ "\"mtu\":1500", "\"mtu\":\"1024\"", "\"kind\":\"x\"", "\"kind\":2", "\"kind\":\"nccl\"" }) |bad| {
        const json = try std.fmt.allocPrint(a, "{{\"rank\":0,\"library\":\"/opt/mcdma/libmcdma-fabric.dylib\",\"links\":[{{\"peer\":1,\"name\":\"pair\",\"device\":\"rdma_mcrdma0\",\"via\":\"en0/192.0.2.2\",\"port\":7490,{s}}}]}}", .{bad});
        try std.testing.expectError(error.BadTpSettings, read(a, json));
    }
}

test "speed-up settings read through JSON values, with the link defaults" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s = try read(arena.allocator(),
        \\{"rank":1,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":0,"device":"rdma_en4+rdma_en3","via":"en4/192.0.2.2+en3/198.51.100.2","port":7490,"name":"tffntp"}]}
    );
    try std.testing.expectEqual(@as(u32, 1), s.rank);
    try std.testing.expectEqualStrings("/opt/mcdma/libmcdma-fabric.dylib", s.library);
    try std.testing.expectEqual(@as(usize, 1), s.links.len);
    try std.testing.expectEqualStrings("rdma_en4+rdma_en3", s.links[0].device);
    try std.testing.expectEqual(@as(u16, 7490), s.links[0].port);
    try std.testing.expectEqual(@as(u16, 0), s.links[0].peer_port);
    try std.testing.expectEqual(@as(c_int, 1), s.links[0].gid);
    try std.testing.expectEqual(@as(c_int, 4096), s.links[0].mtu);
    try std.testing.expectEqual(@as(?fabric.rdma.LinkKind, null), s.links[0].kind);
    try std.testing.expectError(error.BadTpSettings, read(arena.allocator(), "{\"rank\":1.5,\"library\":\"x\",\"links\":[]}"));
}

test "a pair minimum is positive and fits the request head" {
    try std.testing.expectEqual(@as(u32, 256), pairMin(null, 256));
    try std.testing.expectEqual(@as(u32, 256), pairMin("0", 256));
    try std.testing.expectEqual(@as(u32, 256), pairMin("-1", 256));
    try std.testing.expectEqual(@as(u32, 256), pairMin("4294967296", 256));
    try std.testing.expectEqual(@as(u32, 4294967295), pairMin("4294967295", 256));
    try std.testing.expectEqual(@as(u32, 128), pairMin("128", 256));
    try std.testing.expectEqual(@as(usize, 2), stagger.next(96, 2048, 0).parts); // zero would split the 96-token warm-up
    try std.testing.expectEqual(@as(usize, 1), stagger.next(96, 2048, pairMin("0", 256)).parts);
    try std.testing.expectEqual(@as(usize, 1), stagger.next(96, 2048, pairMin("4294967295", 256)).parts);
}

test "speed-up settings: load_limit_gb is a finite GiB count above 0 that fits a byte count" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "0", "-1", "-0.5", "1e100", "1e999", "17179869184", "1e-300", "\"64\"", "true", "[]" }) |bad| {
        const json = try std.fmt.allocPrint(a, "{{\"rank\":0,\"links\":[],\"load_limit_gb\":{s}}}", .{bad});
        try std.testing.expectError(error.BadLoadLimit, read(a, json));
    }
    const ok = [_]struct { []const u8, ?f64 }{
        .{ "null", null },
        .{ "190", 190 },
        .{ "1.5", 1.5 },
        .{ "17179869183.99", 17179869183.99 },
    };
    for (ok) |c| {
        const json = try std.fmt.allocPrint(a, "{{\"rank\":0,\"links\":[],\"load_limit_gb\":{s}}}", .{c[0]});
        try std.testing.expectEqual(c[1], (try read(a, json)).load_limit_gb);
    }
    try std.testing.expectEqual(@as(?f64, null), (try read(a, "{\"rank\":0,\"links\":[]}")).load_limit_gb);
}
