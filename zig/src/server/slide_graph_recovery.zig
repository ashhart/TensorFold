//! Durable pending forget-recovery records beside the fact graph, written precommit and reconciled on retry.
const std = @import("std");
const platform = @import("sys");
const json = @import("json");
const slide_graph = @import("slide_graph.zig");
const Fact = slide_graph.Fact;
const Allocator = std.mem.Allocator;
const Io = std.Io;

const suffix = ".restore-pending";

/// A fact's identity in the graph at the time the pending record was written.
pub const Fingerprint = struct {
    present: bool = false,
    at: i64 = 0,
    hash: u64 = 0,
};

pub const RestoredRef = struct {
    id: u32,
    fp: Fingerprint = .{},
};

pub const Pending = struct {
    target: u32,
    target_fp: Fingerprint = .{},
    restored: []RestoredRef = &.{},
    reason: []const u8 = "",
};

pub fn pathFor(a: Allocator, graph_path: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}{s}", .{ graph_path, suffix });
}

pub fn fingerprintOf(f: Fact) u64 {
    var h = std.hash.Wyhash.init(0x5446_5f52_4543);
    h.update(f.text);
    h.update(&.{0});
    h.update(f.source);
    h.update(std.mem.asBytes(&f.at));
    return h.final();
}

pub fn fingerprintFor(facts: []const Fact, id: u32) Fingerprint {
    for (facts) |f| if (f.id == id) return .{ .present = true, .at = f.at, .hash = fingerprintOf(f) };
    return .{};
}

pub fn matches(f: ?*const Fact, fp: Fingerprint) bool {
    if (fp.present) {
        const fact = f orelse return false;
        return fact.at == fp.at and fingerprintOf(fact.*) == fp.hash;
    }
    return f == null;
}

pub fn find(facts: []const Fact, id: u32) ?*const Fact {
    for (facts) |*f| if (f.id == id) return f;
    return null;
}

fn putFp(a: Allocator, o: *json.Object, key: []const u8, fp: Fingerprint) !void {
    try o.put(a, key, .{ .bool = fp.present });
    try o.put(a, try std.fmt.allocPrint(a, "{s}_at", .{key}), try json.intValue(a, fp.at));
    try o.put(a, try std.fmt.allocPrint(a, "{s}_hash", .{key}), try json.intValue(a, fp.hash));
}

fn intField(v: json.Value, key: []const u8, comptime T: type) !T {
    const f = v.get(key) orelse return error.BadRecovery;
    const text = switch (f) {
        .int => |t| t,
        else => return error.BadRecovery,
    };
    return std.fmt.parseInt(T, text, 10) catch error.BadRecovery;
}

fn fpField(v: json.Value, key: []const u8) !Fingerprint {
    const present = (v.get(key) orelse return error.BadRecovery);
    if (present != .bool) return error.BadRecovery;
    var at_buf: [64]u8 = undefined;
    const at_key = try std.fmt.bufPrint(&at_buf, "{s}_at", .{key});
    var hash_buf: [64]u8 = undefined;
    const hash_key = try std.fmt.bufPrint(&hash_buf, "{s}_hash", .{key});
    return .{
        .present = present.bool,
        .at = try intField(v, at_key, i64),
        .hash = try intField(v, hash_key, u64),
    };
}

pub fn load(a: Allocator, io: Io, graph_path: []const u8) !std.ArrayList(Pending) {
    var list: std.ArrayList(Pending) = .empty;
    const path = try pathFor(a, graph_path);
    const bytes = Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24)) catch |e| switch (e) {
        error.FileNotFound => return list,
        else => return error.BadRecovery,
    };
    const root = switch (try json.parse(a, bytes)) {
        .ok => |v| v,
        .err => return error.BadRecovery,
    };
    for ((root.field("pending") orelse return error.BadRecovery).items() orelse return error.BadRecovery) |item| {
        if (item != .object) return error.BadRecovery;
        var p: Pending = .{
            .target = try intField(item, "target", u32),
            .target_fp = try fpField(item, "target_fp"),
            .reason = item.strField("reason") orelse "",
        };
        const refs = (item.field("restored") orelse return error.BadRecovery).items() orelse return error.BadRecovery;
        const out = try a.alloc(RestoredRef, refs.len);
        for (refs, out) |r, *o| {
            if (r != .object) return error.BadRecovery;
            o.* = .{ .id = try intField(r, "id", u32), .fp = try fpField(r, "fp") };
        }
        p.restored = out;
        try list.append(a, p);
    }
    return list;
}

pub fn store(a: Allocator, io: Io, graph_path: []const u8, list: []const Pending) !void {
    const path = try pathFor(a, graph_path);
    if (list.len == 0) {
        Io.Dir.cwd().deleteFile(io, path) catch |e| switch (e) {
            error.FileNotFound => {},
            else => return e,
        };
        return;
    }
    const items = try a.alloc(json.Value, list.len);
    for (list, items) |p, *out| {
        const o = try json.newObject(a);
        try o.put(a, "target", try json.intValue(a, p.target));
        try putFp(a, o, "target_fp", p.target_fp);
        try o.put(a, "reason", .{ .string = p.reason });
        const refs = try a.alloc(json.Value, p.restored.len);
        for (p.restored, refs) |r, *ro| {
            const o2 = try json.newObject(a);
            try o2.put(a, "id", try json.intValue(a, r.id));
            try putFp(a, o2, "fp", r.fp);
            ro.* = .{ .object = o2 };
        }
        try o.put(a, "restored", .{ .array = refs });
        out.* = .{ .object = o };
    }
    const root = try json.newObject(a);
    try root.put(a, "version", try json.intValue(a, 1));
    try root.put(a, "pending", .{ .array = items });
    const body = try json.stringify(a, .{ .object = root }, .{ .compact = true });
    if (std.fs.path.dirname(path)) |dir| try Io.Dir.cwd().createDirPath(io, dir);
    const staged = try platform.atomic_file.stagePrivate(a, path, &.{body});
    try platform.atomic_file.commit(a, staged, path);
}

pub fn append(a: Allocator, io: Io, graph_path: []const u8, record: Pending) !void {
    var list = try load(a, io, graph_path);
    for (list.items) |*p| {
        if (p.target == record.target) {
            p.* = record;
            return store(a, io, graph_path, list.items);
        }
    }
    try list.append(a, record);
    try store(a, io, graph_path, list.items);
}

pub fn removeTarget(a: Allocator, io: Io, graph_path: []const u8, target: u32) !void {
    var list = try load(a, io, graph_path);
    var n: usize = 0;
    for (list.items) |p| {
        if (p.target == target) continue;
        list.items[n] = p;
        n += 1;
    }
    list.items.len = n;
    try store(a, io, graph_path, list.items);
}
