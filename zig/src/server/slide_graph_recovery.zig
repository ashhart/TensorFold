//! Durable pending forget-recovery records beside the fact graph, written precommit and reconciled on retry.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const living = @import("living");
const json = @import("json");
const slide_graph = @import("slide_graph.zig");
const Fact = slide_graph.Fact;
const Allocator = std.mem.Allocator;
const Io = std.Io;

const suffix = ".restore-pending";

/// The largest pending file the reader accepts; writers refuse anything larger before committing.
pub const max_bytes: usize = 1 << 24;

/// Tests can fail either directory sync without touching the graph or bank stores.
pub const SyncFault = enum { none, pending, graph };
pub var test_sync_fault: if (builtin.is_test) SyncFault else void = if (builtin.is_test) .none else {};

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
    /// The target's state before the delete: newer replacements stay untouched on recovery.
    target_state: ?slide_graph.State = null,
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

fn testSync(kind: SyncFault) !void {
    if (comptime builtin.is_test) {
        if (test_sync_fault == kind) return error.DirectorySyncFailed;
    }
}

/// Syncs the pending file's directory after its publication or removal; before the bank commits a delete.
fn syncPendingDir(a: Allocator, io: Io, graph_path: []const u8) !void {
    const path = try pathFor(a, graph_path);
    try testSync(.pending);
    try living.memory.store.syncParent(io, path);
}

/// Syncs the graph directory before the pending record that protects a recovery is removed.
pub fn syncGraphDir(io: Io, graph_path: []const u8) !void {
    try testSync(.graph);
    try living.memory.store.syncParent(io, graph_path);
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
    const bytes = Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_bytes + 1)) catch |e| switch (e) {
        error.FileNotFound => return list,
        error.StreamTooLong => return error.RecoveryTooLarge,
        else => return error.BadRecovery,
    };
    if (bytes.len > max_bytes) return error.RecoveryTooLarge;
    const root = switch (try json.parse(a, bytes)) {
        .ok => |v| v,
        .err => return error.BadRecovery,
    };
    for ((root.field("pending") orelse return error.BadRecovery).items() orelse return error.BadRecovery) |item| {
        if (item != .object) return error.BadRecovery;
        const state = if (item.strField("target_state")) |name|
            std.meta.stringToEnum(slide_graph.State, name) orelse return error.BadRecovery
        else
            null;
        var p: Pending = .{
            .target = try intField(item, "target", u32),
            .target_fp = try fpField(item, "target_fp"),
            .target_state = state,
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
        try syncPendingDir(a, io, graph_path);
        return;
    }
    const items = try a.alloc(json.Value, list.len);
    for (list, items) |p, *out| {
        const o = try json.newObject(a);
        try o.put(a, "target", try json.intValue(a, p.target));
        try putFp(a, o, "target_fp", p.target_fp);
        if (p.target_state) |state| try o.put(a, "target_state", .{ .string = @tagName(state) });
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
    if (body.len > max_bytes) return error.RecoveryTooLarge;
    if (std.fs.path.dirname(path)) |dir| try Io.Dir.cwd().createDirPath(io, dir);
    const staged = try platform.atomic_file.stagePrivate(a, path, &.{body});
    try platform.atomic_file.commit(a, staged, path);
    try syncPendingDir(a, io, graph_path);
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

test "folded delete: recovery serialized limit is inclusive, oversize is refused before mutation and exact old records load" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const ta = std.testing.allocator;
    const dir = try tmp.dir.realPathFileAlloc(io, ".", ta);
    defer ta.free(dir);
    const path = try std.fs.path.join(ta, &.{ dir, "graph.json" });
    defer ta.free(path);
    var arena = std.heap.ArenaAllocator.init(ta);
    defer arena.deinit();
    const a = arena.allocator();
    const fp: Fingerprint = .{ .present = true, .at = 9, .hash = 0x77 };
    var restored = [_]RestoredRef{.{ .id = 4, .fp = fp }};
    const rec: Pending = .{ .target = 8, .target_fp = fp, .target_state = .learned, .restored = &restored, .reason = "" };
    try store(a, io, path, &.{rec});
    const side = try pathFor(a, path);
    const side_name = "graph.json.restore-pending";
    const base: usize = @intCast((try Io.Dir.cwd().statFile(io, side, .{})).size);
    const need = max_bytes - base; // one escaped quote adds its backslash on top of reason.len
    const lens = [_]usize{ need - 2, need - 1, need };
    var reasons: [3][]u8 = undefined;
    for (lens, 0..) |len, i| {
        const r = try a.alloc(u8, len);
        @memset(r, 'x');
        r[len - 1] = '"';
        reasons[i] = r;
    }
    var minus = rec;
    minus.reason = reasons[0];
    try store(a, io, path, &.{minus});
    try std.testing.expectEqual(max_bytes - 1, @as(usize, @intCast((try Io.Dir.cwd().statFile(io, side, .{})).size)));
    try std.testing.expectEqual(@as(usize, 1), (try load(a, io, path)).items.len);
    var exact_rec = rec;
    exact_rec.reason = reasons[1];
    try store(a, io, path, &.{exact_rec});
    try std.testing.expectEqual(max_bytes, @as(usize, @intCast((try Io.Dir.cwd().statFile(io, side, .{})).size)));
    const exact = try tmp.dir.readFileAlloc(io, side_name, a, .limited(max_bytes + 1));
    try std.testing.expectEqual(max_bytes, exact.len);
    try tmp.dir.writeFile(io, .{ .sub_path = side_name, .data = exact }); // an old exact-size record on disk
    const loaded = try load(a, io, path);
    try std.testing.expectEqual(@as(usize, 1), loaded.items.len);
    try std.testing.expectEqual(@as(u32, 8), loaded.items[0].target);
    try std.testing.expectEqual(lens[1], loaded.items[0].reason.len);
    var plus = rec;
    plus.reason = reasons[2];
    try std.testing.expectError(error.RecoveryTooLarge, store(a, io, path, &.{plus}));
    const after = try tmp.dir.readFileAlloc(io, side_name, a, .limited(max_bytes + 1));
    try std.testing.expectEqualStrings(exact, after);
    const over = try a.alloc(u8, max_bytes + 1);
    @memcpy(over[0..max_bytes], exact);
    over[max_bytes] = ' ';
    try tmp.dir.writeFile(io, .{ .sub_path = side_name, .data = over });
    try std.testing.expectError(error.RecoveryTooLarge, load(a, io, path));
    try store(a, io, path, &.{});
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, side_name, .{}));
    try std.testing.expectEqual(@as(usize, 0), (try load(a, io, path)).items.len);
}
