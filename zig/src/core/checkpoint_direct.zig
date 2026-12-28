//! Layer tensors streamed past the page cache (stream_load + stream_load_files), the next while one packs.

const std = @import("std");
const builtin = @import("builtin");
const direct_io = @import("direct_io.zig");
const stream_load = @import("stream_load/root.zig");
const stream_files = @import("stream_load_files.zig");
const Checkpoint = @import("checkpoint.zig").Checkpoint;
const Tensor = @import("checkpoint.zig").Tensor;
const Shard = @import("safetensors.zig").File;
const Entry = @import("safetensors.zig").Entry;

/// One prefix's tensors: safetensors extents planned and streamed into an aligned buffer, plus lookup maps.
const Slot = struct {
    gpa: std.mem.Allocator = undefined,
    prefix: [320]u8 = undefined,
    prefix_len: usize = 0,
    names: std.ArrayList([]const u8) = .empty,
    extents: std.ArrayList(stream_load.Extent) = .empty,
    extent_idx: std.ArrayList(?usize) = .empty, // index into `extents`, or null for 0-byte tensors
    mapped: std.ArrayList(?usize) = .empty, // original mapped pointer for `repoint`, null when lazy or 0-byte
    buf: stream_load.Buffer = &.{}, // aligned storage reused across layers
    copies: std.StringHashMapUnmanaged([]const u8) = .empty,
    moved: std.AutoHashMapUnmanaged(usize, []const u8) = .empty,
    plan: ?stream_load.Plan = null,
    barrier: stream_load.Barrier = undefined,
    pipeline: stream_load.Pipeline = undefined,
    result: anyerror!void = {},
    running: bool = false,
    thread: ?std.Thread = null,

    fn deinit(s: *Slot, gpa: std.mem.Allocator) void {
        if (s.plan) |*p| p.deinit();
        if (s.buf.len != 0) gpa.free(s.buf);
        s.names.deinit(gpa);
        s.extents.deinit(gpa);
        s.extent_idx.deinit(gpa);
        s.mapped.deinit(gpa);
        s.copies.deinit(gpa);
        s.moved.deinit(gpa);
    }

    fn clearPlan(s: *Slot) void {
        if (s.plan) |*p| {
            p.deinit();
            s.plan = null;
        }
    }

    fn sink(s: *Slot) stream_load.Sink {
        return .{ .ptr = s, .buffer = buffer, .commit = commit };
    }

    fn buffer(ptr: *anyopaque, _: u32, len: usize) anyerror!stream_load.Buffer {
        const s: *Slot = @ptrCast(@alignCast(ptr));
        if (len == 0) return s.buf[0..0];
        if (s.buf.len < len) {
            if (s.buf.len != 0) s.gpa.free(s.buf);
            s.buf = &.{};
            s.buf = try s.gpa.alignedAlloc(u8, .fromByteUnits(stream_load.alignment), len);
        }
        return s.buf[0..len];
    }

    fn commit(ptr: *anyopaque, unit: u32, bytes: []const u8) anyerror!void {
        const s: *Slot = @ptrCast(@alignCast(ptr));
        if (bytes.len != s.plan.?.bytes[unit]) return error.BufferTooSmall;
    }

    fn runSync(s: *Slot, source: stream_load.Source, readers: usize) anyerror!void {
        s.pipeline = try stream_load.Pipeline.init(&s.plan.?, source, s.sink(), &s.barrier, .{
            .readers = readers -| 1,
            .window = 1,
        });
        try s.pipeline.run();
        try s.barrier.wait(0);
    }

    fn startAhead(s: *Slot, source: stream_load.Source, readers: usize) anyerror!void {
        s.pipeline = try stream_load.Pipeline.init(&s.plan.?, source, s.sink(), &s.barrier, .{
            .readers = readers -| 1,
            .window = 1,
        });
        s.result = {};
        s.running = true;
        s.thread = std.Thread.spawn(.{}, runThread, .{s}) catch blk: {
            runThread(s);
            break :blk null;
        };
    }

    fn runThread(s: *Slot) void {
        s.result = s.pipeline.run();
    }

    fn waitAhead(s: *Slot, cancel_it: bool) anyerror!void {
        if (!s.running) return;
        if (cancel_it) s.pipeline.cancel();
        const ready = if (!cancel_it) s.barrier.wait(0) else {};
        if (s.thread) |th| th.join();
        s.thread = null;
        s.running = false;
        if (!cancel_it) {
            try ready;
            try s.result;
        }
    }

    fn addTensor(s: *Slot, f: *const Shard, file: usize, name: []const u8, e: *const Entry) !void {
        const len = e.end - e.begin;
        try s.names.append(s.gpa, name);
        if (len == 0) {
            try s.extent_idx.append(s.gpa, null);
            try s.mapped.append(s.gpa, null);
        } else {
            const idx = s.extents.items.len;
            try s.extents.append(s.gpa, .{ .unit = 0, .file = @intCast(file), .offset = f.data + e.begin, .len = len });
            try s.extent_idx.append(s.gpa, idx);
            const addr: ?usize = if (f.lazy == null) @intFromPtr(f.map.memory.ptr) + f.data + e.begin else null;
            try s.mapped.append(s.gpa, addr);
        }
    }

    fn publish(s: *Slot, gpa: std.mem.Allocator) !void {
        const plan = &s.plan.?;
        try s.copies.ensureTotalCapacity(gpa, @intCast(s.names.items.len));
        try s.moved.ensureTotalCapacity(gpa, @intCast(s.names.items.len));
        for (s.names.items, s.extent_idx.items, s.mapped.items) |k, maybe_idx, maybe_addr| {
            const view: []const u8 = if (maybe_idx) |idx|
                s.buf[plan.at[idx]..][0..@intCast(s.extents.items[idx].len)]
            else
                &.{};
            s.copies.putAssumeCapacity(k, view);
            if (maybe_addr) |addr| s.moved.putAssumeCapacity(addr, view);
        }
        s.clearPlan();
    }
};

const LayerIndex = struct {
    const Ref = struct { file: u32, tensor: u32 };
    parent: []const u8,
    groups: std.StringHashMapUnmanaged(std.ArrayList(Ref)) = .empty,

    fn init(gpa: std.mem.Allocator, parent: []const u8, files: []const Shard) !LayerIndex {
        var index: LayerIndex = .{ .parent = try gpa.dupe(u8, parent) };
        errdefer index.deinit(gpa);
        for (files, 0..) |*f, fi| {
            for (f.names.keys(), 0..) |name, ti| {
                if (!std.mem.startsWith(u8, name, parent)) continue;
                const end = std.mem.indexOfScalarPos(u8, name, parent.len, '.') orelse continue;
                const group = try index.groups.getOrPut(gpa, name[0 .. end + 1]);
                if (!group.found_existing) group.value_ptr.* = .empty;
                try group.value_ptr.append(gpa, .{ .file = @intCast(fi), .tensor = @intCast(ti) });
            }
        }
        return index;
    }

    fn deinit(index: *LayerIndex, gpa: std.mem.Allocator) void {
        var groups = index.groups.valueIterator();
        while (groups.next()) |group| group.deinit(gpa);
        index.groups.deinit(gpa);
        gpa.free(index.parent);
    }
};

/// Off (every call a no-op) with TF_LOAD_DIRECT=0, no readers, bound snapshots, or unopenable shards.
pub const Layers = struct {
    gpa: std.mem.Allocator,
    ck: ?*Checkpoint = null,
    readers: usize = 0,
    files: stream_files.Files = undefined,
    has_files: bool = false,
    custom_source: ?stream_load.Source = null,
    slots: [2]Slot = .{ .{}, .{} },
    at: usize = 0, // the slot the next read fills
    ahead: bool = false, // slots[1 - at] is being streamed on its own thread
    current: ?*Slot = null, // the slot `enter` handed out last
    by_layer: ?LayerIndex = null,

    pub fn init(gpa: std.mem.Allocator, ck: *Checkpoint, readers: usize) Layers {
        if (readers == 0 or !direct_io.enabled() or ck.files.items.len == 0) return .{ .gpa = gpa };
        if (builtin.os.tag != .linux) {
            if (builtin.os.tag != .macos) return .{ .gpa = gpa };
            if (!(@import("sys").environment.loadDirectMetal() catch false)) return .{ .gpa = gpa };
        }
        return openMode(gpa, ck, readers, true);
    }

    /// Streams shards through page-cache reads on any OS (explicit fallback when direct I/O is unsupported).
    pub fn initBuffered(gpa: std.mem.Allocator, ck: *Checkpoint, readers: usize) Layers {
        if (readers == 0 or ck.files.items.len == 0) return .{ .gpa = gpa };
        return openMode(gpa, ck, readers, false);
    }

    /// Streams through a caller-supplied `stream_load.Source` (host fault-injection and fallback tests).
    pub fn initWithSource(gpa: std.mem.Allocator, ck: *Checkpoint, readers: usize, src: stream_load.Source) Layers {
        if (readers == 0 or ck.files.items.len == 0) return .{ .gpa = gpa };
        for (ck.files.items) |*f| if (f.snapshot != null) return .{ .gpa = gpa };
        return .{ .gpa = gpa, .ck = ck, .readers = readers, .custom_source = src };
    }

    fn openMode(gpa: std.mem.Allocator, ck: *Checkpoint, readers: usize, try_direct: bool) Layers {
        const files = ck.files.items;
        if (files.len > std.math.maxInt(u32)) return .{ .gpa = gpa };
        for (files) |*f| if (f.snapshot != null) return .{ .gpa = gpa };
        const paths = gpa.alloc([:0]const u8, files.len) catch return .{ .gpa = gpa };
        defer gpa.free(paths);
        for (files, paths) |*f, *path| path.* = f.path;
        // fallback to standard mmap when the OS or filesystem refuses reopening the shard paths
        const opened = (if (try_direct) stream_files.Files.open(gpa, paths) else stream_files.Files.openBuffered(gpa, paths)) catch return .{ .gpa = gpa };
        return .{ .gpa = gpa, .ck = ck, .readers = readers, .files = opened, .has_files = true };
    }

    pub fn on(l: *const Layers) bool {
        return l.ck != null;
    }

    /// Shards currently reading with O_DIRECT or F_NOCACHE (0 after fallback to buffered reads).
    pub fn directShards(l: *const Layers) usize {
        return if (l.has_files) l.files.directCount() else 0;
    }

    fn activeSource(l: *Layers) stream_load.Source {
        return l.custom_source orelse l.files.source();
    }

    /// `prefix`'s tensors as the copies `get` returns (streamed now unless read ahead), and `next`'s load begun.
    pub fn enter(l: *Layers, prefix: []const u8, next: ?[]const u8) !void {
        const ck = l.ck orelse return;
        ck.copies = null;
        l.current = null;
        var want: [320]u8 = undefined;
        const name = try std.fmt.bufPrint(&want, "{s}{s}", .{ ck.scope, prefix });
        const src = l.activeSource();
        var s = &l.slots[1 - l.at];
        const hit = l.ahead and std.mem.eql(u8, s.prefix[0..s.prefix_len], name);
        if (l.ahead) {
            l.ahead = false;
            try s.waitAhead(!hit);
            if (!hit) s.clearPlan();
        }
        if (!hit) {
            s = try l.collect(prefix);
            try s.runSync(src, l.readers);
        }
        try s.publish(l.gpa);
        ck.copies = &s.copies;
        l.current = s;
        // the slot read ahead into held the layer before this one: its bytes are on the device
        const next_slot = try l.collect(next orelse return);
        try next_slot.startAhead(src, l.readers);
        l.ahead = true;
    }

    /// The tensors `get` returns from the mapping again (a layer too large to read whole), after any read under way.
    pub fn mapped(l: *Layers) void {
        if (l.ahead) {
            l.ahead = false;
            l.slots[1 - l.at].waitAhead(true) catch {};
            l.slots[1 - l.at].clearPlan();
        }
        if (l.ck) |ck| ck.copies = null;
        l.current = null;
    }

    /// `enter` on `fmt`'s prefix for layer `i`, with layer `next`'s read begun (none on the last).
    pub fn layerAt(l: *Layers, comptime fmt: []const u8, i: usize, next: ?usize) !void {
        if (l.ck == null) return;
        var b: [2][160]u8 = undefined;
        const n = if (next) |j| try std.fmt.bufPrint(&b[1], fmt, .{j}) else null;
        try l.enter(try std.fmt.bufPrint(&b[0], fmt, .{i}), n);
    }

    /// The tensors in `v` (a pointer: fields, unions, optionals, arrays, slices) moved onto the current layer's copies.
    pub fn repoint(l: *const Layers, v: anytype) void {
        if (l.current) |s| walk(&s.moved, v);
    }

    /// `v.*` (layer `i` of `n`, mapped before the loop) on its copies: layerAt, then repoint.
    pub fn moved(l: *Layers, v: anytype, comptime fmt: []const u8, i: usize, n: usize) !@TypeOf(v.*) {
        try l.layerAt(fmt, i, if (i + 1 < n) i + 1 else null);
        l.repoint(v);
        return v.*;
    }

    pub fn deinit(l: *Layers) void {
        l.mapped();
        if (l.has_files) {
            l.files.close();
            l.has_files = false;
        }
        for (&l.slots) |*s| s.deinit(l.gpa);
        if (l.by_layer) |*index| index.deinit(l.gpa);
    }

    fn layerGroup(l: *Layers, prefix: []const u8) !?[]const LayerIndex.Ref {
        if (!std.mem.endsWith(u8, prefix, ".")) return null;
        const base = prefix[0 .. prefix.len - 1];
        const end = if (std.mem.lastIndexOfScalar(u8, base, '.')) |dot| dot + 1 else 0;
        const parent = prefix[0..end];
        if (l.by_layer == null) l.by_layer = try LayerIndex.init(l.gpa, parent, l.ck.?.files.items);
        const index = &l.by_layer.?;
        if (!std.mem.eql(u8, index.parent, parent)) return null;
        return if (index.groups.get(prefix)) |group| group.items else &.{};
    }

    /// The next slot planned over `prefix`'s safetensors header extents; works for mapped and lazy checkpoints.
    fn collect(l: *Layers, prefix: []const u8) !*Slot {
        const gpa = l.gpa;
        const ck = l.ck.?;
        const s = &l.slots[l.at];
        l.at = 1 - l.at;
        s.clearPlan();
        s.gpa = gpa;
        s.prefix_len = (try std.fmt.bufPrint(&s.prefix, "{s}{s}", .{ ck.scope, prefix })).len;
        s.names.clearRetainingCapacity();
        s.extents.clearRetainingCapacity();
        s.extent_idx.clearRetainingCapacity();
        s.mapped.clearRetainingCapacity();
        s.copies.clearRetainingCapacity();
        s.moved.clearRetainingCapacity();
        const full = s.prefix[0..s.prefix_len];
        if (try l.layerGroup(full)) |group| {
            for (group) |item| {
                const f = &ck.files.items[item.file];
                try s.addTensor(f, item.file, f.names.keys()[item.tensor], &f.names.values()[item.tensor]);
            }
        } else {
            for (ck.files.items, 0..) |*f, fi| {
                for (f.names.keys(), f.names.values()) |name, *entry| {
                    if (std.mem.startsWith(u8, name, full)) try s.addTensor(f, fi, name, entry);
                }
            }
        }
        s.plan = try stream_load.Plan.init(gpa, 1, s.extents.items, .{});
        s.barrier = stream_load.Barrier.init(ck.io, 1);
        return s;
    }
};

/// Each Tensor reachable from pointer `v` takes its copy's bytes; one not in the layer keeps the mapping.
fn walk(moved: *const std.AutoHashMapUnmanaged(usize, []const u8), v: anytype) void {
    const T = @typeInfo(@TypeOf(v)).pointer.child;
    if (T == Tensor) {
        if (v.bytes.len != 0) if (moved.get(@intFromPtr(v.bytes.ptr))) |c| {
            v.bytes = c;
        };
        return;
    }
    switch (@typeInfo(T)) {
        .@"struct" => |st| inline for (st.field_names) |f| walk(moved, &@field(v.*, f)),
        .@"union" => switch (v.*) {
            inline else => |*x| walk(moved, x),
        },
        .optional => if (v.*) |*x| walk(moved, x),
        .array => |a| if (holds(a.child)) for (v) |*x| walk(moved, x),
        .pointer => |p| if (p.size == .slice and !p.attrs.@"const" and holds(p.child)) for (v.*) |*x| walk(moved, x),
        else => {},
    }
}

/// Whether a value of `T` can hold a Tensor (walk skips byte and number arrays).
fn holds(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct", .@"union", .optional => true,
        .array => |a| holds(a.child),
        else => false,
    };
}

/// A safetensors image of U8 tensors, one per name, each `bytes` long and filled from its index.
fn testImage(a: std.mem.Allocator, names: []const []const u8, bytes: usize) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    for (names, 0..) |n, i| {
        if (i > 0) try header.append(a, ',');
        const entry = "\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}";
        try header.print(a, entry, .{ n, bytes, i * bytes, (i + 1) * bytes });
    }
    try header.append(a, '}');
    const out = try a.alloc(u8, 8 + header.items.len + names.len * bytes);
    std.mem.writeInt(u64, out[0..8], header.items.len, .little);
    @memcpy(out[8..][0..header.items.len], header.items);
    for (out[8 + header.items.len ..], 0..) |*b, i| b.* = @truncate(i * 31 + i / bytes);
    return out;
}

test "each layer's tensors come back as copies off the mapping, the same bytes, read ahead or not" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const shards = [_][]const []const u8{
        &.{ "layers.0.a", "layers.1.a", "head" },
        &.{ "layers.0.b", "layers.1.b", "layers.10.a" },
    };
    for (shards, 0..) |names, i| {
        const image = try testImage(gpa, names, 3 * 4096 + 17);
        defer gpa.free(image);
        var file: [32]u8 = undefined;
        const sub = try std.fmt.bufPrint(&file, "model-{d}.safetensors", .{i});
        try tmp.dir.writeFile(io, .{ .sub_path = sub, .data = image });
    }
    var path: [64]u8 = undefined;
    var ck = try Checkpoint.openModel(gpa, io, try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    var mapped: [6][]const u8 = undefined;
    const all = [_][]const u8{ "layers.0.a", "layers.0.b", "layers.1.a", "layers.1.b", "layers.10.a", "head" };
    for (all, &mapped) |n, *m| {
        for (ck.files.items) |*f| if (f.get(n)) |t| {
            m.* = t.bytes;
        };
    }
    var l = Layers.init(gpa, &ck, 3);
    defer l.deinit();
    if (!l.on()) return error.SkipZigTest;
    // layer 0 read now, 1 read ahead, 10 named out of order (its read ahead is for another prefix)
    const steps = [_]struct { []const u8, ?[]const u8, []const []const u8, []const usize }{
        .{ "layers.0.", "layers.1.", &.{ "layers.0.a", "layers.0.b" }, &.{ 0, 1 } },
        .{ "layers.1.", "layers.2.", &.{ "layers.1.a", "layers.1.b" }, &.{ 2, 3 } },
        .{ "layers.10.", null, &.{"layers.10.a"}, &.{4} },
        .{ "layers.1.b", null, &.{"layers.1.b"}, &.{3} },
    };
    for (steps) |st| {
        try l.enter(st[0], st[1]);
        for (st[2], st[3]) |n, m| {
            const t = try ck.get(n);
            try std.testing.expect(t.bytes.ptr != mapped[m].ptr);
            try std.testing.expectEqualSlices(u8, mapped[m], t.bytes);
        }
        // a name outside the layer stays on the mapping
        try std.testing.expectEqual(mapped[5].ptr, (try ck.get("head")).bytes.ptr);
    }
    try std.testing.expectEqual(@as(usize, 0), ck.unused());
}

test "layerAt names a layer and the next; repoint moves a map-first loader's views onto the same copies" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const names = [_][]const u8{ "layers.0.a", "layers.0.b", "layers.1.a", "layers.1.b", "head" };
    const image = try testImage(gpa, &names, 2 * 4096 + 5);
    defer gpa.free(image);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = image });
    var path: [64]u8 = undefined;
    var ck = try Checkpoint.openModel(gpa, io, try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    const Held = struct { a: Tensor, more: []Tensor, maybe: ?Tensor };
    var more: [2][1]Tensor = undefined;
    var map: [2]Held = undefined;
    for (&map, &more, 0..) |*m, *x, i| {
        var b: [32]u8 = undefined;
        x[0] = try ck.get(try std.fmt.bufPrint(&b, "layers.{d}.b", .{i}));
        const a = try ck.get(try std.fmt.bufPrint(&b, "layers.{d}.a", .{i}));
        m.* = .{ .a = a, .more = x, .maybe = try ck.get("head") };
    }
    const mapped = [2][2][]const u8{ .{ map[0].a.bytes, more[0][0].bytes }, .{ map[1].a.bytes, more[1][0].bytes } };
    var l = Layers.init(gpa, &ck, 2);
    defer l.deinit();
    if (!l.on()) return error.SkipZigTest;
    for (&map, 0..) |*m, i| {
        try l.layerAt("layers.{d}.", i, if (i == 0) 1 else null);
        l.repoint(m);
        try std.testing.expect(m.a.bytes.ptr != mapped[i][0].ptr and m.more[0].bytes.ptr != mapped[i][1].ptr);
        try std.testing.expectEqualSlices(u8, mapped[i][0], m.a.bytes);
        try std.testing.expectEqualSlices(u8, mapped[i][1], m.more[0].bytes);
        // the same copies `get` hands out, and a tensor outside the layer stays on the mapping
        var b: [32]u8 = undefined;
        const got = try ck.get(try std.fmt.bufPrint(&b, "layers.{d}.a", .{i}));
        try std.testing.expectEqual(got.bytes.ptr, m.a.bytes.ptr);
        try std.testing.expectEqual((try ck.get("head")).bytes.ptr, m.maybe.?.bytes.ptr);
    }
}

test "mapped puts a layer back on the mapping between read layers, the next one read again" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const names = [_][]const u8{ "layers.0.a", "layers.1.a", "layers.2.a" };
    const image = try testImage(gpa, &names, 2 * 4096 + 9);
    defer gpa.free(image);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = image });
    var path: [64]u8 = undefined;
    var ck = try Checkpoint.openModel(gpa, io, try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    var mapped: [3][]const u8 = undefined;
    for (names, &mapped) |n, *m| m.* = (try ck.get(n)).bytes;
    var l = Layers.init(gpa, &ck, 2);
    defer l.deinit();
    if (!l.on()) return error.SkipZigTest;
    // layer 0 read with layer 1's read ahead begun, then layer 1 kept on the mapping, then layer 2 read
    try l.enter("layers.0.", "layers.1.");
    try std.testing.expect((try ck.get("layers.0.a")).bytes.ptr != mapped[0].ptr);
    l.mapped();
    try std.testing.expectEqual(mapped[1].ptr, (try ck.get("layers.1.a")).bytes.ptr);
    try l.enter("layers.2.", null);
    const two = try ck.get("layers.2.a");
    try std.testing.expect(two.bytes.ptr != mapped[2].ptr);
    try std.testing.expectEqualSlices(u8, mapped[2], two.bytes);
    l.mapped();
    try std.testing.expectEqual(mapped[2].ptr, (try ck.get("layers.2.a")).bytes.ptr);
}

test "a shard shortened after open stops the layer it cuts with EndOfFile, the layer before it read" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const names = [_][]const u8{ "layers.0.a", "layers.1.a", "head" };
    const image = try testImage(gpa, &names, 3 * 4096 + 17);
    defer gpa.free(image);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = image });
    var path: [64]u8 = undefined;
    var ck = try Checkpoint.openModel(gpa, io, try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    var l = Layers.init(gpa, &ck, 2);
    defer l.deinit();
    if (!l.on()) return error.SkipZigTest;
    // the file now ends on a 4 KiB boundary inside layers.1.a (no mapped byte past it is touched)
    const f = &ck.files.items[0];
    const at: u64 = @intFromPtr(f.get("layers.1.a").?.bytes.ptr) - @intFromPtr(f.map.memory.ptr);
    {
        const file = try tmp.dir.openFile(io, "model.safetensors", .{ .mode = .read_write });
        defer file.close(io);
        try file.setLength(io, std.mem.alignForward(u64, at + 1, 4096));
    }
    try l.enter("layers.0.", null);
    try std.testing.expectEqual(@as(usize, 3 * 4096 + 17), (try ck.get("layers.0.a")).bytes.len);
    try std.testing.expectError(error.EndOfFile, l.enter("layers.1.", null));
}

test "TF_LOAD_DIRECT off or no readers leaves every call a no-op" {
    const gpa = std.testing.allocator;
    var ck: Checkpoint = .{ .gpa = gpa, .io = std.testing.io };
    var l = Layers.init(gpa, &ck, 0);
    defer l.deinit();
    try std.testing.expect(!l.on());
    try l.enter("layers.0.", "layers.1.");
    try l.layerAt("layers.{d}.", 0, 1);
    var t: Tensor = .{ .dtype = .u8, .rank = 0, .shape = undefined, .bytes = "x" };
    l.repoint(&t);
    try std.testing.expectEqualStrings("x", t.bytes);
    try std.testing.expectEqual(@as(?*const std.StringHashMapUnmanaged([]const u8), null), ck.copies);
}
