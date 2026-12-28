//! TF_QWEN4_PLE_POPULATE: prefault the mapped packed PLE shards at load; rows, tokens and demand advice stay.
const std = @import("std");
const cfg = @import("config.zig");
const env = @import("sys").environment;
const mapped = @import("core").safetensors.mapped_rows;
pub const name = "TF_QWEN4_PLE_POPULATE";

pub fn requested(p: *cfg.Problem) !bool {
    return parse((env.Process{}).get(name), p);
}

fn parse(raw: ?[]const u8, p: *cfg.Problem) !bool {
    return env.value(bool, name, raw, false) catch {
        var buf: [256]u8 = undefined;
        return p.reject(std.fmt.bufPrint(&buf, name ++ " expected 0 or 1, got \"{f}\"", .{std.zig.fmtString(raw.?)}) catch name ++ " expected 0 or 1");
    };
}

/// A value other than 0 or 1, or 1 beside a setting it cannot serve, refused by name before the checkpoint opens.
pub fn refusal() ?[]const u8 {
    if (!(env.read(bool, name, false) catch return name ++ " expected 0 or 1; unset it or set one")) return null;
    if (@import("builtin").os.tag != .linux) return name ++ "=1: the load-time prefault is Linux only; unset it";
    if (!(env.read(bool, "TF_PLE_READAHEAD", true) catch true)) return name ++ "=1 needs PLE read-ahead; unset TF_PLE_READAHEAD=0 or this";
    if ((env.read(u64, "TF_QWEN4_PLE_HOST_MIB", 0) catch 0) > 0) return name ++ "=1 maps the whole PLE table outside TF_QWEN4_PLE_HOST_MIB's cap; unset one";
    return null;
}

/// The CUDA engine's GPU type carries the read-ahead switch and the PLE cap the prefault checks.
pub fn applies(comptime G: type) bool {
    return G.kind == .cuda and @hasField(G, "ple_readahead") and @hasField(G, "ple_bound");
}

pub const Report = struct {
    status: []const u8 = "off",
    payload: u64 = 0,
    pages: u64 = 0,
    attempted: u64 = 0,
    completed: u64 = 0,
    calls: usize = 0,
    errno: u32 = 0,
    room: u64 = 0,
};

/// After the engine opens. Room is the host's available memory, and on a shared pool also the device plan's room.
pub fn afterOpen(a: std.mem.Allocator, io: std.Io, platform: anytype, e: anytype, p: *cfg.Problem) !Report {
    if (comptime !applies(@TypeOf(e.gpu))) return .{};
    if (!try requested(p)) return .{};
    return run(a, io, platform, e, System{});
}

/// One attempt and its load line; a refusal or failure leaves demand reads as they were.
fn run(a: std.mem.Allocator, io: std.Io, platform: anytype, e: anytype, system: anytype) Report {
    const start = std.Io.Clock.awake.now(io).toNanoseconds();
    var r: Report = .{};
    r.status = if (load(a, io, platform, e, &r, system)) |_| "ok" else |err| @errorName(err);
    const ms = @divTrunc(std.Io.Clock.awake.now(io).toNanoseconds() - start, std.time.ns_per_ms);
    const line = "Qwen4 " ++ name ++ ": {s}, {d} of {d} page bytes in {d} calls (payload {d}, room {d}, errno {d}) in {d} ms";
    const args = .{ r.status, r.completed, r.pages, r.calls, r.payload, r.room, r.errno, ms };
    if (std.mem.eql(u8, r.status, "ok")) std.log.info(line, args) else std.log.warn(line, args);
    return r;
}

fn load(a: std.mem.Allocator, io: std.Io, platform: anytype, e: anytype, r: *Report, system: anytype) !void {
    if (comptime @import("builtin").os.tag != .linux) return error.UnsupportedOS;
    if (!e.gpu.ple_readahead) return error.ReadAheadDisabled;
    if (e.gpu.ple_bound != null) return error.PleHostCap;
    var table: ?[]const u8 = null;
    for (e.model.layers) |*layer| if (layer.ple) |ple| {
        if (table != null) return error.UnsupportedLayout;
        table = ple.table;
    };
    const heads = (e.c.ngram -| 1) * e.c.ngram_heads;
    if (heads == 0 or e.c.ple_dim % heads != 0) return error.UnsupportedLayout;
    const cached = (try e.model.weights.mappedPle(table orelse return error.NoPleTable, e.c.ple_dim / heads)) orelse return error.NoMappedPle;
    r.room = try platform.pinnedRoom(a, io);
    if (try platform.sharedPool()) r.room = @min(r.room, e.o.budget -| e.plan.device);
    try populate(a, cached.shards, r, system);
}

const System = struct {
    fn advise(_: System, at: usize, len: usize, flag: u32) u32 {
        const linux = std.os.linux;
        return @intCast(@backingInt(linux.errno(linux.madvise(@ptrFromInt(at), len, flag))));
    }
};

fn populate(a: std.mem.Allocator, shards: []const []const u8, r: *Report, system: anytype) !void {
    if (shards.len == 0) return error.EmptyTable;
    var spans: mapped.Ahead = .{};
    defer spans.deinit(a);
    for (shards) |shard| {
        if (shard.len == 0) return error.EmptyShard;
        r.payload += shard.len;
        try spans.add(a, shard);
    }
    // Trim shared edge pages once; separate mappings keep a failed call's unknown extent to one shard.
    const ranges = spans.ranges.items;
    std.mem.sort(mapped.Range, ranges, {}, mapped.lower);
    var end: usize = 0;
    for (ranges) |*range| {
        range.lo = @max(range.lo, end);
        end = @max(end, range.hi);
        r.pages += range.hi -| range.lo;
    }
    if (r.pages > r.room) return error.InsufficientRoom;
    for (ranges) |range| {
        if (range.lo >= range.hi) continue;
        const len = range.hi - range.lo;
        r.calls += 1;
        r.attempted += len;
        r.errno = system.advise(range.lo, len, mapped.populate_read);
        // Linux may have populated some pages even on error.
        if (r.errno != 0) return error.PopulateFailed;
        r.completed += len;
    }
}

test "Qwen4 PLE populate: refuses invalid switches by name" {
    const t = std.testing;
    var p: cfg.Problem = .{};
    for ([_]?[]const u8{ null, "", " \t", "0" }) |raw| try t.expect(!try parse(raw, &p));
    try t.expect(try parse("1", &p));
    for ([_][]const u8{ "off", "false", "no", "on", "2", " 0" }) |raw| {
        p = .{};
        try t.expectError(error.InvalidEnvironment, env.value(bool, name, raw, false));
        try t.expectError(error.UnsupportedQwen4, parse(raw, &p));
        try t.expect(std.mem.startsWith(u8, p.name(), name));
    }
}

test "Qwen4 PLE populate: bounds, room and partial failures" {
    const t = std.testing;
    const Recorder = struct {
        calls: usize = 0,
        seen: [3]mapped.Range = undefined,
        fail: usize = 0,

        fn advise(self: *@This(), at: usize, len: usize, flag: u32) u32 {
            std.debug.assert(flag == mapped.populate_read);
            self.seen[self.calls] = .{ .lo = at, .hi = at + len };
            self.calls += 1;
            return if (self.calls == self.fail) 22 else 0;
        }
    };
    const page = std.heap.pageSize();
    const buf = try t.allocator.alloc(u8, 7 * page);
    defer t.allocator.free(buf);
    const base = std.mem.alignForward(usize, @intFromPtr(buf.ptr), page);
    const b = buf[base - @intFromPtr(buf.ptr) ..];
    const shards = [_][]const u8{
        b[5 * page ..][0..1],
        b[page + 2 ..][0..page],
        b[page - 1 ..][0..2],
        b[2 * page + 6 ..][0..1],
    };
    var rec: Recorder = .{};
    var r: Report = .{ .room = 4 * page - 1 };
    try t.expectError(error.InsufficientRoom, populate(t.allocator, &shards, &r, &rec));
    try t.expectEqual(0, rec.calls);
    try t.expectEqual(4 * page, r.pages);
    r = .{ .room = 4 * page };
    try populate(t.allocator, &shards, &r, &rec);
    try t.expectEqual(page + 4, r.payload);
    try t.expectEqual(4 * page, r.completed);
    try t.expectEqual(r.completed, r.attempted);
    try t.expectEqual(3, rec.calls);
    try t.expectEqualSlices(mapped.Range, &.{
        .{ .lo = base, .hi = base + 2 * page },
        .{ .lo = base + 2 * page, .hi = base + 3 * page },
        .{ .lo = base + 5 * page, .hi = base + 6 * page },
    }, &rec.seen);
    rec = .{ .fail = 2 };
    r = .{ .room = 4 * page };
    try t.expectError(error.PopulateFailed, populate(t.allocator, &shards, &r, &rec));
    try t.expectEqual(2, rec.calls);
    try t.expectEqual(22, r.errno);
    try t.expectEqual(3 * page, r.attempted);
    try t.expectEqual(2 * page, r.completed);
}

/// The process settings a test changes, restored when it ends.
const Saved = struct {
    const names = [_][:0]const u8{ name, "TF_PLE_READAHEAD", "TF_QWEN4_PLE_HOST_MIB" };
    values: [names.len]?[:0]u8 = @splat(null),

    fn take() !Saved {
        var s: Saved = .{};
        for (names, &s.values) |n, *v| {
            if ((env.Process{}).get(n)) |raw| v.* = try std.testing.allocator.dupeSentinel(u8, raw, 0);
            _ = @import("sys").env.unsetenv(n);
        }
        return s;
    }
    fn restore(s: Saved) void {
        for (names, s.values) |n, v| {
            if (v) |raw| {
                _ = @import("sys").env.setenv(n, raw.ptr, 1);
                std.testing.allocator.free(raw);
            } else _ = @import("sys").env.unsetenv(n);
        }
    }
};

fn set(n: [:0]const u8, raw: [:0]const u8) void {
    _ = @import("sys").env.setenv(n, raw.ptr, 1);
}

test "Qwen4 PLE populate: refuses invalid values, the cap and read-ahead off by name before load" {
    const t = std.testing;
    const saved = try Saved.take();
    defer saved.restore();
    try t.expectEqual(null, refusal());
    for ([_][:0]const u8{ "off", "false", "no", "on", "2", " 0" }) |raw| {
        set(name, raw);
        try t.expectEqualStrings(name ++ " expected 0 or 1; unset it or set one", refusal().?);
    }
    set(name, "0");
    try t.expectEqual(null, refusal());
    set(name, "1");
    if (@import("builtin").os.tag != .linux) return t.expect(std.mem.startsWith(u8, refusal().?, name));
    try t.expectEqual(null, refusal());
    set("TF_QWEN4_PLE_HOST_MIB", "2048");
    try t.expect(std.mem.indexOf(u8, refusal().?, "TF_QWEN4_PLE_HOST_MIB") != null);
    set("TF_QWEN4_PLE_HOST_MIB", "0");
    set("TF_PLE_READAHEAD", "0");
    try t.expect(std.mem.indexOf(u8, refusal().?, "TF_PLE_READAHEAD") != null);
}

/// An opened engine and its platform, reduced to the fields afterOpen reads.
const Fake = struct {
    const Gpu = struct {
        pub const kind: @import("native_admission.zig").Backend = .cuda;
        ple_readahead: bool = true,
        ple_bound: ?*u8 = null,
    };
    const Weights = struct {
        shards: ?[]const []const u8,
        is_bf16: bool = false,
        asked: usize = 0,
        width: usize = 0,

        pub fn mappedPle(w: *Weights, _: []const u8, width: usize) !?@import("batch_lookup.zig").CachedPle {
            w.asked += 1;
            w.width = width;
            const shards = w.shards orelse return null;
            return .{ .shards = shards, .rows_per_shard = 1, .cols = width, .is_bf16 = w.is_bf16, .fp8_lut = @splat(0) };
        }
    };
    const Layer = struct { ple: ?struct { table: []const u8 } };
    const Engine = struct {
        gpu: Gpu = .{},
        c: struct { ple_dim: usize = 3 * 2 * 128, ngram: usize = 4, ngram_heads: usize = 2 } = .{},
        model: struct { layers: []const Layer, weights: *Weights },
        o: struct { budget: u64 = 0 } = .{},
        plan: struct { device: u64 = 0 } = .{},
    };
    const Platform = struct {
        room: u64,
        shared: bool = false,
        rooms: usize = 0,

        pub fn pinnedRoom(f: *Platform, _: std.mem.Allocator, _: std.Io) !u64 {
            f.rooms += 1;
            return f.room;
        }
        pub fn sharedPool(f: *Platform) !bool {
            return f.shared;
        }
    };
    const Counter = struct {
        calls: usize = 0,
        fn advise(c: *Counter, _: usize, _: usize, flag: u32) u32 {
            std.debug.assert(flag == mapped.populate_read);
            c.calls += 1;
            return 0;
        }
    };
};

test "Qwen4 PLE populate: afterOpen refuses, sizes room and populates end to end" {
    const t = std.testing;
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const saved = try Saved.take();
    defer saved.restore();
    const page = std.heap.pageSize();
    const buf = try t.allocator.alloc(u8, 4 * page);
    defer t.allocator.free(buf);
    const b = buf[std.mem.alignForward(usize, @intFromPtr(buf.ptr), page) - @intFromPtr(buf.ptr) ..];
    const shards = [_][]const u8{ b[0..page], b[page..][0 .. 2 * page] };
    const one = [_]Fake.Layer{ .{ .ple = null }, .{ .ple = .{ .table = "model.layers.1.ngram_embedding" } } };
    const two = [_]Fake.Layer{ .{ .ple = .{ .table = "a" } }, .{ .ple = .{ .table = "b" } } };
    const none = [_]Fake.Layer{.{ .ple = null }};
    const Case = struct {
        want: []const u8,
        layers: []const Fake.Layer = &one,
        gpu: Fake.Gpu = .{},
        mapped: bool = true,
        is_bf16: bool = false,
        ngram: usize = 4,
        room: u64 = 1 << 40,
        shared: bool = false,
        budget: u64 = 0,
        device: u64 = 0,
        asked: usize = 1,
    };
    var bound: u8 = 0;
    const cases = [_]Case{
        .{ .want = "ReadAheadDisabled", .gpu = .{ .ple_readahead = false }, .asked = 0 },
        .{ .want = "PleHostCap", .gpu = .{ .ple_bound = &bound }, .asked = 0 },
        .{ .want = "UnsupportedLayout", .layers = &two, .asked = 0 },
        .{ .want = "UnsupportedLayout", .ngram = 1, .asked = 0 },
        .{ .want = "NoPleTable", .layers = &none, .asked = 0 },
        .{ .want = "NoMappedPle", .mapped = false },
        .{ .want = "InsufficientRoom", .room = 3 * page - 1 },
        .{ .want = "InsufficientRoom", .shared = true, .budget = 10 * page, .device = 7 * page + 1 },
        .{ .want = "ok", .room = 3 * page },
        .{ .want = "ok", .is_bf16 = true, .room = 3 * page },
        .{ .want = "ok", .shared = true, .budget = 10 * page, .device = 7 * page },
    };
    var p: cfg.Problem = .{};
    for (cases) |case| {
        var w: Fake.Weights = .{ .shards = if (case.mapped) &shards else null, .is_bf16 = case.is_bf16 };
        var e: Fake.Engine = .{ .gpu = case.gpu, .model = .{ .layers = case.layers, .weights = &w } };
        e.c.ngram = case.ngram;
        e.o.budget = case.budget;
        e.plan.device = case.device;
        var f: Fake.Platform = .{ .room = case.room, .shared = case.shared };
        var counter: Fake.Counter = .{};
        const r = run(t.allocator, t.io, &f, &e, &counter);
        try t.expectEqualStrings(case.want, r.status);
        try t.expectEqual(case.asked, w.asked);
        if (case.asked > 0) try t.expectEqual(128, w.width);
        const ok = std.mem.eql(u8, case.want, "ok");
        try t.expectEqual(@as(usize, if (ok) shards.len else 0), counter.calls);
        if (ok) try t.expectEqual(3 * page, r.completed);
        if (case.shared and case.mapped) try t.expectEqual(@min(case.room, case.budget -| case.device), r.room);
        // The process path: off does nothing; on, every refusal and room case stops before any advice.
        w.asked = 0;
        set(name, "0");
        try t.expectEqualStrings("off", (try afterOpen(t.allocator, t.io, &f, &e, &p)).status);
        try t.expectEqual(0, w.asked);
        if (ok) continue;
        set(name, "1");
        try t.expectEqualStrings(case.want, (try afterOpen(t.allocator, t.io, &f, &e, &p)).status);
        try t.expectEqual(case.asked, w.asked);
    }
    set(name, "on");
    var w: Fake.Weights = .{ .shards = &shards };
    var e: Fake.Engine = .{ .model = .{ .layers = &one, .weights = &w } };
    var f: Fake.Platform = .{ .room = 1 << 40 };
    try t.expectError(error.UnsupportedQwen4, afterOpen(t.allocator, t.io, &f, &e, &p));
    try t.expect(std.mem.startsWith(u8, p.name(), name));
    try t.expectEqual(0, w.asked);
    try t.expectEqual(0, f.rooms);
}
