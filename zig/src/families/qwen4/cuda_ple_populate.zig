//! TF_QWEN4_PLE_POPULATE: prefault the mapped FP8 PLE shards at load; rows, tokens and demand advice stay.
const std = @import("std");
const cfg = @import("config.zig");
const env = @import("sys").environment;
const mapped = @import("core").safetensors.mapped_rows;
pub const name = "TF_QWEN4_PLE_POPULATE";
const width = 128;

pub fn requested(p: *cfg.Problem) !bool {
    return parse((env.Process{}).get(name), p);
}

fn parse(raw: ?[]const u8, p: *cfg.Problem) !bool {
    return env.value(bool, name, raw, false) catch {
        var buf: [256]u8 = undefined;
        return p.reject(std.fmt.bufPrint(&buf, name ++ " expected 0 or 1, got \"{f}\"", .{std.zig.fmtString(raw.?)}) catch name ++ " expected 0 or 1");
    };
}

/// TF_QWEN4_PLE_POPULATE=1 beside a setting it cannot serve, refused by name before the checkpoint opens.
pub fn refusal() ?[]const u8 {
    if (!(env.read(bool, "TF_QWEN4_PLE_POPULATE", false) catch false)) return null;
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
    payload: u64 = 0,
    pages: u64 = 0,
    attempted: u64 = 0,
    completed: u64 = 0,
    calls: usize = 0,
    errno: u32 = 0,
    room: u64 = 0,
};

/// After the engine opens. Room is the host's available memory, and on a shared pool also the device plan's room.
pub fn afterOpen(a: std.mem.Allocator, io: std.Io, platform: anytype, e: anytype, p: *cfg.Problem) !void {
    if (comptime !applies(@TypeOf(e.gpu))) return;
    if (!try requested(p)) return;
    const start = std.Io.Clock.awake.now(io).toNanoseconds();
    var r: Report = .{};
    const status = if (load(a, io, platform, e, &r)) |_| "ok" else |err| @errorName(err);
    const ms = @divTrunc(std.Io.Clock.awake.now(io).toNanoseconds() - start, std.time.ns_per_ms);
    const line = "Qwen4 " ++ name ++ ": {s}, {d} of {d} page bytes in {d} calls (payload {d}, room {d}, errno {d}) in {d} ms";
    const args = .{ status, r.completed, r.pages, r.calls, r.payload, r.room, r.errno, ms };
    if (std.mem.eql(u8, status, "ok")) std.log.info(line, args) else std.log.warn(line, args);
}

fn load(a: std.mem.Allocator, io: std.Io, platform: anytype, e: anytype, r: *Report) !void {
    if (comptime @import("builtin").os.tag != .linux) return error.UnsupportedOS;
    if (!e.gpu.ple_readahead) return error.ReadAheadDisabled;
    if (e.gpu.ple_bound != null) return error.PleHostCap;
    var table: ?[]const u8 = null;
    for (e.model.layers) |*layer| if (layer.ple) |ple| {
        if (table != null) return error.UnsupportedLayout;
        table = ple.table;
    };
    const cached = (try e.model.weights.mappedPle(table orelse return error.NoPleTable, width)) orelse return error.NoMappedFp8;
    r.room = try platform.pinnedRoom(a, io);
    if (try platform.sharedPool()) r.room = @min(r.room, e.o.budget -| e.plan.device);
    try populate(a, cached.shards, r, System{});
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

test "Qwen4 PLE populate: refuses the cap and read-ahead off by name before load" {
    const t = std.testing;
    const sys = @import("sys");
    const names = [_][:0]const u8{ "TF_QWEN4_PLE_POPULATE", "TF_PLE_READAHEAD", "TF_QWEN4_PLE_HOST_MIB" };
    var saved: [names.len]?[:0]u8 = undefined;
    for (names, &saved) |n, *s| s.* = if (std.c.getenv(n)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer for (names, saved) |n, s| {
        if (s) |v| {
            _ = sys.env.setenv(n, v.ptr, 1);
            t.allocator.free(v);
        } else _ = sys.env.unsetenv(n);
    };
    for (names) |n| _ = sys.env.unsetenv(n);
    try t.expectEqual(null, refusal());
    _ = sys.env.setenv("TF_QWEN4_PLE_POPULATE", "1", 1);
    if (@import("builtin").os.tag != .linux) return t.expect(refusal() != null);
    try t.expectEqual(null, refusal());
    _ = sys.env.setenv("TF_QWEN4_PLE_HOST_MIB", "2048", 1);
    try t.expect(std.mem.indexOf(u8, refusal().?, "TF_QWEN4_PLE_HOST_MIB") != null);
    _ = sys.env.setenv("TF_QWEN4_PLE_HOST_MIB", "0", 1);
    _ = sys.env.setenv("TF_PLE_READAHEAD", "0", 1);
    try t.expect(std.mem.indexOf(u8, refusal().?, "TF_PLE_READAHEAD") != null);
}
