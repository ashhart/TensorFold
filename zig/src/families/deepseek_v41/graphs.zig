//! CUDA graphs for decode windows over cuda/graph_cache.zig, keyed by rows and context bucket; bits equal eager.

const std = @import("std");
const cuda = @import("cuda");
const tp = @import("tp");
const calls = @import("block_calls.zig");

pub const gc = cuda.graph_cache;

/// the graphed row counts (a window's rows are exact; this caps them)
pub const row_buckets = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64 };
/// context buckets 0-15 are `size` tokens each; past them each ends `grow` x further
pub const linear = 16;

/// Registry blank defaults include whitespace-only text; the old exact-string floor reader rejected it.
fn invalidLegacyBlank(raw: ?[]const u8) bool {
    return raw != null and raw.?.len != 0 and std.mem.trim(u8, raw.?, " \t\r\n").len == 0;
}

/// Graph capture keeps its strict unset-only default while draft pricing trims the same settings.
fn canonicalNumber(name: [:0]const u8) !void {
    const raw = @import("sys").environment.rawText(name) orelse return;
    if (raw.len != 0 and std.mem.eql(u8, raw, std.mem.trim(u8, raw, " \t\r\n"))) return;
    if (!@import("builtin").is_test) std.log.err("{s}=\"{f}\": expected {s}", .{ name, std.zig.fmtString(raw), @import("sys").environment.rule(name).forms });
    return error.InvalidEnvironment;
}

pub const Settings = struct {
    on: bool = false,
    max: u32 = 48,
    programs_max: u32 = 0,
    bucket: u32 = 2048,
    grow: f64 = 1.25,
    rows_max: u32 = 64,
    room: Room = .{},
    /// TF_DSV41_GRAPH_FLOOR=hold (default `shed`): under the floor a miss runs eagerly and held graphs stay
    floor_hold: bool = false,

    pub fn validate(s: Settings) !void {
        if (s.bucket == 0 or s.rows_max == 0 or s.rows_max > 64 or s.max > std.math.maxInt(u32) / 2)
            return error.BadGraphBucket;
        if (!std.math.isFinite(s.grow) or s.grow < 1 or s.grow > 16) return error.BadGraphBucket;
        if (!std.math.isFinite(s.room.cost_gib) or s.room.cost_gib < 0 or !std.math.isFinite(s.room.keep_gib) or s.room.keep_gib < 0)
            return error.BadGraphFloor;
        if (s.room.floor_gib) |f| if (!std.math.isFinite(f) or f < 0) return error.BadGraphFloor;
    }
    pub fn fromEnv() !Settings {
        return fromEnvOr(false);
    }

    /// The knobs; graphs `on_default` when TF_DSV41_GRAPHS is unset (every rank must agree).
    pub fn fromEnvOr(on_default: bool) !Settings {
        var s: Settings = .{ .on = on_default };
        s.on = try @import("sys").environment.read(bool, "TF_DSV41_GRAPHS", on_default);
        s.max = try @import("sys").environment.read(u32, "TF_DSV41_GRAPHS_MAX", 48);
        s.programs_max = try @import("sys").environment.read(u32, "TF_DSV41_PROGRAMS_MAX", 0);
        try canonicalNumber("TF_DSV41_GRAPH_BUCKET");
        s.bucket = try @import("sys").environment.read(u32, "TF_DSV41_GRAPH_BUCKET", 2048);
        s.grow = try @import("sys").environment.read(f64, "TF_DSV41_GRAPH_BUCKET_GROW", 1.25);
        try canonicalNumber("TF_DSV41_GRAPH_ROWS_MAX");
        const rows = try @import("sys").environment.read(u64, "TF_DSV41_GRAPH_ROWS_MAX", 64);
        if (rows == 0 or rows > 64) {
            if (!@import("builtin").is_test) std.log.err("TF_DSV41_GRAPH_ROWS_MAX={d}: graph capture requires 1..64", .{rows});
            return error.InvalidEnvironment;
        }
        s.rows_max = @intCast(rows);
        s.room = try Room.fromEnv();
        if (invalidLegacyBlank(@import("sys").environment.rawText("TF_DSV41_GRAPH_FLOOR"))) return error.BadGraphFloor;
        s.floor_hold = @import("sys").environment.read(bool, "TF_DSV41_GRAPH_FLOOR", false) catch return error.BadGraphFloor;
        try s.validate();
        return s;
    }
};

/// The end (exclusive) of bucket `b`: `size` steps, then x `grow` (truncated) rounded up to `size`, at least one step.
pub fn endOf(b: u32, size: u64, grow: f64) u64 {
    var e: u64 = size * @min(b + 1, linear);
    var i: u32 = linear;
    while (i <= b) : (i += 1) {
        const nxt: u64 = if (grow > 1) blk: {
            const prod: u64 = @intFromFloat(@trunc(@as(f64, @floatFromInt(e)) * grow));
            break :blk ((prod + size - 1) / size) * size;
        } else e + size;
        e = @max(nxt, e + size);
    }
    return e;
}

/// The context bucket of a window whose last position is `last` (the first bucket ending past it).
pub fn bucketOf(last: u64, size: u64, grow: f64) u32 {
    var b: u32 = 0;
    while (endOf(b, size, grow) <= last) b += 1;
    return b;
}

/// The last position bucket `b`'s graphs score keys for.
pub fn bucketEnd(b: u32, size: u64, limit: u64, grow: f64) u64 {
    return @min(endOf(b, size, grow) - 1, limit - 1);
}

/// `part`: 0 a whole window; 1 / 2 its head / tail graph (TF_DSV41_ROUND_GRAPH=split, round_graph.zig)
pub const Key = struct { rows: u32, ctx: u32, part: u8 = 0 };

pub const Cache = gc.Cache(Key);

/// Host programs outlive their window until an LRU miss. A split window shares one program across both graphs.
pub fn Programs(comptime Program: type) type {
    return struct {
        const Self = @This();
        const Entry = struct { arena: std.heap.ArenaAllocator, program: Program, used: u64 };

        entries: std.AutoArrayHashMapUnmanaged(Key, Entry) = .empty,
        tick: u64 = 0,
        evicted: u64 = 0,

        pub fn deinit(c: *Self, gpa: std.mem.Allocator) void {
            for (c.entries.values()) |*e| e.arena.deinit();
            c.entries.deinit(gpa);
        }

        /// Release the oldest before allocating the replacement. No previous window may still borrow its calls.
        pub fn lookup(c: *Self, key: Key, max: u32, name: []const u8) ?Program {
            c.tick += 1;
            if (c.entries.getPtr(key)) |e| {
                e.used = c.tick;
                return e.program;
            }
            while (max != 0 and c.entries.count() >= max) {
                const entries = c.entries.values();
                var oldest: usize = 0;
                for (entries, 0..) |e, i| {
                    if (e.used < entries[oldest].used) oldest = i;
                }
                const victim = &entries[oldest];
                c.evicted += 1;
                if ((c.evicted & (c.evicted - 1)) == 0)
                    std.log.scoped(.dsv41).info("{s} programs: eviction {d} ({d} held, max {d}), {d} calls, {d} arena bytes", .{ name, c.evicted, entries.len, max, victim.program.calls.len, victim.arena.queryCapacity() });
                victim.arena.deinit();
                c.entries.swapRemoveAt(oldest);
            }
            return null;
        }

        /// Only the arena's allocations escape emission, so the arena itself can move with its entry.
        pub fn put(c: *Self, gpa: std.mem.Allocator, key: Key, arena: std.heap.ArenaAllocator, program: Program) !void {
            try c.entries.putNoClobber(gpa, key, .{ .arena = arena, .program = program, .used = c.tick });
        }
    };
}

/// The window's start for emitting a graphed program: its end lands at the bucket's end (the indexer's NK).
pub fn emitStart(n: u32, b: u32, s: Settings, limit: u64) i64 {
    return @as(i64, @intCast(bucketEnd(b, s.bucket, limit, s.grow))) + 1 - n;
}

/// Why a window's program cannot be captured (null: it can): a glue step that reads the device on the host.
pub fn audit(cs: []const calls.Call) ?[]const u8 {
    for (cs) |c| {
        if (!c.glue) continue;
        if (std.mem.eql(u8, c.name, "glue.trace")) return "glue.trace downloads the streams";
        if (std.mem.eql(u8, c.name, "glue.ssd_ensure_prefill")) return "glue.ssd_ensure_prefill is prefill-only";
    }
    return null;
}

/// One more graph fits when its price leaves the hard floor and a 2K segment's floor (a fixed 5 GiB kept ~1 GiB).
pub const Room = struct {
    /// TF_DSV41_GRAPH_FLOOR_GIB set: MemAvailable at least this instead
    floor_gib: ?f64 = null,
    /// TF_DSV41_GRAPH_COST_MIB: a capture's price
    cost_gib: f64 = 64.0 / 1024.0,
    /// max(TF_DSV41_FLOOR_HARD_GIB, TF_DSV41_PF_WS_FLOOR_GIB + a 2K segment's host transient)
    keep_gib: f64 = 4.0,

    /// a 2K segment's own run-time memory: its buffers are the boot plan's, so only Engram's bulk-read batches
    pub const prefill_2k_gib: f64 = 64.0 / 1024.0;

    pub fn fromEnv() !Room {
        var r: Room = .{};
        if (try @import("sys").environment.read(?f64, "TF_DSV41_GRAPH_FLOOR_GIB", null)) |v| r.floor_gib = v;
        r.cost_gib = (try @import("sys").environment.read(f64, "TF_DSV41_GRAPH_COST_MIB", 64)) / 1024.0;
        const hard = try @import("kv").budget.hardFloorGiB();
        r.keep_gib = @max(hard, (try @import("kv").budget.workspaceFloorGiB()) + prefill_2k_gib);
        return r;
    }

    pub fn fits(r: Room, avail_gib: f64) bool {
        if (r.floor_gib) |f| return avail_gib >= f;
        return avail_gib - r.cost_gib >= r.keep_gib;
    }
};

/// The rule every graph cache asks (`room`): set once from the environment by the first cache made.
pub var rule: ?Room = null;

/// This rank's room for one more graph (true where /proc/meminfo cannot be read).
pub fn room() bool {
    const r = rule orelse blk: {
        rule = Room.fromEnv() catch Room{};
        break :blk rule.?;
    };
    return r.fits(memAvailableGiB() orelse return true);
}

/// MemAvailable now, in GiB, for a capture's measured cost (null: unknown).
pub fn meter() ?f64 {
    return memAvailableGiB();
}

/// MemAvailable in GiB (null where /proc/meminfo cannot be read): the prefill's handoff log.
pub fn memAvailableGiB() ?f64 {
    var buf: [4096]u8 = undefined;
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY });
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    return memAvailableOf(buf[0..@intCast(n)]);
}

fn memAvailableOf(text: []const u8) ?f64 {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var f = std.mem.tokenizeScalar(u8, line["MemAvailable:".len..], ' ');
        const kb = std.fmt.parseInt(u64, f.next() orelse return null, 10) catch return null;
        return @as(f64, @floatFromInt(kb)) / (1 << 20);
    }
    return null;
}

/// Every rank's verdict over the Collective (one all-gathered i32 a rank, outside any capture): true when all agree.
pub const Agreement = struct {
    d: *const cuda.Driver,
    comm: tp.collective.Collective,
    stream: cuda.Stream,
    dev: cuda.DeviceBuffer,
    host: cuda.HostBuffer,

    pub fn init(d: *const cuda.Driver, comm: tp.collective.Collective, stream: cuda.Stream) !Agreement {
        const w = comm.world();
        const dev = try cuda.DeviceBuffer.alloc(d, 4 * (w + 1));
        errdefer {
            var b = dev;
            b.free();
        }
        return .{ .d = d, .comm = comm, .stream = stream, .dev = dev, .host = try cuda.HostBuffer.alloc(d, 4 * (w + 1)) };
    }

    /// Collective peer for split-rank NVMe restart reconciliation (allGather of rank 0 candidates and rank votes).
    pub fn peer(a: *Agreement) @import("kv").sessions.reconcile_split.Peer {
        return .{ .ctx = a, .rank = a.comm.rank(), .world = a.comm.world(), .broadcast = peerBroadcast, .all_and = peerAllAnd };
    }

    fn peerBroadcast(ctx: *anyopaque, buf: []u8) anyerror!void {
        if (buf.len == 0) return;
        const a: *Agreement = @ptrCast(@alignCast(ctx));
        const w = a.comm.world();
        const chunk: usize = @min(buf.len, 64 << 10);
        var send_dev = try cuda.DeviceBuffer.alloc(a.d, chunk);
        defer send_dev.free();
        var recv_dev = try cuda.DeviceBuffer.alloc(a.d, chunk * w);
        defer recv_dev.free();
        var host = try cuda.HostBuffer.alloc(a.d, chunk);
        defer host.free();
        var off: usize = 0;
        while (off < buf.len) {
            const n = @min(chunk, buf.len - off);
            try a.stream.synchronize();
            if (a.comm.rank() == 0) {
                @memcpy(host.bytes[0..n], buf[off..][0..n]);
                try send_dev.uploadAsync(0, host.bytes[0..n], a.stream.handle);
            }
            try a.comm.allGather(send_dev.ptr, recv_dev.ptr, n, .u8, a.stream.handle);
            try recv_dev.downloadAsync(0, host.bytes[0..n], a.stream.handle);
            try a.stream.synchronize();
            try a.comm.check();
            if (a.comm.rank() != 0) @memcpy(buf[off..][0..n], host.bytes[0..n]);
            off += n;
        }
    }

    fn peerAllAnd(ctx: *anyopaque, vals: []u8) anyerror!void {
        if (vals.len == 0) return;
        const a: *Agreement = @ptrCast(@alignCast(ctx));
        const w = a.comm.world();
        const chunk: usize = @min(vals.len, 64 << 10);
        var send_dev = try cuda.DeviceBuffer.alloc(a.d, chunk);
        defer send_dev.free();
        var recv_dev = try cuda.DeviceBuffer.alloc(a.d, chunk * w);
        defer recv_dev.free();
        var host = try cuda.HostBuffer.alloc(a.d, chunk * w);
        defer host.free();
        var off: usize = 0;
        while (off < vals.len) {
            const n = @min(chunk, vals.len - off);
            try a.stream.synchronize();
            @memcpy(host.bytes[0..n], vals[off..][0..n]);
            try send_dev.uploadAsync(0, host.bytes[0..n], a.stream.handle);
            try a.comm.allGather(send_dev.ptr, recv_dev.ptr, n, .u8, a.stream.handle);
            try recv_dev.downloadAsync(0, host.bytes[0 .. n * w], a.stream.handle);
            try a.stream.synchronize();
            try a.comm.check();
            for (0..n) |i| {
                var ok: u8 = 1;
                for (0..w) |r| if (host.bytes[r * n + i] == 0) {
                    ok = 0;
                    break;
                };
                vals[off + i] = ok;
            }
            off += n;
        }
    }

    pub fn deinit(a: *Agreement) void {
        a.dev.free();
        a.host.free();
    }

    pub fn agree(a: *Agreement) gc.Agree {
        return .{ .ctx = a, .all = all };
    }

    fn verdict(comm: tp.collective.Collective, votes: []const i32) !bool {
        try comm.check();
        for (votes) |v| if (v != 1) return false;
        return true;
    }

    fn all(ctx: *anyopaque, ok: bool) anyerror!bool {
        const a: *Agreement = @ptrCast(@alignCast(ctx));
        const w = a.comm.world();
        try a.stream.synchronize();
        const h = a.host.slice(i32);
        h[0] = @intFromBool(ok);
        try a.dev.uploadAsync(0, std.mem.sliceAsBytes(h[0..1]), a.stream.handle);
        try a.comm.allGather(a.dev.ptr, a.dev.ptr + 4, 1, .i32, a.stream.handle);
        try a.dev.downloadAsync(4, std.mem.sliceAsBytes(h[1 .. 1 + w]), a.stream.handle);
        try a.stream.synchronize();
        return verdict(a.comm, h[1 .. 1 + w]);
    }
};

/// A graphed window's inputs (ids int64 [rows_max], start int32), copied from two alternating pinned staging halves.
pub const Statics = struct {
    pub const ids_off = 0;
    rows_max: u32,
    dev: cuda.DeviceBuffer,
    stages: [2]@import("host_stage.zig").Stage = @splat(.{}),
    half: u1 = 0,
    pub fn bytes(rows_max: u32) usize {
        return 8 * @as(usize, rows_max) + 256;
    }
    pub fn startOff(rows_max: u32) usize {
        return 8 * @as(usize, rows_max);
    }
    pub fn init(d: *const cuda.Driver, rows_max: u32) !Statics {
        return .{ .rows_max = rows_max, .dev = try cuda.DeviceBuffer.alloc(d, bytes(rows_max)) };
    }
    pub fn drain(s: *Statics) !void {
        for (&s.stages) |*st| try st.wait();
    }
    // Called only before first use or after drain succeeds.
    pub fn deinit(s: *Statics) void {
        for (&s.stages) |*st| st.close() catch unreachable;
        s.dev.free();
    }
    pub fn idsDev(s: *const Statics) u64 {
        return s.dev.ptr;
    }
    pub fn startDev(s: *const Statics) u64 {
        return s.dev.ptr + startOff(s.rows_max);
    }
    pub fn stage(s: *Statics, stream: cuda.Stream, ids: []const u32, start: u64) !void {
        if (ids.len > s.rows_max or start > std.math.maxInt(i32)) return error.TooManyRows;
        const st = &s.stages[s.half];
        const b = try st.take(stream.d, bytes(s.rows_max));
        @memset(b, 0);
        for (ids, 0..) |id, i| std.mem.writeInt(i64, b[8 * i ..][0..8], id, .little);
        std.mem.writeInt(i32, b[startOff(s.rows_max)..][0..4], @intCast(start), .little);
        try st.copyTo(s.dev, 0, stream);
        s.half +%= 1;
    }
};

pub const EngramStage = struct {
    layer: u32,
    cols: usize,
    dev: cuda.DeviceBuffer,
    stages: [2]@import("host_stage.zig").Stage = @splat(.{}),
    half: u1 = 0,
    pub fn init(d: *const cuda.Driver, layer: u32, rows_max: u32, cols: usize) !EngramStage {
        return .{ .layer = layer, .cols = cols, .dev = try cuda.DeviceBuffer.alloc(d, 2 * @as(usize, rows_max) * cols) };
    }
    pub fn drain(s: *EngramStage) !void {
        for (&s.stages) |*st| try st.wait();
    }
    pub fn deinit(s: *EngramStage) void {
        for (&s.stages) |*st| st.close() catch unreachable;
        s.dev.free();
    }
    pub fn begin(s: *EngramStage, n: usize) ![]u16 {
        if (2 * n * s.cols > s.dev.len) return error.TooManyRows;
        const b = try s.stages[s.half].take(s.dev.d, 2 * n * s.cols);
        return @alignCast(std.mem.bytesAsSlice(u16, b));
    }
    pub fn commit(s: *EngramStage, stream: cuda.Stream, n: usize) !void {
        if (s.stages[s.half].used != 2 * n * s.cols) return error.BadStage;
        try s.stages[s.half].copyTo(s.dev, 0, stream);
        s.half +%= 1;
    }
};

// -- host tests ---------------------------------------------------------------------------------------------------

test "graphs: context buckets as Python's (2,048 steps to 32K, then 1.25x rounded up to 2,048)" {
    // _ends(2048, 1.25, ...) = 2048, 4096, ..., 32768, 40960, 51200, 65536, 81920, 102400, 129024, ...
    const want = [_]u64{ 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432, 20480, 22528, 24576, 26624, 28672, 30720, 32768, 40960, 51200, 65536, 81920, 102400, 129024 };
    for (want, 0..) |e, b| try std.testing.expectEqual(e, endOf(@intCast(b), 2048, 1.25));
    try std.testing.expectEqual(@as(u32, 0), bucketOf(0, 2048, 1.25));
    try std.testing.expectEqual(@as(u32, 0), bucketOf(2047, 2048, 1.25));
    try std.testing.expectEqual(@as(u32, 1), bucketOf(2048, 2048, 1.25));
    try std.testing.expectEqual(@as(u32, 16), bucketOf(32768, 2048, 1.25));
    try std.testing.expectEqual(@as(u32, 17), bucketOf(40960, 2048, 1.25));
    try std.testing.expectEqual(@as(u64, 2047), bucketEnd(0, 2048, 1 << 20, 1.25));
    try std.testing.expectEqual(@as(u64, 3999), bucketEnd(1, 2048, 4000, 1.25)); // capped at limit - 1
    // grow 1: equal steps throughout
    try std.testing.expectEqual(@as(u64, 2048 * 20), endOf(19, 2048, 1.0));
}

test "graphs: emitted start puts the window's end at the bucket's end" {
    const s: Settings = .{};
    // a 5-row window in bucket 0: rows end at 2047, so end = start + n = 2048, NK = 2048 / ratio
    try std.testing.expectEqual(@as(i64, 2043), emitStart(5, 0, s, 1 << 20));
}

test "graphs: MemAvailable in GiB" {
    try std.testing.expectEqual(@as(?f64, 6.0), memAvailableOf("MemTotal: 1 kB\nMemAvailable:   6291456 kB\n"));
    try std.testing.expectEqual(@as(?f64, null), memAvailableOf("MemTotal: 1 kB\n"));
}

test "graphs: one more graph fits when its price leaves the hard floor and a 2K segment's floor and transient" {
    // served: TF_DSV41_FLOOR_HARD_GIB 4, TF_DSV41_PF_WS_FLOOR_GIB 3.5 -> keep max(4, 3.5 + 1/16) = 4
    const served: Room = .{ .keep_gib = @max(4.0, 3.5 + Room.prefill_2k_gib) };
    try std.testing.expect(served.fits(4.66)); // rank 1 after traffic
    try std.testing.expect(!served.fits(4.03));
    // a prefill floor above the hard floor raises what graphs must leave
    const high: Room = .{ .keep_gib = @max(4.0, 4.5 + Room.prefill_2k_gib) };
    try std.testing.expect(high.fits(4.66) and !high.fits(4.6));
    // TF_DSV41_GRAPH_FLOOR_GIB: the fixed floor of before
    const fixed: Room = .{ .floor_gib = 5.0 };
    try std.testing.expect(!fixed.fits(4.66) and fixed.fits(5.1));
}

/// A test rank's MemAvailable (GiB): what `testRoom` and `testMeter` read; a capture takes `cost` of it.
var test_avail: f64 = 0;

fn testRoom() bool {
    const r: Room = .{ .keep_gib = @max(4.0, 3.5 + Room.prefill_2k_gib) };
    return r.fits(test_avail);
}

fn testMeter() ?f64 {
    return test_avail;
}

const TestEngine = struct {
    slot: u8 = 0,
    fn engine(e: *TestEngine) gc.Engine {
        return .{ .ctx = e, .capture = capture, .launch = launch, .free = free };
    }
    fn capture(ctx: *anyopaque, _: cuda.Stream, _: gc.Body) anyerror!*anyopaque {
        test_avail -= 15.0 / 1024.0; // a graph's driver memory (~15 MiB)
        return &@as(*TestEngine, @ptrCast(@alignCast(ctx))).slot;
    }
    fn launch(_: *anyopaque, _: *anyopaque, _: cuda.Stream) anyerror!void {}
    fn free(_: *anyopaque, _: *anyopaque) void {}
};

fn noBody(_: *anyopaque, _: cuda.Stream) anyerror!void {}

test "graphs: rank 1 at 4.66 GiB captures, at 4.03 defers (eager, held graphs replay), and captures again once back" {
    var e: TestEngine = .{};
    var c = gc.Cache(u32).init(std.testing.allocator, e.engine(), .{ .max = 48, .hold = true });
    defer c.deinit();
    c.room = testRoom;
    c.meter = testMeter;
    const body: gc.Body = .{ .ctx = &e, .run = noBody };
    const stream: cuda.Stream = .{ .d = undefined, .handle = null };
    test_avail = 4.66;
    try std.testing.expectEqual(gc.Outcome.captured, try c.run(1, stream, 7, body));
    try std.testing.expectApproxEqAbs(@as(f64, 15), c.stats.capture_mib, 0.01);
    test_avail = 4.03;
    try std.testing.expectEqual(gc.Outcome.eager, try c.run(2, stream, 7, body));
    try std.testing.expectEqual(gc.Outcome.replayed, try c.run(1, stream, 7, body));
    try std.testing.expectEqual(@as(u64, 1), c.stats.eager);
    test_avail = 4.66;
    try std.testing.expectEqual(gc.Outcome.captured, try c.run(2, stream, 7, body));
    try std.testing.expectEqual(@as(usize, 2), c.count());
}
test "Snapshot state: graph settings refuse zero buckets, nonfinite growth and oversized row windows" {
    try std.testing.expectError(error.BadGraphBucket, (Settings{ .bucket = 0 }).validate());
    try std.testing.expectError(error.BadGraphBucket, (Settings{ .grow = std.math.nan(f64) }).validate());
    try std.testing.expectError(error.BadGraphBucket, (Settings{ .grow = std.math.inf(f64) }).validate());
    try std.testing.expectError(error.BadGraphBucket, (Settings{ .rows_max = 65 }).validate());
    try (Settings{}).validate();
}

test "Agreement: failed transport propagates PeerFailed instead of returning false on zeroed votes" {
    const Stub = struct {
        fail: bool = false,
        fn rankOf(_: *anyopaque) u32 {
            return 0;
        }
        fn worldOf(_: *anyopaque) u32 {
            return 2;
        }
        fn allReduce(_: *anyopaque, _: tp.collective.DevicePtr, _: tp.collective.DevicePtr, _: usize, _: tp.collective.DType, _: tp.collective.Op, _: tp.collective.Stream) tp.collective.Error!void {}
        fn allGather(_: *anyopaque, _: tp.collective.DevicePtr, _: tp.collective.DevicePtr, _: usize, _: tp.collective.DType, _: tp.collective.Stream) tp.collective.Error!void {}
        fn exchange(_: *anyopaque, _: tp.collective.DevicePtr, _: tp.collective.DevicePtr, _: usize, _: tp.collective.DType, _: u32, _: tp.collective.Stream) tp.collective.Error!void {}
        fn send(_: *anyopaque, _: tp.collective.DevicePtr, _: usize, _: tp.collective.DType, _: u32, _: tp.collective.Stream) tp.collective.Error!void {}
        fn recv(_: *anyopaque, _: tp.collective.DevicePtr, _: usize, _: tp.collective.DType, _: u32, _: tp.collective.Stream) tp.collective.Error!void {}
        fn barrier(_: *anyopaque) tp.collective.Error!void {}
        fn check(ptr: *anyopaque) tp.collective.Error!void {
            if (@as(*@This(), @ptrCast(@alignCast(ptr))).fail) return error.PeerFailed;
        }
        fn abort(_: *anyopaque) void {}
        const vtable: tp.collective.Collective.VTable = .{
            .kind = .roce,
            .rank = rankOf,
            .world = worldOf,
            .all_reduce = allReduce,
            .all_gather = allGather,
            .exchange = exchange,
            .send = send,
            .recv = recv,
            .barrier = barrier,
            .check = check,
            .abort = abort,
        };
        fn comm(self: *@This()) tp.collective.Collective {
            return .{ .ptr = self, .vtable = &vtable };
        }
    };
    var stub: Stub = .{ .fail = true };
    try std.testing.expectError(error.PeerFailed, Agreement.verdict(stub.comm(), &.{ 0, 0 }));
    stub.fail = false;
    try std.testing.expect(!try Agreement.verdict(stub.comm(), &.{ 1, 0 }));
    try std.testing.expect(try Agreement.verdict(stub.comm(), &.{ 1, 1 }));
}

test "Agreement: DeepSeek boot synchronizes ranks before session reconciliation collectives" {
    const src = @embedFile("cuda_model.zig");
    const upload = std.mem.lastIndexOf(u8, src, "try m.weights.upload(&m.driver, &b)") orelse return error.MissingUpload;
    const barrier = std.mem.indexOfPos(u8, src, upload, "if (world > 1) try comm.barrier();") orelse return error.MissingBootBarrier;
    const sessions = std.mem.indexOfPos(u8, src, upload, "sg.Sessions.init(") orelse return error.MissingSessionsInit;
    try std.testing.expect(upload < barrier and barrier < sessions);
}
