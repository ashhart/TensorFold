//! Inkling 2 Mini's HIP stream state without a device: a runtime that records every call, optionally over host bytes.
const std = @import("std");
const hip = @import("hip");
const family = @import("inkling2_family");
const config = family.config;
const plan_ = family.plan;
const loop = family.loop;
const snapshot = @import("hip_snapshot.zig");
const engine = @import("hip_engine.zig");
const config_test = family.config_test;
const t = std.testing;

/// One runtime call as the engine made it; addresses are what `alloc` handed out.
pub const Call = union(enum) {
    alloc: usize,
    free: u64,
    upload: struct { dst: u64, n: usize },
    copy: struct { dst: u64, src: u64, n: usize, stream: usize },
    fill: struct { dst: u64, value: u8, n: usize, stream: usize },
    sync: usize,
};

/// A runtime whose allocations are addresses (`backed` false) or host bytes (`backed` true) and whose calls are kept.
pub const Fake = struct {
    pub var calls: std.ArrayList(Call) = .empty;
    pub var backed = false;
    var next: u64 = 1 << 40;
    var live: std.AutoHashMapUnmanaged(u64, []u8) = .empty;
    /// The allocation (counted from 0) that fails, for refusal paths.
    pub var fail_alloc: ?usize = null;
    var n_allocs: usize = 0;
    /// The device copy (counted from 0) that fails.
    pub var fail_copy: ?usize = null;
    var n_copies: usize = 0;

    fn record(c: Call) void {
        calls.append(t.allocator, c) catch @panic("test call list");
    }

    fn alloc(out: *hip.abi.DevicePtr, n: usize) callconv(.c) hip.abi.Result {
        defer n_allocs += 1;
        if (fail_alloc) |f| if (f == n_allocs) return 2;
        record(.{ .alloc = n });
        if (backed) {
            const mem = std.heap.page_allocator.alloc(u8, n) catch return 2;
            live.put(t.allocator, @intFromPtr(mem.ptr), mem) catch return 2;
            out.* = mem.ptr;
        } else {
            out.* = @ptrFromInt(next);
            next += std.mem.alignForward(u64, n, 1 << 21);
        }
        return 0;
    }

    fn free(p: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
        record(.{ .free = @intFromPtr(p) });
        if (live.fetchRemove(@intFromPtr(p))) |kv| std.heap.page_allocator.free(kv.value);
        return 0;
    }

    fn upload(dst: hip.abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) hip.abi.Result {
        record(.{ .upload = .{ .dst = @intFromPtr(dst), .n = n } });
        if (backed) @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], src[0..n]);
        return 0;
    }

    fn copy(dst: hip.abi.DevicePtr, src: hip.abi.DevicePtr, n: usize, s: hip.abi.Stream) callconv(.c) hip.abi.Result {
        defer n_copies += 1;
        if (fail_copy) |f| if (f == n_copies) return 1;
        record(.{ .copy = .{ .dst = @intFromPtr(dst), .src = @intFromPtr(src), .n = n, .stream = @intFromPtr(s) } });
        if (backed) @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }

    fn fill(dst: hip.abi.DevicePtr, value: c_int, n: usize, s: hip.abi.Stream) callconv(.c) hip.abi.Result {
        record(.{ .fill = .{ .dst = @intFromPtr(dst), .value = @intCast(value), .n = n, .stream = @intFromPtr(s) } });
        if (backed) @memset(@as([*]u8, @ptrCast(dst.?))[0..n], @intCast(value));
        return 0;
    }

    fn sync(s: hip.abi.Stream) callconv(.c) hip.abi.Result {
        record(.{ .sync = @intFromPtr(s) });
        return 0;
    }

    pub fn runtime() hip.Runtime {
        var r: hip.Runtime = .{ .lib = undefined, .api = undefined };
        r.api.hipMalloc = alloc;
        r.api.hipFree = free;
        r.api.hipMemcpyHtoD = upload;
        r.api.hipMemcpyDtoDAsync = copy;
        r.api.hipMemsetAsync = fill;
        r.api.hipStreamSynchronize = sync;
        return r;
    }

    pub fn reset(with_memory: bool) void {
        calls.deinit(t.allocator);
        calls = .empty;
        var it = live.valueIterator();
        while (it.next()) |v| std.heap.page_allocator.free(v.*);
        live.deinit(t.allocator);
        live = .empty;
        backed = with_memory;
        next = 1 << 40;
        fail_alloc = null;
        n_allocs = 0;
        fail_copy = null;
        n_copies = 0;
    }

    pub fn count(comptime tag: std.meta.Tag(Call)) usize {
        var n: usize = 0;
        for (calls.items) |c| n += @intFromBool(c == tag);
        return n;
    }

    /// The bytes of a backed allocation from its device address on.
    pub fn bytes(addr: u64, n: usize) []u8 {
        return @as([*]u8, @ptrFromInt(addr))[0..n];
    }
};

/// A checkpoint's config and plan, and weights that carry only them (the state reads nothing else).
pub const Shape = struct {
    arena: std.heap.ArenaAllocator,
    w: engine.Weights,

    pub fn init(s: *Shape, json: []const u8) !void {
        s.arena = .init(t.allocator);
        errdefer s.arena.deinit();
        var why: config.Why = .{};
        s.w = undefined;
        s.w.c = try config.parse(s.arena.allocator(), json, &why);
        var prec: [config.max_layers]plan_.Precision = @splat(.nvfp4);
        s.w.p = try plan_.build(&s.w.c.text, prec[0..s.w.c.text.layers]);
    }

    pub fn deinit(s: *Shape) void {
        s.arena.deinit();
    }
};

/// The 64-bit words of a seeded pattern, word i from `seed` and i.
pub fn pattern(out: []u8, seed: u64) void {
    for (std.mem.bytesAsSlice(u64, @as([]align(8) u8, @alignCast(out[0 .. out.len / 8 * 8]))), 0..) |*w, i| {
        var z = seed +% (@as(u64, i) +% 1) *% 0x9e3779b97f4a7c15;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        w.* = z ^ (z >> 31);
    }
    for (out[out.len / 8 * 8 ..], 0..) |*b, i| b.* = @truncate(seed +% i);
}

/// A restore at `at` into `out` (old bytes), from positions, not the walk: kept rows at position mod ring, all conv.
pub fn restoredReference(c: *const config.Text, p: *const plan_.Plan, from_layout: *const loop.CacheLayout, from: []const u8, to_layout: *const loop.CacheLayout, out: []u8, at: u64) void {
    for (p.visits[0..p.n_visits]) |visit| {
        const layer = p.at(visit.layer);
        const rb: u64 = @as(u64, layer.heads.dim) * 2;
        const kv: u64 = layer.heads.kv;
        const src = from_layout.at(visit.cache_slot);
        const dst = to_layout.at(visit.cache_slot);
        const ring_src = src.kv_bytes / (2 * kv * rb);
        const ring_dst = dst.kv_bytes / (2 * kv * rb);
        const keep: u64 = if (layer.kind == .global) at else @min(at, c.window - 1);
        for (0..2) |half| for (0..kv) |head| {
            var pos = at - keep;
            while (pos < at) : (pos += 1) {
                const s = src.kv_offset + half * src.kv_bytes / 2 + (head * ring_src + pos % ring_src) * rb;
                const d = dst.kv_offset + half * dst.kv_bytes / 2 + (head * ring_dst + pos % ring_dst) * rb;
                @memcpy(out[d..][0..rb], from[s..][0..rb]);
            }
        };
    }
    const conv = from_layout.at(0).conv_offset;
    @memcpy(out[to_layout.at(0).conv_offset..to_layout.bytes], from[conv..from_layout.bytes]);
}

const stream_handle: usize = 0x5000;

fn stream(r: *const hip.Runtime) hip.Stream {
    return .{ .r = r, .handle = @ptrFromInt(stream_handle) };
}

test "inkling2 hip state: a stream's bytes on Mini and tiny-inkling2-mini at 8K, 32K, 128K and 1M" {
    const contexts = [_]u32{ 8192, 32768, 131072, 1_048_576 };
    const layouts = [2][4]u64{
        .{ 775_585_792, 1_580_892_160, 4_802_117_632, 34_866_888_704 },
        .{ 98_017_280, 223_846_400, 727_162_880, 5_424_783_360 },
    };
    // past the cache: rewind sites, the conv backup, the window's history and the last-logits row
    const past = [2][4]u64{ .{ 6_144, 3_833_856, 20_447_232, 800_232 }, .{ 3_840, 368_640, 1_966_080, 800_232 } };
    const streams = [2][4]u64{
        .{ 800_673_256, 1_605_979_624, 4_827_205_096, 34_891_976_168 },
        .{ 101_156_072, 226_985_192, 730_301_672, 5_427_922_152 },
    };
    for ([_][]const u8{ config_test.mini, config_test.tiny_mini }, 0..) |json, i| {
        var shape: Shape = undefined;
        try shape.init(json);
        defer shape.deinit();
        for (contexts, 0..) |context, j| {
            Fake.reset(false);
            defer Fake.reset(false);
            var rt = Fake.runtime();
            var m = try engine.Model.init(t.allocator, &rt, stream(&rt), &shape.w, context);
            defer m.deinit();
            try t.expectEqual(layouts[i][j], m.layout.bytes);
            try t.expectEqual(streams[i][j], engine.streamBytes(&m));
            // what the next stream allocates, call by call: the cache layout, then the four buffers past it
            const before = Fake.calls.items.len;
            try m.addSlots(stream(&rt), 2);
            var sizes: std.ArrayList(usize) = .empty;
            defer sizes.deinit(t.allocator);
            for (Fake.calls.items[before..]) |c| if (c == .alloc) try sizes.append(t.allocator, c.alloc);
            try t.expectEqualSlices(usize, &.{ layouts[i][j], past[i][0], past[i][1], past[i][2], past[i][3] }, sizes.items);
            var sum: u64 = 0;
            for (sizes.items) |n| sum += n;
            try t.expectEqual(engine.streamBytes(&m), sum);
            try t.expectEqual(@as(usize, 2), m.n_slots);
        }
    }
}

test "inkling2 hip state: the forward's shared scratch, allocated once at init" {
    const contexts = [_]u32{ 8192, 32768, 131072, 1_048_576 };
    const want = [2][4]u64{
        .{ 848_778_624, 848_778_624, 925_455_744, 2_356_761_984 },
        .{ 186_783_104, 186_783_104, 212_342_144, 450_893_184 },
    };
    for ([_][]const u8{ config_test.mini, config_test.tiny_mini }, want) |json, row| {
        var shape: Shape = undefined;
        try shape.init(json);
        defer shape.deinit();
        for (contexts, row) |context, bytes_want| {
            Fake.reset(false);
            defer Fake.reset(false);
            var rt = Fake.runtime();
            var m = try engine.Model.init(t.allocator, &rt, stream(&rt), &shape.w, context);
            defer m.deinit();
            try t.expectEqual(bytes_want, engine.scratchBytes(&shape.w.c.text, context));
            // 48 scratch buffers, then the first stream's five
            try t.expectEqual(@as(usize, 48 + 5), Fake.count(.alloc));
            var sum: u64 = 0;
            for (Fake.calls.items[0..48]) |c| sum += c.alloc;
            try t.expectEqual(bytes_want, sum);
            try t.expectEqual(@as(usize, 48), m.buffers.items.len);
        }
    }
}

test "inkling2 hip state: the rewind-site entry is conv.hip's 32 bytes, as U4 and ops.cu lay it out" {
    try t.expectEqual(@as(usize, 32), @sizeOf(engine.RewindSite));
    try t.expectEqual(@as(usize, 0), @offsetOf(engine.RewindSite, "state"));
    try t.expectEqual(@as(usize, 8), @offsetOf(engine.RewindSite, "hist"));
    try t.expectEqual(@as(usize, 16), @offsetOf(engine.RewindSite, "backup"));
    try t.expectEqual(@as(usize, 24), @offsetOf(engine.RewindSite, "c"));
    try t.expectEqual(@as(usize, 28), @offsetOf(engine.RewindSite, "pad"));
}

test "inkling2 hip state: addSlots, reset and drop keep their counts and touch only their slot" {
    var shape: Shape = undefined;
    try shape.init(config_test.tiny_mini);
    defer shape.deinit();
    Fake.reset(true);
    defer Fake.reset(false);
    var rt = Fake.runtime();
    const s = stream(&rt);
    var m = try engine.Model.init(t.allocator, &rt, s, &shape.w, 4096);
    const allocs_init = Fake.count(.alloc);
    try t.expectEqual(@as(usize, 1), m.n_slots);
    const conv0 = m.layout.at(0).conv_offset;
    const conv_bytes: usize = @intCast(m.layout.bytes - conv0);
    // a new slot uploads its site table, zeroes its conv states on the stream, then waits for the stream
    var at = Fake.calls.items.len;
    try m.addSlots(s, 3);
    try t.expectEqual(@as(usize, 3), m.n_slots);
    try t.expectEqual(allocs_init + 10, Fake.count(.alloc));
    for (1..3) |i| {
        var seen: [3]bool = @splat(false);
        for (Fake.calls.items[at..]) |c| switch (c) {
            .upload => |u| if (u.dst == m.slots[i].sites.base()) {
                try t.expectEqual(@as(usize, 30 * 4 * 32), u.n);
                seen[0] = true;
            },
            .fill => |f| if (f.dst == m.slots[i].cache.base() + conv0) {
                try t.expectEqual(Call{ .fill = .{ .dst = f.dst, .value = 0, .n = conv_bytes, .stream = stream_handle } }, c);
                seen[1] = true;
            },
            .sync => |h| seen[2] = seen[2] or h == stream_handle,
            else => {},
        };
        try t.expectEqualSlices(bool, &.{ true, true, true }, &seen);
    }
    try t.expectEqual(@as(usize, 0), m.slot); // addSlots puts the current slot back
    // a count the model already has allocates nothing; past 16 streams is refused before any allocation
    at = Fake.calls.items.len;
    try m.addSlots(s, 2);
    try t.expectEqual(at, Fake.calls.items.len);
    try t.expectError(error.Inkling2TooManyStreams, m.addSlots(s, 17));
    try t.expectEqual(at, Fake.calls.items.len);
    try t.expectEqual(@as(usize, 3), m.n_slots);
    try t.expectEqualStrings("inkling2_loop: the HIP engine holds at most 16 streams; lower --parallel", engine.explain(error.Inkling2TooManyStreams).?);
    // reset zeroes the current slot's conv states and nothing else
    m.slot = 2;
    const cache2 = Fake.bytes(m.slots[2].cache.base(), @intCast(m.layout.bytes));
    pattern(cache2, 7);
    at = Fake.calls.items.len;
    try m.reset(s);
    try t.expectEqual(@as(usize, 1), Fake.calls.items.len - at);
    try t.expectEqual(Call{ .fill = .{ .dst = m.slots[2].cache.base() + conv0, .value = 0, .n = conv_bytes, .stream = stream_handle } }, Fake.calls.items[at]);
    const want = try t.allocator.alloc(u8, cache2.len);
    defer t.allocator.free(want);
    pattern(want, 7);
    @memset(want[@intCast(conv0)..], 0);
    try t.expectEqualSlices(u8, want, cache2);
    // a snapshot is one allocation; drop waits for the stream, then frees it
    const saved = try m.save(s, 100);
    try t.expectEqual(allocs_init + 11, Fake.count(.alloc));
    try t.expectEqual(@as(usize, @intCast(m.snapshotBytes(100))), saved.buf.len);
    const frees = Fake.count(.free);
    at = Fake.calls.items.len;
    const buf = saved.buf.base();
    m.drop(s, saved);
    try t.expectEqual(Call{ .sync = stream_handle }, Fake.calls.items[at]);
    try t.expectEqual(Call{ .free = buf }, Fake.calls.items[at + 1]);
    try t.expectEqual(frees + 1, Fake.count(.free));
    // deinit frees every buffer the model holds: scratch and three slots of five
    m.deinit();
    try t.expectEqual(Fake.count(.alloc), Fake.count(.free));
}

test "inkling2 hip state: a slot's rewind sites name its own conv states, history and backup" {
    var shape: Shape = undefined;
    try shape.init(config_test.mini);
    defer shape.deinit();
    Fake.reset(true);
    defer Fake.reset(false);
    var rt = Fake.runtime();
    const s = stream(&rt);
    var m = try engine.Model.init(t.allocator, &rt, s, &shape.w, 64);
    defer m.deinit();
    try m.addSlots(s, 2);
    const kv: u64 = 8 * 128;
    const h: u64 = 2304;
    const widths = [4]u64{ kv, kv, h, h };
    for (0..2) |i| {
        const table = std.mem.bytesAsSlice(engine.RewindSite, @as([]align(8) u8, @alignCast(Fake.bytes(m.slots[i].sites.base(), 48 * 4 * 32))));
        for (0..48) |v| {
            var state = m.slots[i].cache.base() + m.layout.at(@intCast(v)).conv_offset;
            var hist: u64 = v * 16 * (2 * kv + 2 * h) * 4;
            for (0..4) |site| {
                const e = table[v * 4 + site];
                try t.expectEqual(state, e.state);
                try t.expectEqual(@as(i64, @intCast(hist)), e.hist);
                try t.expectEqual(@as(i64, @intCast(state - (m.slots[i].cache.base() + m.layout.at(0).conv_offset))), e.backup);
                try t.expectEqual(@as(i32, @intCast(widths[site])), e.c);
                try t.expectEqual(@as(i32, 0), e.pad);
                state += 3 * widths[site] * 4;
                hist += 16 * widths[site] * 4;
            }
        }
        // the backup offsets end at the backup's size, the history offsets at the history's
        const last = table[48 * 4 - 1];
        try t.expectEqual(@as(i64, @intCast(m.slots[i].backup.len - 3 * h * 4)), last.backup);
        try t.expectEqual(@as(i64, @intCast(m.slots[i].hist.len - 16 * h * 4)), last.hist);
    }
}

test "inkling2 hip state: snapshotBytes is the cache layout's conv bytes plus the kept rows, as on CUDA" {
    var shape: Shape = undefined;
    try shape.init(config_test.mini);
    defer shape.deinit();
    Fake.reset(false);
    defer Fake.reset(false);
    var rt = Fake.runtime();
    var m = try engine.Model.init(t.allocator, &rt, stream(&rt), &shape.w, 1_048_576);
    defer m.deinit();
    // the whole layout is what loop.zig's snapshot and the slot's cache allocation both count
    try t.expectEqual(@as(u64, 34_866_888_704), loop.snapshotBytes(&m.layout));
    try t.expectEqual(loop.snapshotBytes(&m.layout), m.slots[0].cache.len);
    // the compact snapshot keeps only what a forward can read again
    for ([_]u32{ 1, 1023, 1024, 4096, 1_048_576 }) |at| {
        try t.expectEqual(snapshot.bytes(&shape.w.c.text, &shape.w.p, &m.layout, at), m.snapshotBytes(at));
        try t.expectEqual(@as(u64, 3_833_856) + 40 * 2 * @as(u64, @min(at, 1023)) * 2048 + 8 * 2 * @as(u64, at) * 2048, m.snapshotBytes(at));
    }
}

test "inkling2 hip state: save and restore copy the walk's pieces on the stream, split at the ring wrap" {
    var shape: Shape = undefined;
    try shape.init(config_test.tiny_mini);
    defer shape.deinit();
    Fake.reset(false);
    defer Fake.reset(false);
    var rt = Fake.runtime();
    const s = stream(&rt);
    var m = try engine.Model.init(t.allocator, &rt, s, &shape.w, 8192);
    defer m.deinit();
    const at: u32 = 2176 + 50;
    const Pieces = struct {
        list: std.ArrayList(snapshot.Piece) = .empty,
        pub fn piece(x: *@This(), p: snapshot.Piece) !void {
            try x.list.append(t.allocator, p);
        }
    };
    var walked: Pieces = .{};
    defer walked.list.deinit(t.allocator);
    _ = try snapshot.walk(&shape.w.c.text, &shape.w.p, &m.layout, at, &walked);
    const cache = m.slots[0].cache.base();
    var mark = Fake.calls.items.len;
    const saved = try m.save(s, at);
    defer m.drop(s, saved);
    try t.expectEqual(Call{ .alloc = @intCast(m.snapshotBytes(at)) }, Fake.calls.items[mark]);
    const copies = Fake.calls.items[mark + 1 ..];
    try t.expectEqual(walked.list.items.len, copies.len);
    for (walked.list.items, copies) |p, c| try t.expectEqual(Call{ .copy = .{ .dst = saved.buf.base() + p.saved, .src = cache + p.slot, .n = @intCast(p.len), .stream = stream_handle } }, c);
    // the first visit slides: 77 rows to the ring's end, then 50 from its start
    try t.expectEqual(@as(usize, 77 * 256), copies[0].copy.n);
    try t.expectEqual(@as(usize, 50 * 256), copies[1].copy.n);
    try t.expectEqual(cache, copies[1].copy.src);
    // restore runs the same pieces the other way, into the current slot
    try m.addSlots(s, 2);
    m.slot = 1;
    mark = Fake.calls.items.len;
    try m.restore(s, saved);
    const back = Fake.calls.items[mark..];
    try t.expectEqual(walked.list.items.len, back.len);
    for (walked.list.items, back) |p, c| try t.expectEqual(Call{ .copy = .{ .dst = m.slots[1].cache.base() + p.slot, .src = saved.buf.base() + p.saved, .n = @intCast(p.len), .stream = stream_handle } }, c);
}

test "inkling2 hip state: a restored state equals the saved one byte for byte, in its slot and at another capacity" {
    var shape: Shape = undefined;
    try shape.init(config_test.tiny_mini);
    defer shape.deinit();
    Fake.reset(true);
    defer Fake.reset(false);
    var rt = Fake.runtime();
    const s = stream(&rt);
    var a = try engine.Model.init(t.allocator, &rt, s, &shape.w, 4096);
    defer a.deinit();
    var b = try engine.Model.init(t.allocator, &rt, s, &shape.w, 2300);
    defer b.deinit();
    const n: usize = @intCast(a.layout.bytes);
    const cache = Fake.bytes(a.slots[0].cache.base(), n);
    const original = try t.allocator.alloc(u8, n);
    defer t.allocator.free(original);
    const want = try t.allocator.alloc(u8, n);
    defer t.allocator.free(want);
    pattern(cache, 0x1151);
    @memcpy(original, cache);
    for ([_]u32{ 1, 127, 2176 + 50, 4096 }) |at| {
        const saved = try a.save(s, at);
        defer a.drop(s, saved);
        @memset(cache, 0xa5);
        try a.restore(s, saved);
        @memset(want, 0xa5);
        restoredReference(&shape.w.c.text, &shape.w.p, &a.layout, original, &a.layout, want, at);
        try t.expectEqualSlices(u8, want, cache);
        @memcpy(cache, original);
        // another capacity: 2,300 positions, a global ring of 2,304 and a sliding one of 2,176
        if (at > b.context) {
            try t.expectError(error.BadLoopSnapshot, b.restore(s, saved));
            continue;
        }
        const other = Fake.bytes(b.slots[0].cache.base(), @intCast(b.layout.bytes));
        pattern(other, 0x5b);
        const before = try t.allocator.dupe(u8, other);
        defer t.allocator.free(before);
        const want_b = try t.allocator.dupe(u8, before);
        defer t.allocator.free(want_b);
        try b.restore(s, saved);
        restoredReference(&shape.w.c.text, &shape.w.p, &a.layout, original, &b.layout, want_b, at);
        try t.expectEqualSlices(u8, want_b, other);
    }
}

test "inkling2 hip state: a snapshot of another model, past the context or too short is refused by name" {
    var mini: Shape = undefined;
    try mini.init(config_test.mini);
    defer mini.deinit();
    var tiny: Shape = undefined;
    try tiny.init(config_test.tiny_mini);
    defer tiny.deinit();
    Fake.reset(false);
    defer Fake.reset(false);
    var rt = Fake.runtime();
    const s = stream(&rt);
    var a = try engine.Model.init(t.allocator, &rt, s, &tiny.w, 4096);
    defer a.deinit();
    var b = try engine.Model.init(t.allocator, &rt, s, &mini.w, 4096);
    defer b.deinit();
    const saved = try a.save(s, 300);
    defer a.drop(s, saved);
    const mark = Fake.calls.items.len;
    try t.expectError(error.StateOfAnotherModel, b.restore(s, saved));
    try t.expectError(error.NotAtMark, a.save(s, 0));
    try t.expectError(error.NotAtMark, a.save(s, 4097));
    const short = saved.buf.len;
    saved.buf.len = @intCast(a.snapshotBytes(300) - 1);
    try t.expectError(error.BadLoopSnapshot, a.restore(s, saved));
    saved.buf.len = short;
    saved.at = 4097;
    try t.expectError(error.BadLoopSnapshot, a.restore(s, saved));
    saved.at = 300;
    try t.expectEqual(mark, Fake.calls.items.len); // nothing reached the runtime
    try t.expectEqualStrings("inkling2_loop: a saved prompt state belongs to another model and was not restored", engine.explain(error.StateOfAnotherModel).?);
    try t.expectEqualStrings("inkling2_loop: a saved prompt state does not fit this stream's context or size and was not restored", engine.explain(error.BadLoopSnapshot).?);
    try t.expectEqualStrings("inkling2_loop: a prompt state is saved only at a position from 1 to the stream's context", engine.explain(error.NotAtMark).?);
}

test "inkling2 hip state: a context past text_config.model_max_length, or none, is refused before any allocation" {
    for ([_][]const u8{ config_test.mini, config_test.tiny_mini }) |json| {
        var shape: Shape = undefined;
        try shape.init(json);
        defer shape.deinit();
        try t.expectEqual(@as(u32, 1_048_576), shape.w.c.text.max_context);
        for ([_]usize{ 0, 1_048_577, 1 << 33 }) |context| {
            Fake.reset(false);
            defer Fake.reset(false);
            var rt = Fake.runtime();
            try t.expectError(error.Inkling2ContextOutOfRange, engine.Model.init(t.allocator, &rt, stream(&rt), &shape.w, context));
            try t.expectEqual(@as(usize, 0), Fake.calls.items.len);
        }
        Fake.reset(false);
        defer Fake.reset(false);
        var rt = Fake.runtime();
        var m = try engine.Model.init(t.allocator, &rt, stream(&rt), &shape.w, 1_048_576);
        m.deinit();
    }
    try t.expectEqualStrings("inkling2_loop: --context must be at least 1 and at most config.json's text_config.model_max_length; serve with a --context in that range", engine.explain(error.Inkling2ContextOutOfRange).?);
}

test "inkling2 hip state: configs the state cannot follow are refused by name before any allocation" {
    const gate = try std.mem.replaceOwned(u8, t.allocator, config_test.mini, "\"gate_rank\": 64", "\"gate_rank\": 32");
    defer t.allocator.free(gate);
    try t.expect(!std.mem.eql(u8, gate, config_test.mini));
    const kv = try std.mem.replaceOwned(u8, t.allocator, config_test.tiny_mini, "\"num_key_value_heads\": 2", "\"num_key_value_heads\": 4");
    defer t.allocator.free(kv);
    try t.expect(!std.mem.eql(u8, kv, config_test.tiny_mini));
    const cases = [_]struct { json: []const u8, err: anyerror, says: []const u8 }{
        .{ .json = config_test.real, .err = error.Inkling2LoopRequired, .says = "inkling2_loop: the HIP engine serves looped checkpoints only (text_config.loop_config); this config has no loop" },
        .{ .json = gate, .err = error.UnsupportedLoopGateRank, .says = "inkling2_loop: the loop's gates have rank 64 (loop_config.gate_rank); this config names another" },
        .{ .json = kv, .err = error.UnsupportedInkling2KvWidths, .says = "inkling2_loop: every visit's k and v convolutions take the sliding layers' key/value width; this config's global layers have another" },
    };
    for (cases) |case| {
        var shape: Shape = undefined;
        try shape.init(case.json);
        defer shape.deinit();
        Fake.reset(false);
        defer Fake.reset(false);
        var rt = Fake.runtime();
        try t.expectError(case.err, engine.Model.init(t.allocator, &rt, stream(&rt), &shape.w, 4096));
        try t.expectEqual(@as(usize, 0), Fake.calls.items.len);
        try t.expectEqualStrings(case.says, engine.explain(case.err).?);
    }
    try t.expectEqual(@as(?[]const u8, null), engine.explain(error.OutOfMemory));
}

test "inkling2 hip state: a failed allocation frees what init already holds" {
    var shape: Shape = undefined;
    try shape.init(config_test.tiny_mini);
    defer shape.deinit();
    for ([_]usize{ 0, 47, 48, 52 }) |fail| {
        Fake.reset(false);
        defer Fake.reset(false);
        Fake.fail_alloc = fail;
        var rt = Fake.runtime();
        try t.expectError(error.HipFailed, engine.Model.init(t.allocator, &rt, stream(&rt), &shape.w, 4096));
        try t.expectEqual(Fake.count(.alloc), Fake.count(.free));
    }
}

test "inkling2 hip state: a save whose copy fails waits for the stream, then frees its buffer" {
    var shape: Shape = undefined;
    try shape.init(config_test.tiny_mini);
    defer shape.deinit();
    Fake.reset(false);
    defer Fake.reset(false);
    var rt = Fake.runtime();
    const s = stream(&rt);
    var m = try engine.Model.init(t.allocator, &rt, s, &shape.w, 4096);
    try t.expectEqual(@as(usize, 0), Fake.count(.copy)); // init uploads and fills, it copies nothing
    Fake.fail_copy = 5;
    const mark = Fake.calls.items.len;
    try t.expectError(error.HipFailed, m.save(s, 300));
    const tail = Fake.calls.items[mark..];
    try t.expectEqual(@as(usize, 1 + 5 + 2), tail.len);
    try t.expectEqual(Call{ .alloc = @intCast(m.snapshotBytes(300)) }, tail[0]);
    for (tail[1..6]) |c| try t.expect(c == .copy);
    try t.expectEqual(Call{ .sync = stream_handle }, tail[6]);
    try t.expectEqual(Call{ .free = tail[1].copy.dst }, tail[7]);
    m.deinit();
    try t.expectEqual(Fake.count(.alloc), Fake.count(.free));
}
