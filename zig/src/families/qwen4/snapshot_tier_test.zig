//! The opt-in INT8 resting tier: exact default bytes, codec-exact restores, FP32 sources and fail-closed rests.
const std = @import("std");
const cfg = @import("config.zig");
const q8 = @import("gdn_state_int8.zig");
const snapshot = @import("snapshot.zig");
const t = std.testing;
const a = t.allocator;
/// A queued-copy recorder over owned memory, with the host read and write the INT8 tier needs.
const Host = struct {
    pub const Buffer = []align(16) u8;
    live: usize = 0,
    allocs: usize = 0,
    copies: usize = 0,
    reads: usize = 0,
    writes: usize = 0,
    fail_read: bool = false,
    pub fn allocationBytes(n: usize) !u64 {
        return n;
    }
    pub fn allocate(b: *Host, n: usize) !Buffer {
        const out = try a.alignedAlloc(u8, .@"16", n);
        b.live += 1;
        b.allocs += 1;
        @memset(out, 0xcc);
        return out;
    }
    pub fn release(b: *Host, buffer: Buffer) void {
        a.free(buffer);
        b.live -= 1;
    }
    pub fn zero(_: *Host, buffer: Buffer, offset: usize, n: usize) !void {
        @memset(buffer[offset..][0..n], 0);
    }
    pub fn copy(b: *Host, to: Buffer, to_offset: usize, from: Buffer, from_offset: usize, n: usize) !void {
        b.copies += 1;
        @memcpy(to[to_offset..][0..n], from[from_offset..][0..n]);
    }
    pub fn read(b: *Host, from: Buffer, offset: usize, out: []u8) !void {
        if (b.fail_read) return error.PlantedRead;
        b.reads += 1;
        @memcpy(out, from[offset..][0..out.len]);
    }
    pub fn write(b: *Host, to: Buffer, offset: usize, bytes: []const u8) !void {
        b.writes += 1;
        @memcpy(to[offset..][0..bytes.len], bytes);
    }
    pub fn drain(_: *Host) !void {}
};
const State = @import("state.zig").State(Host);
const Snap = snapshot.Snapshot(Host);
const Snap8 = snapshot.Tiered(Host, .int8);
const Fixture = struct {
    c: cfg.Config,
    b: Host = .{},
    fn open() !Fixture {
        var p: cfg.Problem = .{};
        return .{ .c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p) };
    }
};
/// A ready state of three tokens: patterned frame and KV bytes, and seeded f32 recurrent states.
fn ready(f: *Fixture, capacity: usize, seed: u64) !State {
    var s = try State.open(a, &f.b, &f.c, capacity, 4, std.math.maxInt(u64));
    errdefer s.close() catch unreachable;
    try s.reset();
    try s.begin(3);
    for (0..s.rows) |row| {
        const view = try s.row(row, .{ .bytes = s.layout.state_bytes });
        @memset(view.buffer[view.offset..][0..view.len], @intCast(17 + row));
    }
    for (0..s.layers()) |layer| try s.captured(layer);
    try s.advanced(&.{ 1, 2, 3 });
    try s.keep(3);
    @memset(s.buffer[0..s.layout.kv_bytes], 0x5a);
    var rng = std.Random.DefaultPrng.init(seed);
    for (s.layout.layers[0..s.layout.count]) |layer| {
        if (layer.recurrent.bytes == 0) continue;
        for (recurrent(&s, layer.recurrent)) |*x| x.* = (rng.random().float(f32) * 2 - 1) * 3;
    }
    return s;
}
fn recurrent(s: *State, range: @import("state_layout.zig").Range) []align(1) f32 {
    return std.mem.bytesAsSlice(f32, s.buffer[s.layout.kv_bytes + range.offset ..][0..range.bytes]);
}
fn shape(c: *const cfg.Config) q8.Shape {
    return .{ .heads = @intCast(c.value_heads), .value_dim = @intCast(c.value_dim), .key_dim = @intCast(c.key_dim) };
}
test "Qwen4 GDN state tier: the default exact tier keeps every byte, charge and copy of the FP32 snapshot" {
    var f = try Fixture.open();
    defer f.c.deinit();
    var s = try ready(&f, 32, 1);
    defer s.close() catch unreachable;
    var dest = try State.open(a, &f.b, &f.c, 64, 4, std.math.maxInt(u64));
    defer dest.close() catch unreachable;
    try t.expectEqual(try Snap.deviceBytes(&s), try Snap.ownBytes(&s));
    var snap = try Snap.open(a, &s, @splat(1), std.math.maxInt(u64));
    defer snap.close() catch unreachable;
    try t.expectEqual(snapshot.Tier.exact, Snap.snap_tier);
    try t.expectEqual(@as(usize, 0), @sizeOf(@FieldType(Snap, "rest")) + @sizeOf(@FieldType(Snap, "rested")));
    const copies = f.b.copies;
    try snap.capture(&s, @splat(1));
    try t.expectEqual(@as(usize, 1 + 4), f.b.copies - copies);
    try snap.settle(&s, @splat(1));
    try snap.restore(&dest, @splat(1));
    try t.expectEqual(@as(usize, 0), f.b.reads + f.b.writes);
    const frame = s.buffer[s.layout.kv_bytes..][0..s.layout.state_bytes];
    try t.expectEqualSlices(u8, frame, dest.buffer[dest.layout.kv_bytes..][0..dest.layout.state_bytes]);
}
test "Qwen4 GDN state tier: INT8 rests recurrent states on the host; the rest is bit-exact and the source stays FP32" {
    var f = try Fixture.open();
    defer f.c.deinit();
    var s = try ready(&f, 32, 2);
    defer s.close() catch unreachable;
    var dest = try State.open(a, &f.b, &f.c, 64, 4, std.math.maxInt(u64));
    defer dest.close() catch unreachable;
    try dest.reset();
    const exact_bytes = try Snap.deviceBytes(&s);
    try t.expect(s.layout.recurrentBytes() > 0);
    try t.expect(try Snap8.charge(&s) < try Snap.charge(&s));
    const source = try a.dupe(u8, s.buffer);
    defer a.free(source);
    try t.expectError(error.Qwen4SnapshotBudget, Snap8.open(a, &s, @splat(3), try Snap8.charge(&s) - 1));
    var snap = try Snap8.open(a, &s, @splat(3), try Snap8.charge(&s));
    defer snap.close() catch unreachable;
    try t.expectEqual(exact_bytes - s.layout.recurrentBytes(), snap.bytes);
    try t.expectEqual(try Snap8.restBytes(&s), snap.rest.len);
    try snap.capture(&s, @splat(3));
    try t.expectError(error.Qwen4SnapshotPhase, snap.admitRestore(&dest, @splat(3)));
    try snap.settle(&s, @splat(3));
    try t.expectEqualSlices(u8, source, s.buffer);
    try snap.restore(&dest, @splat(3));
    try t.expectEqualSlices(u32, s.history(), dest.history());
    const keys = 3 * f.c.kv_heads * f.c.head_dim * 2;
    try t.expectEqualSlices(u8, s.buffer[0..keys], dest.buffer[0..keys]);
    const sh = shape(&f.c);
    const frame_bytes = try sh.frameBytes();
    const want = try a.alloc(f32, try sh.elements());
    defer a.free(want);
    const encoded = try a.alloc(u8, frame_bytes);
    defer a.free(encoded);
    var at: usize = 0;
    var seen: usize = 0;
    for (s.layout.layers[0..s.layout.count], dest.layout.layers[0..dest.layout.count]) |l, d| {
        if (l.recurrent.bytes == 0) continue;
        const src = try a.alloc(f32, want.len);
        defer a.free(src);
        for (src, recurrent(&s, l.recurrent)) |*x, y| x.* = y;
        try q8.encode(sh, src, encoded);
        try t.expectEqualSlices(u8, encoded, snap.rest[at..][0..frame_bytes]);
        try q8.decode(encoded, sh, want);
        for (want, recurrent(&dest, d.recurrent)) |w, got| try t.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(got)));
        at += frame_bytes;
        seen += 1;
    }
    try t.expect(seen > 0);
    // every frame byte outside the recurrent ranges is restored exactly
    var mask = try a.alloc(bool, s.layout.state_bytes);
    defer a.free(mask);
    @memset(mask, true);
    for (s.layout.layers[0..s.layout.count]) |l| @memset(mask[l.recurrent.offset..][0..l.recurrent.bytes], false);
    for (mask, 0..) |keep, i| if (keep) try t.expectEqual(s.buffer[s.layout.kv_bytes + i], dest.buffer[dest.layout.kv_bytes + i]);
}
test "Qwen4 GDN state tier: NaN states, failed reads and corrupted rests fail closed before any destination write" {
    var f = try Fixture.open();
    defer f.c.deinit();
    var s = try ready(&f, 32, 3);
    defer s.close() catch unreachable;
    var dest = try State.open(a, &f.b, &f.c, 32, 4, std.math.maxInt(u64));
    defer dest.close() catch unreachable;
    try dest.reset();
    var snap = try Snap8.open(a, &s, @splat(4), std.math.maxInt(u64));
    defer snap.close() catch unreachable;
    const l = for (s.layout.layers[0..s.layout.count]) |l| {
        if (l.recurrent.bytes != 0) break l;
    } else unreachable;
    const saved = recurrent(&s, l.recurrent)[5];
    recurrent(&s, l.recurrent)[5] = std.math.nan(f32);
    try snap.capture(&s, @splat(4));
    try t.expectError(error.NonFinite, snap.settle(&s, @splat(4)));
    try t.expectError(error.Qwen4SnapshotPhase, snap.admitRestore(&dest, @splat(4)));
    recurrent(&s, l.recurrent)[5] = saved;
    f.b.fail_read = true;
    try t.expectError(error.PlantedRead, snap.settle(&s, @splat(4)));
    f.b.fail_read = false;
    try t.expectError(error.Qwen4SnapshotPhase, snap.admitRestore(&dest, @splat(4)));
    try snap.settle(&s, @splat(4));
    try snap.admitRestore(&dest, @splat(4));
    snap.rest[q8.header_bytes + 1] ^= 1;
    const copies = f.b.copies;
    const writes = f.b.writes;
    try t.expectError(error.BadChecksum, snap.restore(&dest, @splat(4)));
    try t.expectEqual(copies, f.b.copies);
    try t.expectEqual(writes, f.b.writes);
    try t.expectEqual(@as(usize, 0), dest.pos);
    snap.rest[q8.header_bytes + 1] ^= 1;
    try s.begin(1);
    try t.expectError(error.Qwen4SnapshotPhase, snap.settle(&s, @splat(4)));
}
test "Qwen4 GDN state tier: a backend without host reads and writes cannot open an INT8 rest" {
    const NoHost = struct {
        pub const Buffer = []align(16) u8;
    };
    try t.expect(!snapshot.Snapshot(NoHost).tier_supported);
    try t.expect(Snap.tier_supported);
    try t.expect(snapshot.Snapshot(@import("engine_test.zig").B).tier_supported);
}
test "Qwen4 GDN state tier: the shared prompt cache keeps and restores an INT8 rest through the actual native owner" {
    const Api = @import("core").api;
    const L = @import("core").lanes;
    const support = @import("lanes_adapter_test.zig");
    const Hooks = @import("lane_snapshots.zig").Hooks(support.A, Api.prompt_cache);
    var f = try support.Fixture.open();
    defer f.close();
    const backend = f.adapter.backend();
    var s = try L.Stream.init(a, .{ .id = "source", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 8 });
    defer s.deinit(a);
    try backend.prefill(&s);
    var hooks: Hooks = .{ .adapter = f.adapter };
    defer hooks.reclaimDrained();
    const family = hooks.snapshots();
    const plain = family.vtable.bytes(family.ptr, 6);
    f.adapter.snap_tier = .int8;
    defer f.adapter.snap_tier = .exact;
    try t.expect(family.vtable.bytes(family.ptr, 6) < plain);
    const slot = (try f.adapter.find(&s)).slot.?;
    const st = &slot.state;
    var rng = std.Random.DefaultPrng.init(9);
    var gdn: ?@import("state_layout.zig").Range = null;
    for (st.layout.layers[0..st.layout.count]) |l| if (l.recurrent.bytes != 0) {
        gdn = gdn orelse l.recurrent;
        const xs = std.mem.bytesAsSlice(f32, st.buffer[st.layout.kv_bytes + l.recurrent.offset ..][0..l.recurrent.bytes]);
        for (xs) |*x| x.* = rng.random().float(f32) - 0.5;
    };
    const range = gdn.?;
    const live = std.mem.bytesAsSlice(f32, st.buffer[st.layout.kv_bytes + range.offset ..][0..range.bytes]);
    const held = f.b.held;
    live[3] = std.math.inf(f32);
    try t.expectError(error.NonFinite, family.vtable.save(family.ptr, &s, 6));
    try t.expect(f.e.healthy());
    try t.expect(hooks.retained == null and hooks.retained8 == null);
    try t.expectEqual(held, f.b.held);
    live[3] = 0.25;
    const source = try a.dupe(u8, st.buffer);
    defer a.free(source);
    const saved = try family.vtable.save(family.ptr, &s, 6);
    defer family.vtable.drop(family.ptr, saved);
    try t.expectEqualSlices(u8, source, st.buffer);
    const snap: *support.A.Snap8 = @ptrCast(@alignCast(saved));
    try t.expect(snap.rested and snap.last_valid);
    const sh = shape(st.c);
    const want = try a.alloc(f32, try sh.elements());
    defer a.free(want);
    try q8.decode(snap.rest[0..try sh.frameBytes()], sh, want);
    backend.release(&s);
    var s2 = try L.Stream.init(a, .{ .id = "turn2", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 2, .reuse = .{ .saved = saved, .at = 6 } });
    defer s2.deinit(a);
    try backend.prefill(&s2);
    try t.expect(!s2.reuse_failed);
    try t.expectEqual(@as(u32, 6), s2.cached);
    const back = (try f.adapter.find(&s2)).slot.?;
    const got = std.mem.bytesAsSlice(f32, back.state.buffer[back.state.layout.kv_bytes + range.offset ..][0..range.bytes]);
    for (want, got) |w, g| try t.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    backend.release(&s2);
    snap.rest[q8.header_bytes] ^= 0x10;
    var s3 = try L.Stream.init(a, .{ .id = "corrupt", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 2, .reuse = .{ .saved = saved, .at = 6 } });
    defer s3.deinit(a);
    try backend.prefill(&s3);
    try t.expect(s3.reuse_failed);
    try t.expectEqual(@as(?anyerror, error.BadChecksum), s3.reuse_error);
    try t.expect(f.e.healthy());
    backend.release(&s3);
    snap.rest[q8.header_bytes] ^= 0x10;
}
/// The base FP32 owner's fields, copied from snapshot.zig before the INT8 tier: the exact tier's size oracle.
fn BaseOwner(comptime Buffer: type) type {
    return struct {
        a: std.mem.Allocator,
        backend: *anyopaque,
        c: *const cfg.Config,
        key: [32]u8,
        buffer: Buffer,
        tokens: []u32,
        at: usize,
        bytes: usize,
        payload_bytes: usize,
        charged: u64,
        ready: bool = false,
        last_valid: bool = false,
        retained_next: ?*@This() = null,
    };
}
/// The base charge, derived independently of snapshot.zig: device bytes, then the base owner and its tokens.
fn baseCharge(comptime B: type, s: anytype) !u64 {
    const device = (try s.layout.savedBytes(s.c, s.pos)) - s.layout.history_bytes + s.c.vocab * 2;
    return try B.allocationBytes(device) + @sizeOf(BaseOwner(B.Buffer)) + s.pos * 4;
}
test "Qwen4 GDN state tier: the exact owner keeps the base size, charge and open boundary at every position" {
    try t.expectEqual(@sizeOf(BaseOwner(Host.Buffer)), @sizeOf(Snap));
    try t.expectEqual(@alignOf(BaseOwner(Host.Buffer)), @alignOf(Snap));
    const Support = @import("lanes_adapter_test.zig").A;
    try t.expectEqual(@sizeOf(BaseOwner(@FieldType(Support.Snap, "buffer"))), @sizeOf(Support.Snap));
    // the INT8 owner is larger and charges its own size, never the exact owner's
    try t.expect(@sizeOf(Snap8) > @sizeOf(Snap));
    var f = try Fixture.open();
    defer f.c.deinit();
    for ([_]usize{ 8, 32, 64 }) |capacity| {
        var s = try ready(&f, capacity, 5);
        defer s.close() catch unreachable;
        const base = try baseCharge(Host, &s);
        try t.expectEqual(base, try Snap.charge(&s));
        try t.expectError(error.Qwen4SnapshotBudget, Snap.open(a, &s, @splat(6), base - 1));
        var snap = try Snap.open(a, &s, @splat(6), base);
        defer snap.close() catch unreachable;
        try t.expectEqual(base, snap.charged);
        const rest = try Snap8.restBytes(&s) + @sizeOf(Snap8) + s.pos * 4;
        try t.expectEqual(try Host.allocationBytes(try Snap8.ownBytes(&s)) + rest, try Snap8.charge(&s));
    }
}
test "Qwen4 GDN state tier: the shared store admits an exact entry at exactly the base charge and refuses one byte less" {
    const Api = @import("core").api;
    const L = @import("core").lanes;
    const support = @import("lanes_adapter_test.zig");
    const Hooks = @import("lane_snapshots.zig").Hooks(support.A, Api.prompt_cache);
    const SB = @typeInfo(@FieldType(support.A.Snap, "backend")).pointer.child;
    var f = try support.Fixture.open();
    defer f.close();
    const backend = f.adapter.backend();
    var s = try L.Stream.init(a, .{ .id = "oracle", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 8 });
    defer s.deinit(a);
    try backend.prefill(&s);
    var hooks: Hooks = .{ .adapter = f.adapter };
    defer hooks.reclaimDrained();
    const family = hooks.snapshots();
    var state = f.e.slots[0].state;
    state.pos = 6;
    const base = try baseCharge(SB, &state);
    try t.expectEqual(base, family.vtable.bytes(family.ptr, 6));
    for ([_]u64{ base - 1, base }) |budget| {
        var store = Api.prompt_cache.Store.init(a, family, .{ .min_prompt = 1, .min_gap = 1, .chunk = 1 }, budget);
        defer store.deinit();
        try t.expectEqual(budget == base, store.keep(s.prompt(), 6, &s, &.{}, &.{}));
        try t.expectEqual(@as(usize, @intFromBool(budget == base)), store.entries.items.len);
        if (budget == base) try t.expectEqual(base, @as(*support.A.Snap, @ptrCast(@alignCast(store.entries.items[0].saved))).charged);
    }
    backend.release(&s);
}
