//! Adapter identity in cache keys over 16 adapters and the base, and the registry's checked admission.
const std = @import("std");
const rl = @import("runtime_lora.zig");
const reg = @import("runtime_lora_registry.zig");
const fx = @import("runtime_lora_unmerged_test.zig");
const salt_key = @import("cache_salt_key.zig");
const t = std.testing;

/// A request's key as the server forms it (chat.zig): the prompt itself when the mixed salt is 0, else salted by it.
fn cacheKey(a: std.mem.Allocator, base: []const u32, salt: u64, id: rl.CacheIdentity) salt_key.Error![]const u32 {
    const mixed = rl.cache.requestSalt(salt, id);
    return if (mixed == 0) base else salt_key.salted(a, base, mixed);
}
const gpa = t.allocator;

pub const adapters = 16;
const n = 4;
const k = 6;

/// Adapters 14 and 15 repeat 0 and 1 byte for byte (config, factors, alpha), so only their IDs tell them apart.
fn seedOf(i: usize) usize {
    return if (i >= 14) i - 14 else i;
}

fn factors(i: usize, a: *[2 * k]f32, b: *[n * 2]f32) void {
    const seed = seedOf(i);
    for (a, 0..) |*v, j| v.* = @floatFromInt(@as(i32, @intCast((seed * 7 + j * 3) % 9)) - 4);
    for (b, 0..) |*v, j| v.* = @floatFromInt(@as(i32, @intCast((seed * 5 + j) % 7)) - 3);
}

/// A registry over base 9 holding `adapters` adapters named adapter-00 to adapter-15.
pub fn fill(r: *reg.Registry, ids: *[adapters + 1]rl.CacheIdentity) !void {
    ids[0] = .none;
    for (0..adapters) |i| {
        var a: [2 * k]f32 = undefined;
        var b: [n * 2]f32 = undefined;
        factors(i, &a, &b);
        var name: [16]u8 = undefined;
        const id = try std.fmt.bufPrint(&name, "adapter-{d:0>2}", .{i});
        var tag: [16]u8 = undefined;
        var p = try fx.adapter(9, try std.fmt.bufPrint(&tag, "config-{d}", .{seedOf(i)}), &a, &b, n, k, 2, @floatFromInt(1 + seedOf(i) % 4));
        ids[i + 1] = r.add(id, p) catch |err| {
            p.deinit();
            return err;
        };
    }
}

/// The 20-token prompt every identity keys, and a longer turn that extends it.
pub const prompt = [_]u32{ 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120 };
pub const longer = prompt ++ [_]u32{ 7, 8, 9 };

test "runtime lora cache: 16 adapters and the base key one prompt 17 ways with no shared prefix, under any salt" {
    var r = reg.Registry.init(gpa, .fromDigest(@splat(9)));
    defer r.deinit();
    var ids: [adapters + 1]rl.CacheIdentity = undefined;
    try fill(&r, &ids);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const salts = [_]u64{ 0, 0x5a17, 1 };
    var keys: [salts.len * ids.len][]const u32 = undefined;
    for (salts, 0..) |salt, si| for (ids, 0..) |id, i| {
        const key = try cacheKey(a, &prompt, salt, id);
        const turn = try cacheKey(a, &longer, salt, id);
        try t.expectEqualSlices(u32, key, turn[0..prompt.len]);
        try t.expectEqualSlices(u32, key, try cacheKey(a, &prompt, salt, id));
        try t.expectEqual(prompt.len, key.len);
        keys[si * ids.len + i] = key;
    };
    for (keys, 0..) |x, i| for (keys[i + 1 ..]) |y| {
        try t.expect(x[0] != y[0]);
        try t.expect(!std.mem.eql(u32, x, y));
    };
    const none = try cacheKey(t.failing_allocator, &prompt, 0, .none);
    try t.expectEqual(@intFromPtr(&prompt), @intFromPtr(none.ptr));
    try t.expectEqual(prompt.len, none.len);
    for (keys[1..ids.len]) |key| try t.expectEqualSlices(u32, prompt[4..], key[4..]);
}

test "runtime lora cache: identity binds ID, manifest, overlays, rank and scale; none never moves a salt" {
    const m1: [32]u8 = @splat(1);
    const m2: [32]u8 = @splat(2);
    const o1: [32]u8 = @splat(3);
    const one = rl.CacheIdentity.of("a", m1, o1, 8, 2);
    try t.expect(one.eql(rl.CacheIdentity.of("a", m1, o1, 8, 2)));
    for ([_]rl.CacheIdentity{
        .of("b", m1, o1, 8, 2),     .of("a", m2, o1, 8, 2),   .of("a", m1, m2, 8, 2),
        .of("a", m1, o1, 4, 2),     .of("a", m1, o1, 8, 2.5), .of("a", m1, o1, 8, -2),
        .of("a\x00", m1, o1, 8, 2), .none,
    }) |other| {
        try t.expect(!one.eql(other));
        try t.expect(!other.eql(one));
    }
    try t.expect(rl.CacheIdentity.eql(.none, .none));
    for ([_]u64{ 0, 1, 0x5a17, std.math.maxInt(u64) }) |salt| {
        try t.expectEqual(salt, rl.cache.requestSalt(salt, .none));
        try t.expect(rl.cache.requestSalt(salt, one) != 0);
        try t.expect(rl.cache.requestSalt(salt, one) != salt);
    }
    try t.expect(rl.cache.requestSalt(0, one) != rl.cache.requestSalt(1, one));
    const image = [_]u32{ 0x8000_0001, 2, 3 };
    try t.expectError(error.UnsupportedCacheSaltPrefix, cacheKey(gpa, &image, 0, one));
    try t.expectEqual(@intFromPtr(&image), @intFromPtr((try cacheKey(gpa, &image, 0, .none)).ptr));
}

test "runtime lora cache: the same adapter bytes give one identity in any registry, another ID or base another" {
    var first = reg.Registry.init(gpa, .fromDigest(@splat(9)));
    defer first.deinit();
    var second = reg.Registry.init(gpa, .fromDigest(@splat(9)));
    defer second.deinit();
    var ids: [adapters + 1]rl.CacheIdentity = undefined;
    var again: [adapters + 1]rl.CacheIdentity = undefined;
    try fill(&first, &ids);
    try fill(&second, &again);
    for (ids, again) |x, y| try t.expect(x.eql(y));
    try t.expect(!ids[15].eql(ids[1]));
    try t.expect(!ids[16].eql(ids[2]));
    try t.expectEqualSlices(u8, &first.get("adapter-14").?.prepared.cache_key.digest, &first.get("adapter-00").?.prepared.cache_key.digest);
    try t.expect((try first.identity("adapter-07")).eql(ids[8]));
    try t.expect((try first.identity(null)).eql(.none));
    try t.expectError(error.UnknownAdapterId, first.identity("adapter-16"));
}

test "runtime lora registry: planted IDs, bases, shapes and capacity are refused and leave the caller its adapter" {
    var r = reg.Registry.init(gpa, .fromDigest(@splat(9)));
    defer r.deinit();
    const half = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const wide = half ++ half;
    const a = wide[0 .. 2 * k];
    const b = [_]f32{ 1, 0, 0, 1, 1, 1, 2, 2 };
    const Case = struct { id: []const u8, base: u8 = 9, n: usize = n, k: usize = k, err: reg.Error };
    for ([_]Case{
        .{ .id = "", .err = error.InvalidAdapterId },
        .{ .id = "a/b", .err = error.InvalidAdapterId },
        .{ .id = "x" ++ "0123456789abcdef" ++ "0123456789abcdef" ++ "0123456789abcdef" ++ "0123456789abcdef", .err = error.InvalidAdapterId },
        .{ .id = "none", .err = error.ReservedAdapterId },
        .{ .id = "NONE", .err = error.ReservedAdapterId },
        .{ .id = "other-base", .base = 8, .err = error.BaseMismatch },
        .{ .id = "rank-past-n", .n = 1, .k = 12, .err = error.InvalidRank },
    }) |c| {
        var p = try fx.adapter(c.base, c.id, wide[0 .. 2 * c.k], b[0 .. c.n * 2], c.n, c.k, 2, 4);
        errdefer std.debug.print("{s}\n", .{c.id});
        _ = r.add(c.id, p) catch |err| {
            p.deinit();
            try t.expectEqual(c.err, err);
            continue;
        };
        return error.TestUnexpectedResult;
    }
    try t.expectEqual(@as(usize, 0), r.entries.items.len);
    var name: [16]u8 = undefined;
    for (0..reg.max_adapters + 1) |i| {
        const id = try std.fmt.bufPrint(&name, "slot-{d}", .{i});
        var p = try fx.adapter(9, id, a, &b, n, k, 2, 4);
        if (r.add(id, p)) |_| {} else |err| {
            p.deinit();
            try t.expectEqual(reg.max_adapters, i);
            try t.expectEqual(@as(reg.Error, error.RegistryFull), err);
        }
    }
    try t.expectEqual(@as(usize, reg.max_adapters), r.entries.items.len);
    var p = try fx.adapter(9, "again", a, &b, n, k, 2, 4);
    _ = r.add("slot-3", p) catch |err| {
        p.deinit();
        try t.expectEqual(@as(reg.Error, error.DuplicateAdapterId), err);
        return;
    };
    return error.TestUnexpectedResult;
}

test "runtime lora registry: a served adapter applies its own unmerged delta, and none other" {
    var r = reg.Registry.init(gpa, .fromDigest(@splat(9)));
    defer r.deinit();
    var ids: [adapters + 1]rl.CacheIdentity = undefined;
    try fill(&r, &ids);
    const x = [_]f32{ 1, -1, 2, 0.5, -2, 3 };
    var mine: [n]f32 = @splat(0.25);
    var work: [2 + n]f32 = undefined;
    try r.apply("adapter-03", fx.module, &x, k, &mine, n, 1, &work);
    var direct: [n]f32 = @splat(0.25);
    try @import("runtime_lora_unmerged.zig").applyF32(r.get("adapter-03").?.prepared.find(fx.module).?, &x, k, &direct, n, 1, &work);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&direct), std.mem.sliceAsBytes(&mine));
    var other: [n]f32 = @splat(0.25);
    try r.apply("adapter-04", fx.module, &x, k, &other, n, 1, &work);
    try t.expect(!std.mem.eql(f32, &mine, &other));
    try t.expectError(error.UnknownAdapterId, r.apply("adapter-99", fx.module, &x, k, &mine, n, 1, &work));
    try t.expectError(error.MissingOverlay, r.apply("adapter-03", "model.layers.0.self_attn.v_proj", &x, k, &mine, n, 1, &work));
}

const pc = @import("prompt_cache.zig");
const fake = @import("rows_fake.zig");
const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1, .lookahead = 1 };

/// The exact salt the lane host scopes the store by for a request under `id` (engine_request.cacheSalt).
fn scope(s: *pc.Store, id: rl.CacheIdentity) void {
    const salt = rl.cache.requestSalt(0, id);
    s.salt = if (salt == 0) null else salt;
}

/// Begins the longer turn under `id` in `s`: the restored depth, after checking the restored state is the key's own.
fn restored(s: *pc.Store, f: *fake.Fake, a: std.mem.Allocator, id: rl.CacheIdentity) !u32 {
    const key = try cacheKey(a, &longer, 0, id);
    scope(s, id);
    f.prompt = key;
    const plan = try s.begin(a, key, longer.len - 1, &.{}, &.{}, null, &.{});
    defer a.free(plan.marks);
    try t.expectEqual(fake.fresh(key), f.pass(s, plan));
    return plan.from;
}

test "runtime lora cache: a prompt store restores each of 17 identities' prefix to itself alone, never across" {
    var r = reg.Registry.init(gpa, .fromDigest(@splat(9)));
    defer r.deinit();
    var ids: [adapters + 1]rl.CacheIdentity = undefined;
    try fill(&r, &ids);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: fake.Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 30);
    defer s.deinit();
    for (ids, 0..) |id, i| {
        const key = try cacheKey(a, &prompt, 0, id);
        scope(&s, id);
        f.prompt = key;
        f.at = @intCast(2 + i);
        try t.expect(s.keep(key, f.at, null, &.{}, &.{}));
    }
    for (ids, 0..) |id, i| try t.expectEqual(@as(u32, @intCast(2 + i)), try restored(&s, &f, a, id));
    for (s.entries.items) |e| e.expired = true;
    s.collectExpired();
    for ([_]usize{ 0, 6, 16 }) |only| {
        const key = try cacheKey(a, &prompt, 0, ids[only]);
        scope(&s, ids[only]);
        f.prompt = key;
        f.at = 12;
        try t.expect(s.keep(key, 12, null, &.{}, &.{}));
        for (ids, 0..) |id, i| try t.expectEqual(@as(u32, if (i == only) 12 else 0), try restored(&s, &f, a, id));
        for (s.entries.items) |e| e.expired = true;
        s.collectExpired();
    }
}
