//! Muse Glimmer's native Metal adapter: refusals, memory fit and prompt cache rules, without a device.
const std = @import("std");
const api = @import("engine_api");
const family = @import("muse_glimmer");
const mg = @import("muse_glimmer_metal.zig");
const GiB: u64 = 1 << 30;

test "muse_glimmer_metal refusal rejects lossy kv8, precision, speed_up, and bad flags" {
    const base = api.Open{ .dir = "d", .model_type = "muse_glimmer" };
    try std.testing.expect(mg.refusal(base) == null);
    var bad = base;
    bad.kv8 = true;
    try std.testing.expect(mg.refusal(bad) != null);
    bad = base;
    bad.precision = .full;
    try std.testing.expect(mg.refusal(bad) != null);
    bad = base;
    bad.speed_up = "fast";
    try std.testing.expect(mg.refusal(bad) != null);
    bad = base;
    bad.tp = 2;
    try std.testing.expect(mg.refusal(bad) != null);
    bad = base;
    bad.lanes = 9;
    bad.lanes_fixed = true;
    try std.testing.expect(mg.refusal(bad) != null);
    try std.testing.expect(std.mem.indexOf(u8, mg.words(null, error.UnsupportedNaxTreeAttn).?, family.nax_attn.env_name) != null);
}

test "muse_glimmer_metal checkMemoryFit rejects buffers over maxBufferLength and working set" {
    var c = family.config.Config{
        .layers = 52,
        .full_count = 13,
        .sliding_count = 39,
        .n_kv = 2,
        .head_dim = 128,
        .sliding_window = 2048,
    };
    c.max_pos = 1_048_576;
    var problem: []const u8 = "";
    try mg.checkMemoryFit(c, 60 * GiB, 1, 1_048_576, 4 * GiB, 192 * GiB, &problem);
    try std.testing.expectError(error.MuseGlimmerMemoryLimit, mg.checkMemoryFit(c, 60 * GiB, 1, 1_048_576, 256 << 20, 192 * GiB, &problem));
    try std.testing.expectError(error.MuseGlimmerMemoryLimit, mg.checkMemoryFit(c, 60 * GiB, 4, 1_048_576, 4 * GiB, 96 * GiB, &problem));

    // EXL3 checkpoints reserve NAX slab/scratch headroom in addition to mapped weights and KV.
    var c_exl3 = c;
    c_exl3.quant = .exl3;
    try mg.checkMemoryFit(c_exl3, 20 * GiB, 1, 32768, 4 * GiB, 32 * GiB, &problem);
    try std.testing.expectError(error.MuseGlimmerMemoryLimit, mg.checkMemoryFit(c_exl3, 20 * GiB, 1, 32768, 4 * GiB, 21 * GiB, &problem));
}

test "muse_glimmer_metal cache wiring enables fork, message starts, edit cache and compressed RAM charging" {
    try std.testing.expect(mg.cache_rules.fork);
    try std.testing.expectEqual(@as(u8, 4), mg.cache_rules.message_starts);
    try std.testing.expectEqual(@as(?bool, true), mg.cache_rules.edit_cache);
    try std.testing.expect(mg.snapshots_vtable.compressed_ram);
    try std.testing.expect(mg.snapshots_vtable.charged != null);
}

test "muse_glimmer_metal cache_rules disable decoded reply keeps and yield warm passes" {
    try std.testing.expectEqual(.waits, mg.cache_rules.warm);
    try std.testing.expect(!mg.cache_rules.allow_decoded_reply);
    try std.testing.expectEqual(@as(u64, 0), mg.warmQuietFor(0));
    try std.testing.expectEqual(@as(u64, 150 * std.time.ns_per_ms), mg.warmQuietFor(2 * GiB));
}

test "muse_glimmer_metal adaptive snapshot mode transitions raw to exppack under live prompt_cache budget" {
    const a = std.testing.allocator;
    const pc = api.prompt_cache;
    const snap_mod = family.snapshot;
    const EntryState = struct {
        mode: snap_mod.StorageMode,
        bytes: u64,
    };
    const Harness = struct {
        a: std.mem.Allocator,
        store: ?*pc.Store = null,
        raw_per_tok: u64 = 16 * 1024,
        raw_saves: usize = 0,
        ep_saves: usize = 0,
        drops: usize = 0,

        fn bytesFn(ptr: *anyopaque, at: u32) u64 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return @as(u64, at) * self.raw_per_tok;
        }
        fn saveFn(ptr: *anyopaque, _: ?*anyopaque, at: u32) !pc.Saved {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const raw_b = bytesFn(ptr, at);
            const store = self.store.?;
            const promised = if (store.reservation_guard) |g| g.promised.bytes else 0;
            const mode = snap_mod.chooseStorageMode(store.budget, store.held, promised, raw_b);
            const actual = if (mode == .raw) raw_b else (raw_b * 65) / 100;
            if (mode == .raw) self.raw_saves += 1 else self.ep_saves += 1;
            const st = try self.a.create(EntryState);
            st.* = .{ .mode = mode, .bytes = actual };
            return st;
        }
        fn restoreFn(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {}
        fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const st: *EntryState = @ptrCast(@alignCast(saved));
            self.drops += 1;
            self.a.destroy(st);
        }
        fn chargedFn(_: *anyopaque, saved: pc.Saved) u64 {
            const st: *const EntryState = @ptrCast(@alignCast(saved));
            return st.bytes;
        }
    };
    const vtable: pc.Snapshots.VTable = .{
        .bytes = Harness.bytesFn,
        .save = Harness.saveFn,
        .restore = Harness.restoreFn,
        .drop = Harness.dropFn,
        .charged = Harness.chargedFn,
        .compressed_ram = true,
    };
    var h: Harness = .{ .a = a };
    // 2 MiB budget with 512 KiB per snapshot (at=32): first 2 stay <= 1 MiB (raw), 3rd+ switch to exppack, 5th evicts.
    var store = pc.Store.init(a, .{ .ptr = &h, .vtable = &vtable }, .{ .min_prompt = 0 }, 2 * 1024 * 1024);
    defer store.deinit();
    h.store = &store;

    var prompts: [6][36]u32 = undefined;
    for (&prompts, 0..) |*p, pi| {
        for (p, 0..) |*tok, ti| tok.* = @intCast(pi * 1000 + ti + 1);
        try std.testing.expect(store.keep(p, 32, null, &.{}, &.{}));
        try std.testing.expect(store.held <= store.budget);
    }
    try std.testing.expectEqual(@as(usize, 2), h.raw_saves);
    try std.testing.expectEqual(@as(usize, 4), h.ep_saves);
    try std.testing.expect(h.drops >= 1);
    try std.testing.expect(store.counts.evicted >= 1);
}
