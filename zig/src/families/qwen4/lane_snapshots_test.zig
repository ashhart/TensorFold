//! The real shared store calls native snapshot hooks; failure ownership remains reachable after an unsuccessful save.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const Api = @import("core").api;
const L = @import("core").lanes;
const support = @import("lanes_adapter_test.zig");
const Hooks = @import("lane_snapshots.zig").Hooks(support.A, Api.prompt_cache);
test "Qwen4 shared prompt cache: native states obey budget, restore and retain a failed save's destination" {
    var f = try support.Fixture.open();
    defer f.close();
    const backend = f.adapter.backend();
    var s = try L.Stream.init(a, .{ .id = "source", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 8 });
    defer s.deinit(a);
    try backend.prefill(&s);
    var hooks: Hooks = .{ .adapter = f.adapter };
    defer hooks.reclaimDrained();
    const family = hooks.snapshots();
    const charged = family.vtable.bytes(family.ptr, 6);
    var store = Api.prompt_cache.Store.init(a, family, .{ .min_prompt = 1, .min_gap = 1, .chunk = 1 }, charged);
    defer store.deinit();
    try t.expect(store.keep(s.prompt(), 6, &s, &.{}, &.{}));
    try t.expectEqual(@as(usize, 1), store.entries.items.len);
    try t.expect(store.held <= store.budget);
    const snap: *support.A.Snap = @ptrCast(@alignCast(store.entries.items[0].saved));
    try t.expectEqual(charged, snap.charged);
    try t.expect(snap.last_valid);
    const before = f.b.held;
    f.b.fail_drain = true;
    try t.expectError(error.PlantedDrain, family.vtable.save(family.ptr, &s, 6));
    try t.expect(f.b.held > before);
    try t.expect(hooks.retained != null);
    try t.expect(!f.e.healthy());
    f.b.fail_drain = false;
    try f.b.drain();
    hooks.reclaimDrained();
    try t.expectEqual(before, f.b.held);
}
test "Qwen4 native serve admission: unsupported switches name their refusal before backend construction" {
    const native = @import("native_host.zig");
    const base: Api.Open = .{ .dir = "fixture", .model_type = "qwen4" };
    try t.expectEqual(@as(?[]const u8, null), native.refusal(base));
    // --tp 2 or 4 is the Clef-2 decision split on CUDA (other checkpoints refused); never Metal, never rank >= --tp
    var split = base;
    split.tp = 2;
    split.rank = 1;
    try t.expectEqual(@as(?[]const u8, null), native.refusal(split));
    try t.expect(native.refusalFor(split, .metal) != null);
    split.rank = 2;
    try t.expect(native.refusal(split) != null);
    split.tp = 4;
    split.rank = 3;
    try t.expectEqual(@as(?[]const u8, null), native.refusal(split));
    split.rank = 4;
    try t.expect(native.refusal(split) != null);
    const Case = struct { field: []const u8, value: Api.Open };
    const cases = [_]Case{
        .{ .field = "--tp", .value = blk: {
            var v = base;
            v.tp = 3;
            break :blk v;
        } },
        .{ .field = "--prompt-precision", .value = blk: {
            var v = base;
            v.prompt_int8 = true;
            break :blk v;
        } },
        .{ .field = "--precision", .value = blk: {
            var v = base;
            v.precision = .checkpoint;
            break :blk v;
        } },
        .{ .field = "--prompt-cache-gib", .value = blk: {
            var v = base;
            v.prompt_cache_gib = std.math.nan(f64);
            break :blk v;
        } },
        .{ .field = "--parallel", .value = blk: {
            var v = base;
            v.lanes = 0;
            break :blk v;
        } },
        .{ .field = "--mtp", .value = blk: {
            var v = base;
            v.mtp_confidence = 0.5;
            break :blk v;
        } },
    };
    for (cases) |item| try t.expect(std.mem.indexOf(u8, native.refusal(item.value).?, item.field) != null);
}

test "Qwen4 lanes: multimodal prompt cache reuse, mark cuts, invalidation and salt isolation" {
    var f = try support.Fixture.open();
    defer f.close();
    const VisionProbe = struct {
        buf: @import("engine_test.zig").B.Buffer = undefined,
        pos3: [30]i32 = @splat(0),
        calls: usize = 0,
        last_from: usize = 0,
        uncached: usize = 0,
        const Vis = @import("engine.zig").Engine(@import("engine_test.zig").G).State.Vision;
        fn encodeState(ctx: *anyopaque, s: *L.Stream, _: usize, from: usize) anyerror!Vis {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.calls += 1;
            p.last_from = from;
            p.uncached = 0;
            for (s.images) |im| if (@as(usize, im.at) + im.tokens > from) {
                p.uncached += 1;
            };
            return .{ .rows = p.buf, .spans = &.{}, .pos3 = &p.pos3, .frame_end = 10, .delta = -2 };
        }
        fn release(_: *anyopaque, _: usize) void {}
    };
    var vp: VisionProbe = .{ .buf = try f.b.allocate(64) };
    defer f.b.release(vp.buf);
    f.adapter.vision = .{ .ctx = &vp, .encode = VisionProbe.encodeState, .release = VisionProbe.release };
    const backend = f.adapter.backend();
    var hooks: Hooks = .{ .adapter = f.adapter };
    defer hooks.reclaimDrained();
    var store = Api.prompt_cache.Store.init(
        a,
        hooks.snapshots(),
        .{ .min_prompt = 1, .min_gap = 1, .chunk = 1 },
        64 << 20,
    );
    defer store.deinit();

    // Scenario (a): text-only Turn 1 prefilled and saved at at=4.
    const t1 = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var s1 = try L.Stream.init(a, .{ .id = "q4-t1", .prompt = &t1, .max_new = 4 });
    defer s1.deinit(a);
    try backend.prefill(&s1);
    const snap_t1 = try store.family.vtable.save(store.family.ptr, &s1, 6);
    store.family.vtable.drop(store.family.ptr, snap_t1);
    backend.release(&s1);
    // Capture a reusable prefix at 4 via mark hook during Turn 1.
    const MarkCtx = struct {
        store: *Api.prompt_cache.Store,
        key: []const u32 = &.{},
        images: []const L.stream.Image = &.{},
        kept: usize = 0,
        fn at(ptr: *anyopaque, s: *L.Stream, pos: u32) void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            if (c.store.keepBornImages(c.key, @intCast(s.prompt_len), pos, s, &.{}, &.{}, c.images)) c.kept += 1;
        }
    };
    var mk: MarkCtx = .{ .store = &store, .key = &t1 };
    var s1m = try L.Stream.init(a, .{
        .id = "q4-t1m",
        .prompt = &t1,
        .max_new = 4,
        .reuse = .{ .marks = &.{4}, .hook = .{ .ptr = &mk, .at = MarkCtx.at } },
    });
    defer s1m.deinit(a);
    try backend.prefill(&s1m);
    try t.expectEqual(@as(usize, 1), mk.kept);
    backend.release(&s1m);

    // Scenario (b): Turn 2 adds Image A at [6..10); MUST reuse pre-image text prefix (at=4) AND fire mark at 12.
    const img_a = L.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 6, .tokens = 4, .hash = 0xA1A1 };
    const img_b = L.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 6, .tokens = 4, .hash = 0xB2B2 };
    const t2_raw = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 8, 9, 10, 11 };
    var t2_key_a = t2_raw;
    for (6..10) |i| t2_key_a[i] = 0x8000_0000 | @as(u32, @intCast(0x100 + i));
    store.image_query = &.{img_a};
    const l2 = try store.lookupUser(a, &t2_key_a, t2_raw.len, 12, 0, 0, &.{}, &.{}, &.{});
    store.image_query = null;
    defer a.free(l2.marks);
    defer if (l2.entry) |e| store.resumed(e, &t2_key_a, true);
    try t.expect(l2.entry != null and l2.entry.?.at == 4);
    mk = .{ .store = &store, .key = &t2_key_a, .images = &.{img_a} };
    var s2 = try L.Stream.init(a, .{
        .id = "q4-t2",
        .prompt = &t2_raw,
        .key = &t2_key_a,
        .images = &.{img_a},
        .max_new = 4,
        .reuse = .{
            .saved = l2.entry.?.saved,
            .at = l2.entry.?.at,
            .marks = &.{12},
            .hook = .{ .ptr = &mk, .at = MarkCtx.at },
        },
    });
    defer s2.deinit(a);
    try backend.prefill(&s2);
    try t.expectEqual(@as(u32, 4), s2.cached);
    try t.expectEqual(@as(usize, 4), vp.last_from);
    try t.expectEqual(@as(usize, 1), vp.uncached);
    try t.expectEqual(@as(usize, 1), mk.kept);
    try t.expect((try f.adapter.find(&s2)).slot.?.state.vision != null);
    backend.release(&s2);

    // Scenario (c): Turn 3 retains SAME Image A -> MUST reuse multimodal state at 12 and keep M-RoPE vision state.
    const t3_raw = t2_raw ++ [_]u32{ 12, 13 };
    const t3_key_a = t2_key_a ++ [_]u32{ 12, 13 };
    store.image_query = &.{img_a};
    const l3 = try store.lookupUser(a, &t3_key_a, t3_raw.len, 14, 0, 0, &.{}, &.{}, &.{});
    store.image_query = null;
    defer a.free(l3.marks);
    defer if (l3.entry) |e| store.resumed(e, &t3_key_a, true);
    try t.expect(l3.entry != null and l3.entry.?.at == 12);
    var s3 = try L.Stream.init(a, .{
        .id = "q4-t3",
        .prompt = &t3_raw,
        .key = &t3_key_a,
        .images = &.{img_a},
        .max_new = 4,
        .reuse = .{ .saved = l3.entry.?.saved, .at = l3.entry.?.at },
    });
    defer s3.deinit(a);
    try backend.prefill(&s3);
    try t.expectEqual(@as(u32, 12), s3.cached);
    try t.expectEqual(@as(usize, 12), vp.last_from);
    try t.expectEqual(@as(usize, 0), vp.uncached);
    try t.expect((try f.adapter.find(&s3)).slot.?.state.vision != null);
    backend.release(&s3);

    // Scenario (d1/d2): replace Image A -> Image B or remove Image A falls back to pre-image state at 4.
    var t3_key_b = t3_key_a;
    for (6..10) |i| t3_key_b[i] = 0x8000_0000 | @as(u32, @intCast(0x200 + i));
    store.image_query = &.{img_b};
    try t.expectEqual(@as(u32, 4), store.find(&t3_key_b, &.{}, &.{}).?.at);
    try t.expectEqual(@as(u32, 4), store.find(&t3_key_a, &.{}, &.{}).?.at);
    store.image_query = &.{};
    try t.expectEqual(@as(u32, 4), store.find(&[_]u32{ 1, 2, 3, 4, 5, 6, 8, 9 }, &.{}, &.{}).?.at);

    // Scenario (e): cache_salt isolates multimodal entries.
    store.salt = 0xCAFE;
    store.image_query = &.{img_a};
    try t.expect(store.find(&t3_key_a, &.{}, &.{}) == null);
    store.image_query = null;
    store.salt = null;
}

test "Qwen4 shared prompt cache: decode-end save settles verified phase and restores after partial rollback" {
    var f = try support.Fixture.open();
    defer f.close();
    const backend = f.adapter.backend();
    var hooks: Hooks = .{ .adapter = f.adapter };
    defer hooks.reclaimDrained();
    const family = hooks.snapshots();

    var s1 = try L.Stream.init(a, .{ .id = "verified-end", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 4 });
    defer s1.deinit(a);
    try backend.prefill(&s1);
    var sampled: [2]u32 = undefined;
    var drafts: [1]u32 = undefined;
    var out = [_]L.backend.Verified{.{ .sampled = &sampled, .drafts = &drafts }};
    const wins = [_]L.backend.Window{.{ .stream = &s1, .pending = 5, .held = 0, .tokens = &.{6}, .parents = null, .positions = &.{ 5, 6 } }};
    try backend.verify(&wins, &out);
    // Fully accepted lone window leaves slot.state.phase == .verified; save must settle it and capture logits.
    const saved_full = try family.vtable.save(family.ptr, &s1, 6);
    defer family.vtable.drop(family.ptr, saved_full);
    const snap_full: *support.A.Snap = @ptrCast(@alignCast(saved_full));
    try t.expect(snap_full.last_valid);
    backend.release(&s1);

    // Partial rollback clears slot.has_logits; save must still capture exact KV/recurrence and restore on Turn 2.
    var s2 = try L.Stream.init(a, .{ .id = "rollback-end", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 4 });
    defer s2.deinit(a);
    try backend.prefill(&s2);
    const wins2 = [_]L.backend.Window{.{ .stream = &s2, .pending = 5, .held = 0, .tokens = &.{6}, .parents = null, .positions = &.{ 5, 6 } }};
    try backend.verify(&wins2, &out);
    try backend.keep(&wins2, &.{&.{0}});
    const saved_rb = try family.vtable.save(family.ptr, &s2, 5);
    defer family.vtable.drop(family.ptr, saved_rb);
    const snap_rb: *support.A.Snap = @ptrCast(@alignCast(saved_rb));
    try t.expect(!snap_rb.last_valid);
    backend.release(&s2);

    var s3 = try L.Stream.init(a, .{ .id = "turn2", .prompt = &.{ 1, 2, 3, 4, 5, 7 }, .max_new = 2, .reuse = .{ .saved = saved_rb, .at = 5 } });
    defer s3.deinit(a);
    try backend.prefill(&s3);
    try t.expectEqual(@as(u32, 5), s3.cached);
    try t.expect(!s3.reuse_failed);
    backend.release(&s3);
}

test "Qwen4 MongrelKV dropOwned retains snapshot instead of panicking or releasing on failed drain" {
    var f = try support.Fixture.open();
    defer f.close();
    const backend = f.adapter.backend();
    var s = try L.Stream.init(a, .{ .id = "mk-drop", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 4 });
    defer s.deinit(a);
    try backend.prefill(&s);
    var hooks: Hooks = .{ .adapter = f.adapter };
    defer hooks.reclaimDrained();
    const family = hooks.snapshots();
    const saved = try family.vtable.save(family.ptr, &s, 4);
    const held_with_snap = f.b.held;
    f.b.fail_drain = true;
    hooks.dropOwned(saved);
    try t.expectEqual(held_with_snap, f.b.held);
    try t.expect(hooks.retained != null);
    try t.expect(!f.e.healthy());
    f.b.fail_drain = false;
    try f.b.drain();
    hooks.reclaimDrained();
    try t.expect(f.b.held < held_with_snap);
}
