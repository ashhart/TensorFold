// Host unit tests for TP=2 prefill relay, peer snapshot storage, and fail-closed snapshot-drop queuing.
const std = @import("std");
const cuda = @import("cuda");
const kernels = @import("kernels.zig");
const shards_mod = @import("shards.zig");
const snapshot = @import("snapshot.zig");
const tp_mod = @import("tp.zig");
const weights = @import("weights.zig");
const backend_tp = @import("backend_tp.zig");

const PrefillPlan = backend_tp.PrefillPlan;
const PrefillStep = backend_tp.PrefillStep;
const Sync = backend_tp.Sync;

fn makeDummySnap(a: std.mem.Allocator, at: u32) !*snapshot.Snap {
    const s = try a.create(snapshot.Snap);
    errdefer a.destroy(s);
    const gdp_s = try a.alloc(u8, 8);
    errdefer a.free(gdp_s);
    const gdp_conv = try a.alloc(u8, 8);
    errdefer a.free(gdp_conv);
    const dsa_kv = try a.alloc(u8, 8);
    errdefer a.free(dsa_kv);
    const dsa_ix = try a.alloc(u8, 8);
    errdefer a.free(dsa_ix);
    const mtp_kv = try a.alloc(u8, 0);
    errdefer a.free(mtp_kv);
    const mtp_ix = try a.alloc(u8, 0);
    errdefer a.free(mtp_ix);
    const h_last = try a.alloc(u8, 8);
    errdefer a.free(h_last);
    const last_logits = try a.alloc(f32, 4);
    errdefer a.free(last_logits);
    s.* = .{
        .at = at,
        .has_mtp = false,
        .last_argmax = 0,
        .gdp_s = gdp_s,
        .gdp_conv = gdp_conv,
        .dsa_kv = dsa_kv,
        .dsa_ix = dsa_ix,
        .mtp_kv = mtp_kv,
        .mtp_ix = mtp_ix,
        .h_last = h_last,
        .last_logits = last_logits,
    };
    return s;
}

test "backend_tp: non-final MTP prefill relays extra next-token word and decodes without overrun" {
    const t = std.testing;
    var prompt: [2060]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(100 + i);

    const plan = PrefillPlan.init(0, 0, 2048, false, true);
    try t.expectEqual(@as(u32, 2048), plan.target_rows);
    try t.expectEqual(@as(u32, 2048), plan.mtp_rows);
    try t.expectEqual(@as(u32, 2049), plan.relayWords());

    const relayed = prompt[0..plan.relayWords()];
    const step = try PrefillStep.decode(plan.header(), relayed, 8, 2048, true);
    try t.expectEqual(@as(u32, 2048), step.target_rows);
    try t.expectEqual(@as(u32, 2048), step.mtp_rows);
    try t.expectEqualSlices(u32, prompt[0..2048], step.target_ids);
    try t.expectEqualSlices(u32, prompt[1..2049], step.mtp_ids);

    // Truncated 2048-word payload for a non-final 2048-row MTP chunk is rejected before slicing.
    try t.expectError(error.BadStepPayload, PrefillStep.decode(plan.header(), prompt[0..2048], 8, 2048, true));
}

test "backend_tp: final and non-MTP prefill chunks relay exact lengths and reject malformed headers" {
    const t = std.testing;
    const prompt = [_]u32{ 10, 20, 30, 40, 50 };

    const fin = PrefillPlan.init(1, 2048, 5, true, true);
    try t.expectEqual(@as(u32, 5), fin.target_rows);
    try t.expectEqual(@as(u32, 4), fin.mtp_rows);
    try t.expectEqual(@as(u32, 5), fin.relayWords());
    const fin_step = try PrefillStep.decode(fin.header(), prompt[0..fin.relayWords()], 8, 2048, true);
    try t.expectEqualSlices(u32, &prompt, fin_step.target_ids);
    try t.expectEqualSlices(u32, prompt[1..5], fin_step.mtp_ids);

    const fin1 = PrefillPlan.init(0, 4, 1, true, true);
    try t.expectEqual(@as(u32, 0), fin1.mtp_rows);
    try t.expectEqual(@as(u32, 1), fin1.relayWords());
    const fin1_step = try PrefillStep.decode(fin1.header(), prompt[0..1], 8, 2048, true);
    try t.expectEqual(@as(usize, 0), fin1_step.mtp_ids.len);

    const plain = PrefillPlan.init(0, 0, 5, false, false);
    try t.expectEqual(@as(u32, 0), plain.mtp_rows);
    try t.expectEqual(@as(u32, 5), plain.relayWords());
    const plain_step = try PrefillStep.decode(plain.header(), &prompt, 8, 2048, false);
    try t.expectEqual(@as(usize, 0), plain_step.mtp_ids.len);

    // Reject MTP rows when follower has MTP disabled, bad slot, zero rows, or unknown StepKind.
    try t.expectError(error.BadStepPayload, PrefillStep.decode(fin.header(), &prompt, 8, 2048, false));
    try t.expectError(error.BadStepPayload, PrefillStep.decode(PrefillPlan.init(8, 0, 5, true, true).header(), &prompt, 8, 2048, true));
    try t.expectError(error.BadStepPayload, PrefillStep.decode(PrefillPlan.init(0, 0, 0, true, false).header(), &.{}, 8, 2048, false));
    try t.expectError(error.BadStepKind, backend_tp.decodeKind(7));
    try t.expectError(error.BadStepKind, backend_tp.decodeKind(99));
}

test "backend_tp: peer snapshot map frees snapshot on insert OOM and frees overwritten entries" {
    const t = std.testing;
    const Helper = struct {
        fn saveAndStore(sy: *Sync, snap_a: std.mem.Allocator, map_a: std.mem.Allocator, id: u64, at: u32) !void {
            const saved = try makeDummySnap(snap_a, at);
            errdefer saved.deinit(snap_a);
            try sy.storePeerSnap(map_a, id, saved);
        }
    };
    var sy = Sync{};
    defer sy.deinit(t.allocator);

    var fail = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, Helper.saveAndStore(&sy, t.allocator, fail.allocator(), 0x1234, 12));
    try t.expectEqual(@as(usize, 0), sy.peer_snaps.count());

    try Helper.saveAndStore(&sy, t.allocator, t.allocator, 0xabcd, 16);
    try Helper.saveAndStore(&sy, t.allocator, t.allocator, 0xabcd, 32);
    try t.expectEqual(@as(u32, 32), sy.peer_snaps.get(0xabcd).?.at);
}

test "backend_tp: pre-reserved snapshot drops deliver under failing allocator and unreserved OOM fails closed" {
    const t = std.testing;
    var dummy_link: tp_mod.Link = undefined;
    var dummy_k: kernels.Kernels = undefined;
    const MockSender = struct {
        fail: bool = false,
        sent: *[4]u64,
        count: *usize,
        pub fn send(self: @This(), h: tp_mod.StepHeader, words: []const u32) !void {
            if (self.fail) return error.PeerLost;
            try t.expectEqual(@backingInt(tp_mod.StepKind.snap_drop), h.kind);
            var i: usize = 0;
            while (i + 1 < words.len) : (i += 2) {
                self.sent[self.count.*] = @as(u64, words[i]) | (@as(u64, words[i + 1]) << 32);
                self.count.* += 1;
            }
        }
    };

    var sy = Sync{ .link = &dummy_link };
    defer sy.deinit(t.allocator);

    // 1. Pre-reservation fails before relay on OOM and leaves live_peer_count unchanged.
    var fail_all = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, sy.reserveSnapDrop(fail_all.allocator()));
    try t.expectEqual(@as(usize, 0), sy.live_peer_count);

    // 2. Pre-reserved drops require zero allocations, survive send failure, and deliver all IDs on retry.
    const s1 = try makeDummySnap(t.allocator, 8);
    defer s1.deinit(t.allocator);
    const s2 = try makeDummySnap(t.allocator, 16);
    defer s2.deinit(t.allocator);
    try sy.reserveSnapDrop(t.allocator);
    try sy.reserveSnapDrop(t.allocator);
    try t.expectEqual(@as(usize, 2), sy.live_peer_count);

    try t.expect(sy.notifySnapDrop(fail_all.allocator(), s1));
    try t.expect(sy.notifySnapDrop(fail_all.allocator(), s2));
    var sent: [4]u64 = @splat(0);
    var count: usize = 0;
    try t.expectError(error.PeerLost, sy.flushPendingDropsWith(MockSender{ .fail = true, .sent = &sent, .count = &count }));
    try t.expectEqual(@as(usize, 2), sy.pending_drops.items.len);
    try t.expectEqual(@as(usize, 2), sy.live_peer_count);

    try sy.flushPendingDropsWith(MockSender{ .fail = false, .sent = &sent, .count = &count });
    try t.expectEqual(@as(usize, 2), count);
    try t.expectEqual(@as(usize, 0), sy.live_peer_count);
    try t.expect((sent[0] == @intFromPtr(s1) and sent[1] == @intFromPtr(s2)) or (sent[0] == @intFromPtr(s2) and sent[1] == @intFromPtr(s1)));

    // 3. Unreserved drop OOM returns false, latches unhealthy, and fails closed on every collective call.
    var unres = Sync{ .link = &dummy_link };
    defer unres.deinit(t.allocator);
    try t.expect(!unres.notifySnapDrop(fail_all.allocator(), s1));
    try t.expect(unres.drop_queue_failed.load(.acquire));
    try t.expectError(error.SnapshotDropQueueOom, unres.reserveSnapDrop(t.allocator));
    try t.expectError(error.SnapshotDropQueueOom, unres.flushPendingDrops(&dummy_k));
    try t.expectError(error.SnapshotDropQueueOom, unres.sendStep(&dummy_k, .{}, &.{}));
}

test "weights: TP=2 refuses misaligned EXL3 geometry fail-closed before CUDA access" {
    const t = std.testing;
    var sh = shards_mod.Shards{
        .gpa = t.allocator,
        .arena = std.heap.ArenaAllocator.init(t.allocator),
        .cfg = .{},
        .dir = "",
    };
    defer sh.deinit();
    const loc = shards_mod.TensorLoc{ .shard = 0, .offset = 0, .bytes = 128, .dtype = .bf16, .shape = .{ 8, 8, 1, 1 }, .rank = 2 };
    try sh.tensors.put(sh.arena.allocator(), "layers.0.attention.wq.weight", loc);
    try t.expect(!sh.hasExl3());

    try sh.tensors.put(sh.arena.allocator(), "layers.0.attention.wq.trellis", .{
        .shard = 0,
        .offset = 0,
        .bytes = 128,
        .dtype = .i16,
        .shape = .{ 1, 1, 64, 1 },
        .rank = 3,
    });
    try t.expect(sh.hasExl3());

    var bad_exl3 = @import("../config.zig").Config{};
    bad_exl3.hidden = 3136; // divisible by 4 (passes LBF11 validateGeometry) but not 128 (fails EXL3 TP)
    const dummy_d: cuda.Driver = undefined;
    const dummy_s: cuda.Stream = undefined;
    const dummy_k: kernels.Kernels = undefined;
    try t.expectError(error.UnsupportedTpExl3, weights.Model.load(
        t.allocator,
        t.io,
        &dummy_d,
        dummy_s,
        &dummy_k,
        bad_exl3,
        &sh,
        .{ .rank = 0, .world = 2 },
    ));
}
