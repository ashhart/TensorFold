//! Comprehensive host verification suite for row-invariant Metal batched DFlash2 verify.
const std = @import("std");
const bd = @import("batched_dflash2");
const native_refusal = @import("native_refusal");

const env = bd.env;
const packer = bd.packer;
const dispatch = bd.dispatch;
const verify = bd.verify;

const max_metal_buf: u64 = 1 << 30;

test {
    _ = @import("batched_dflash2_layout_test.zig");
}

fn detFloat(seed: u64) f32 {
    var z = seed +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z = z ^ (z >> 31);
    const bits: i32 = @as(i32, @intCast(z & 0xFFFF)) - 32768;
    return @as(f32, @floatFromInt(bits)) / 32768.0 * 0.45;
}

const Fixture = struct {
    geo: packer.Geometry,
    embed: []f32,
    wq: []f32,
    wk: []f32,
    wv: []f32,
    rms_weight: []f32,
    lm_head: []f32,
    k_pages: []f32,
    v_pages: []f32,
    num_pages: u32,

    fn init(a: std.mem.Allocator) !Fixture {
        const geo: packer.Geometry = .{
            .hidden = 64,
            .vocab = 48,
            .q_heads = 4,
            .kv_heads = 2,
            .head_dim = 16,
            .page_tokens = 4,
            .max_context = 512,
            .elem_bytes = 2,
        };
        const h: usize = geo.hidden;
        const v: usize = geo.vocab;
        const kv_dim: usize = @as(usize, geo.kv_heads) * geo.head_dim;
        const num_pages: u32 = 128;
        const page_elems = @as(usize, num_pages) * geo.page_tokens * kv_dim;

        const embed = try a.alloc(f32, v * h);
        errdefer a.free(embed);
        const wq = try a.alloc(f32, h * h);
        errdefer a.free(wq);
        const wk = try a.alloc(f32, kv_dim * h);
        errdefer a.free(wk);
        const wv = try a.alloc(f32, kv_dim * h);
        errdefer a.free(wv);
        const rms_weight = try a.alloc(f32, h);
        errdefer a.free(rms_weight);
        const lm_head = try a.alloc(f32, v * h);
        errdefer a.free(lm_head);
        const k_pages = try a.alloc(f32, page_elems);
        errdefer a.free(k_pages);
        const v_pages = try a.alloc(f32, page_elems);
        errdefer a.free(v_pages);

        for (embed, 0..) |*x, i| x.* = detFloat(1000 + i);
        for (wq, 0..) |*x, i| x.* = detFloat(20000 + i);
        for (wk, 0..) |*x, i| x.* = detFloat(40000 + i);
        for (wv, 0..) |*x, i| x.* = detFloat(60000 + i);
        for (rms_weight, 0..) |*x, i| x.* = 0.75 + 0.5 * detFloat(80000 + i);
        for (lm_head, 0..) |*x, i| x.* = detFloat(100000 + i);
        for (k_pages, 0..) |*x, i| x.* = detFloat(200000 + i);
        for (v_pages, 0..) |*x, i| x.* = detFloat(400000 + i);

        return .{
            .geo = geo,
            .embed = embed,
            .wq = wq,
            .wk = wk,
            .wv = wv,
            .rms_weight = rms_weight,
            .lm_head = lm_head,
            .k_pages = k_pages,
            .v_pages = v_pages,
            .num_pages = num_pages,
        };
    }

    fn deinit(self: *Fixture, a: std.mem.Allocator) void {
        a.free(self.embed);
        a.free(self.wq);
        a.free(self.wk);
        a.free(self.wv);
        a.free(self.rms_weight);
        a.free(self.lm_head);
        a.free(self.k_pages);
        a.free(self.v_pages);
    }

    fn weights(self: *const Fixture) dispatch.ModelWeights {
        return .{
            .geo = self.geo,
            .embed = self.embed,
            .wq = self.wq,
            .wk = self.wk,
            .wv = self.wv,
            .rms_weight = self.rms_weight,
            .lm_head = self.lm_head,
        };
    }

    fn kvPool(self: *const Fixture) dispatch.PagedKvPool {
        return .{
            .geo = self.geo,
            .num_pages = self.num_pages,
            .k_pages = self.k_pages,
            .v_pages = self.v_pages,
        };
    }
};

fn buildRequests(draft_storage: *[16][7]u32, page_storage: *[16][8]u32, count: usize) [16]packer.RequestSpec {
    var specs: [16]packer.RequestSpec = undefined;
    const kv_lens = [_]u32{ 3, 7, 11, 15, 19, 23, 5, 13, 2, 9, 17, 21, 6, 14, 18, 25 };
    const draft_lens = [_]usize{ 3, 5, 2, 6, 4, 1, 7, 3, 2, 4, 5, 3, 1, 6, 2, 4 };
    for (0..count) |i| {
        const dlen = draft_lens[i];
        for (0..dlen) |d| {
            draft_storage[i][d] = @intCast((i * 7 + d * 5 + 3) % 48);
        }
        for (0..8) |p| {
            page_storage[i][p] = @intCast((i * 7 + p * 11 + 1) % 128);
        }
        const sampling: packer.SamplingParams = if (i % 3 == 0)
            .{ .temperature = 0.0 }
        else if (i % 3 == 1)
            .{ .temperature = 0.7, .seed = 0x51a0 + i, .stream_salt = 0x101 * (i + 1), .top_k = 12, .top_p = 0.9 }
        else
            .{ .temperature = 1.0, .seed = 0x99b0 + i, .stream_salt = 0x202 * (i + 1), .top_k = 0, .top_p = 0.95 };

        specs[i] = .{
            .request_id = 1000 + @as(u64, i),
            .slot = @intCast(i),
            .anchor_token = @intCast((i * 13 + 5) % 48),
            .draft_tokens = draft_storage[i][0..dlen],
            .kv_len = kv_lens[i],
            .page_table = page_storage[i][0..8],
            .max_pages_total = 128,
            .sampling = sampling,
        };
    }
    return specs;
}

fn expectBitwiseEqual(lhs: []const f32, rhs: []const f32) !void {
    try std.testing.expectEqual(lhs.len, rhs.len);
    for (lhs, rhs) |x, y| {
        try std.testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

fn hasBitwiseDifference(lhs: []const f32, rhs: []const f32) bool {
    if (lhs.len != rhs.len) return true;
    for (lhs, rhs) |x, y| {
        if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) return true;
    }
    return false;
}

test "env switch: strict 0/1 parsing, default-off zero work, and named native refusal" {
    try std.testing.expectEqual(false, try env.parseRaw(null));
    try std.testing.expectEqual(false, try env.parseRaw("0"));
    try std.testing.expectEqual(true, try env.parseRaw("1"));
    try std.testing.expectEqual(false, (try env.Policy.fromRaw(null)).enabled);
    try std.testing.expectEqual(false, (try env.Policy.fromRaw("0")).enabled);
    try std.testing.expectEqual(true, (try env.Policy.fromRaw("1")).enabled);

    try std.testing.expect(env.refusalForRaw(null) == null);
    try std.testing.expect(env.refusalForRaw("0") == null);
    try std.testing.expect(native_refusal.refusalForRaw(null) == null);
    try std.testing.expect(native_refusal.refusalForRaw("0") == null);

    const on_why = env.refusalForRaw("1").?;
    try std.testing.expect(std.mem.indexOf(u8, on_why, env.env_name) != null);
    try std.testing.expect(std.mem.indexOf(u8, native_refusal.refusalForRaw("1").?, env.env_name) != null);

    for ([_][]const u8{ "", " ", "\t", "2", "-1", "true", "false", " 1", "1 ", "yes", "on" }) |bad| {
        try std.testing.expectError(error.InvalidSetting, env.parseRaw(bad));
        const why = env.refusalForRaw(bad).?;
        try std.testing.expect(std.mem.indexOf(u8, why, env.env_name) != null);
        const nwhy = native_refusal.refusalForRaw(bad).?;
        try std.testing.expect(std.mem.indexOf(u8, nwhy, env.env_name) != null);
    }
}

test "concurrent vs solo bitwise logit and token-ID equality across 1, 2, 4, 8, and 16 streams" {
    const a = std.testing.allocator;
    var fx = try Fixture.init(a);
    defer fx.deinit(a);
    const w = fx.weights();
    const pool = fx.kvPool();
    const vocab: usize = fx.geo.vocab;

    var draft_storage: [16][7]u32 = undefined;
    var page_storage: [16][8]u32 = undefined;
    const all_specs = buildRequests(&draft_storage, &page_storage, 16);

    var solo_logits: [16][]f32 = undefined;
    var solo_accepts: [16]verify.AcceptResult = undefined;
    var solo_init: usize = 0;
    defer for (0..solo_init) |i| a.free(solo_logits[i]);

    for (0..16) |i| {
        const rows = 1 + all_specs[i].draft_tokens.len;
        solo_logits[i] = try a.alloc(f32, rows * vocab);
        solo_init += 1;
        try dispatch.evalSolo(a, &w, &pool, all_specs[i], max_metal_buf, solo_logits[i]);
        var solo_batch = try packer.pack(a, fx.geo, &.{all_specs[i]}, max_metal_buf);
        defer solo_batch.deinit(a);
        solo_accepts[i] = try verify.planAcceptance(
            a,
            solo_batch.activeSpans()[0],
            all_specs[i].draft_tokens,
            solo_logits[i],
            fx.geo.vocab,
            fx.geo.page_tokens,
        );
    }

    for ([_]usize{ 1, 2, 4, 8, 16 }) |n| {
        var batch = try packer.pack(a, fx.geo, all_specs[0..n], max_metal_buf);
        defer batch.deinit(a);
        const plan = try dispatch.DispatchPlan.build(&batch, .{});
        try dispatch.validateContract(plan);

        const batch_logits = try a.alloc(f32, @as(usize, batch.row_count) * vocab);
        defer a.free(batch_logits);
        try dispatch.evalBatch(a, &w, &pool, &batch, .{}, batch_logits);

        for (0..n) |i| {
            const span = batch.spanByRequestId(all_specs[i].request_id).?;
            const start = @as(usize, span.row_start) * vocab;
            const len = @as(usize, span.row_count) * vocab;
            const got_logits = batch_logits[start .. start + len];
            try expectBitwiseEqual(solo_logits[i], got_logits);

            const got_acc = try verify.planAcceptance(a, span, all_specs[i].draft_tokens, got_logits, fx.geo.vocab, fx.geo.page_tokens);
            try std.testing.expectEqualSlices(u32, solo_accepts[i].committedSlice(), got_acc.committedSlice());
            try std.testing.expectEqual(solo_accepts[i].accepted_drafts, got_acc.accepted_drafts);
            try std.testing.expectEqual(solo_accepts[i].rewind_tokens, got_acc.rewind_tokens);
            try std.testing.expectEqual(solo_accepts[i].new_kv_len, got_acc.new_kv_len);
            try std.testing.expectEqual(solo_accepts[i].pages_to_keep, got_acc.pages_to_keep);
            try std.testing.expectEqual(solo_accepts[i].pages_to_release, got_acc.pages_to_release);
        }
    }
}

test "shuffled arrival order invariance across 5 permutations of 8 concurrent DFlash2 streams" {
    const a = std.testing.allocator;
    var fx = try Fixture.init(a);
    defer fx.deinit(a);
    const w = fx.weights();
    const pool = fx.kvPool();
    const vocab: usize = fx.geo.vocab;

    var draft_storage: [16][7]u32 = undefined;
    var page_storage: [16][8]u32 = undefined;
    const base_specs = buildRequests(&draft_storage, &page_storage, 8);

    var solo_logits: [8][]f32 = undefined;
    var solo_accepts: [8]verify.AcceptResult = undefined;
    var init_n: usize = 0;
    defer for (0..init_n) |i| a.free(solo_logits[i]);

    for (0..8) |i| {
        const rows = 1 + base_specs[i].draft_tokens.len;
        solo_logits[i] = try a.alloc(f32, rows * vocab);
        init_n += 1;
        try dispatch.evalSolo(a, &w, &pool, base_specs[i], max_metal_buf, solo_logits[i]);
        var sb = try packer.pack(a, fx.geo, &.{base_specs[i]}, max_metal_buf);
        defer sb.deinit(a);
        solo_accepts[i] = try verify.planAcceptance(a, sb.activeSpans()[0], base_specs[i].draft_tokens, solo_logits[i], fx.geo.vocab, fx.geo.page_tokens);
    }

    const perms = [5][8]usize{
        .{ 7, 6, 5, 4, 3, 2, 1, 0 },
        .{ 0, 4, 1, 5, 2, 6, 3, 7 },
        .{ 3, 4, 5, 6, 7, 0, 1, 2 },
        .{ 5, 1, 7, 0, 4, 6, 2, 3 },
        .{ 2, 7, 0, 6, 1, 5, 3, 4 },
    };

    for (perms) |perm| {
        var ordered: [8]packer.RequestSpec = undefined;
        for (perm, 0..) |src_idx, dst_idx| ordered[dst_idx] = base_specs[src_idx];

        var batch = try packer.pack(a, fx.geo, &ordered, max_metal_buf);
        defer batch.deinit(a);
        const batch_logits = try a.alloc(f32, @as(usize, batch.row_count) * vocab);
        defer a.free(batch_logits);
        try dispatch.evalBatch(a, &w, &pool, &batch, .{}, batch_logits);

        for (0..8) |i| {
            const span = batch.spanByRequestId(base_specs[i].request_id).?;
            const start = @as(usize, span.row_start) * vocab;
            const len = @as(usize, span.row_count) * vocab;
            const got_logits = batch_logits[start .. start + len];
            try expectBitwiseEqual(solo_logits[i], got_logits);

            const got_acc = try verify.planAcceptance(a, span, base_specs[i].draft_tokens, got_logits, fx.geo.vocab, fx.geo.page_tokens);
            try std.testing.expectEqualSlices(u32, solo_accepts[i].committedSlice(), got_acc.committedSlice());
        }
    }
}

test "acceptance and rewind planner: accept-all bonus, reject-first, and reject-middle page release" {
    const a = std.testing.allocator;
    const vocab: u32 = 8;
    const page_tokens: u32 = 4;

    var logits: [4 * 8]f32 = @splat(-1.0);
    logits[0 * 8 + 3] = 5.0;
    logits[1 * 8 + 5] = 5.0;
    logits[2 * 8 + 1] = 5.0;
    logits[3 * 8 + 7] = 5.0;

    const span: packer.RequestSpan = .{
        .request_id = 42,
        .slot = 2,
        .row_start = 0,
        .row_count = 4,
        .kv_len = 6,
        .page_table_offset = 0,
        .page_count = 3,
        .readback_byte_offset = 0,
        .readback_byte_len = 4 * 8 * @sizeOf(f32),
        .sampling = .{ .temperature = 0.0 },
    };

    const all_ok = try verify.planAcceptance(a, span, &.{ 3, 5, 1 }, &logits, vocab, page_tokens);
    try std.testing.expectEqual(@as(u8, 3), all_ok.accepted_drafts);
    try std.testing.expectEqual(@as(u8, 4), all_ok.committed_count);
    try std.testing.expectEqualSlices(u32, &.{ 3, 5, 1, 7 }, all_ok.committedSlice());
    try std.testing.expectEqual(@as(u8, 0), all_ok.rewind_tokens);
    try std.testing.expectEqual(@as(u32, 10), all_ok.new_kv_len);
    try std.testing.expectEqual(@as(u32, 3), all_ok.pages_to_keep);
    try std.testing.expectEqual(@as(u32, 0), all_ok.pages_to_release);

    const rej_first = try verify.planAcceptance(a, span, &.{ 2, 5, 1 }, &logits, vocab, page_tokens);
    try std.testing.expectEqual(@as(u8, 0), rej_first.accepted_drafts);
    try std.testing.expectEqual(@as(u8, 1), rej_first.committed_count);
    try std.testing.expectEqualSlices(u32, &.{3}, rej_first.committedSlice());
    try std.testing.expectEqual(@as(u8, 3), rej_first.rewind_tokens);
    try std.testing.expectEqual(@as(u32, 7), rej_first.new_kv_len);
    try std.testing.expectEqual(@as(u32, 2), rej_first.pages_to_keep);
    try std.testing.expectEqual(@as(u32, 1), rej_first.pages_to_release);

    const rej_mid = try verify.planAcceptance(a, span, &.{ 3, 4, 1 }, &logits, vocab, page_tokens);
    try std.testing.expectEqual(@as(u8, 1), rej_mid.accepted_drafts);
    try std.testing.expectEqual(@as(u8, 2), rej_mid.committed_count);
    try std.testing.expectEqualSlices(u32, &.{ 3, 5 }, rej_mid.committedSlice());
    try std.testing.expectEqual(@as(u8, 2), rej_mid.rewind_tokens);
    try std.testing.expectEqual(@as(u32, 8), rej_mid.new_kv_len);
    try std.testing.expectEqual(@as(u32, 2), rej_mid.pages_to_keep);
    try std.testing.expectEqual(@as(u32, 1), rej_mid.pages_to_release);
}

test "overflow, position headroom, slot isolation, and fail-closed teardown drain with sync error" {
    const a = std.testing.allocator;
    const geo: packer.Geometry = .{
        .hidden = 64,
        .vocab = 48,
        .q_heads = 4,
        .kv_heads = 2,
        .head_dim = 16,
        .page_tokens = 4,
        .max_context = std.math.maxInt(u32),
        .elem_bytes = 2,
    };
    const pages = [_]u32{ 0, 1, 2, 3 };
    const overflow_req: packer.RequestSpec = .{
        .request_id = 1,
        .slot = 0,
        .anchor_token = 1,
        .draft_tokens = &.{ 2, 3, 4 },
        .kv_len = std.math.maxInt(u32) - 2,
        .page_table = &pages,
        .max_pages_total = 16,
    };
    try std.testing.expectError(error.PositionOverflow, packer.pack(a, geo, &.{overflow_req}, max_metal_buf));

    const huge_geo: packer.Geometry = .{
        .hidden = 64,
        .vocab = std.math.maxInt(u32),
        .q_heads = 4,
        .kv_heads = 2,
        .head_dim = 16,
        .page_tokens = 4,
        .max_context = 512,
        .elem_bytes = 2,
    };
    try std.testing.expectError(error.BufferLimitExceeded, packer.BufferPlan.compute(huge_geo, 16, 16, 1 << 20));
    try std.testing.expect(packer.checkedMul(std.math.maxInt(u64), 2) == null);

    var rpool = try verify.ReadbackPool.init(a, 8);
    const h0 = try rpool.acquireSlot(0, 10, 2);
    const h1 = try rpool.acquireSlot(1, 11, 2);
    try std.testing.expectError(error.SlotBusy, rpool.acquireSlot(0, 12, 2));

    var l0: [16]f32 = @splat(1.25);
    var l1: [16]f32 = @splat(-2.5);
    try rpool.writeSlotLogits(h0, &l0, false);
    try rpool.writeSlotLogits(h1, &l1, false);
    try expectBitwiseEqual(&l0, try rpool.readSlotLogits(h0));
    try expectBitwiseEqual(&l1, try rpool.readSlotLogits(h1));

    const SyncCtx = struct {
        fail_flight: u64,
        fn wait(ctx_ptr: *anyopaque, flight_id: u64) verify.DrainError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (flight_id == self.fail_flight) return error.MetalCommandFailed;
        }
    };
    var sync_ctx: SyncCtx = .{ .fail_flight = h1.flight_id };
    const sync: verify.DrainSync = .{ .ctx = &sync_ctx, .waitFn = SyncCtx.wait };

    try std.testing.expectError(error.MetalCommandFailed, rpool.teardownDrain(sync));
    try std.testing.expect(rpool.quarantined);
    try std.testing.expect(rpool.retained_count >= 1);
    try std.testing.expectEqual(@as(?u64, h1.flight_id), rpool.last_failed_flight);
    try std.testing.expectError(error.PoolQuarantined, rpool.acquireSlot(2, 99, 1));
    rpool.releaseRetainedAfterDeviceReset();

    var clean_pool = try verify.ReadbackPool.init(a, 8);
    const ch0 = try clean_pool.acquireSlot(0, 301, 1);
    const ch1 = try clean_pool.acquireSlot(1, 302, 1);
    const OkSync = struct {
        fn wait(_: *anyopaque, _: u64) verify.DrainError!void {}
    };
    var ok_dummy: u8 = 0;
    const ok_sync: verify.DrainSync = .{ .ctx = &ok_dummy, .waitFn = OkSync.wait };
    try clean_pool.completeSlot(ch0, ok_sync);
    try clean_pool.teardownDrain(ok_sync);
    try std.testing.expect(!clean_pool.quarantined);
    try std.testing.expectEqual(@as(u32, 0), clean_pool.retained_count);
    try std.testing.expect(clean_pool.slots[ch1.slot].storage == null);

    try std.testing.expectError(error.InvalidStreamCount, packer.pack(a, geo, &.{}, max_metal_buf));
    const dup_slot_reqs = [_]packer.RequestSpec{
        .{ .request_id = 1, .slot = 3, .anchor_token = 0, .draft_tokens = &.{1}, .kv_len = 2, .page_table = &pages, .max_pages_total = 16 },
        .{ .request_id = 2, .slot = 3, .anchor_token = 0, .draft_tokens = &.{1}, .kv_len = 2, .page_table = &pages, .max_pages_total = 16 },
    };
    try std.testing.expectError(error.DuplicateSlot, packer.pack(a, geo, &dup_slot_reqs, max_metal_buf));
    const bad_page_reqs = [_]packer.RequestSpec{
        .{ .request_id = 1, .slot = 0, .anchor_token = 0, .draft_tokens = &.{1}, .kv_len = 2, .page_table = &.{99}, .max_pages_total = 16 },
    };
    try std.testing.expectError(error.InvalidPageId, packer.pack(a, geo, &bad_page_reqs, max_metal_buf));
}

test "planted-fault mutations: split-K, causal offset, shared readback, overflow, bad drain all caught" {
    const a = std.testing.allocator;
    var fx = try Fixture.init(a);
    defer fx.deinit(a);
    const w = fx.weights();
    const pool = fx.kvPool();
    const vocab: usize = fx.geo.vocab;

    var draft_storage: [16][7]u32 = undefined;
    var page_storage: [16][8]u32 = undefined;
    const specs = buildRequests(&draft_storage, &page_storage, 4);

    var batch = try packer.pack(a, fx.geo, specs[0..4], max_metal_buf);
    defer batch.deinit(a);

    const good_logits = try a.alloc(f32, @as(usize, batch.row_count) * vocab);
    defer a.free(good_logits);
    try dispatch.evalBatch(a, &w, &pool, &batch, .{}, good_logits);

    const splitk_fault: dispatch.Faults = .{ .batch_dependent_split_k = true };
    const bad_plan = try dispatch.DispatchPlan.build(&batch, splitk_fault);
    try std.testing.expectError(error.BatchDependentSplitK, dispatch.validateContract(bad_plan));
    const splitk_logits = try a.alloc(f32, @as(usize, batch.row_count) * vocab);
    defer a.free(splitk_logits);
    try dispatch.evalBatch(a, &w, &pool, &batch, splitk_fault, splitk_logits);
    try std.testing.expect(hasBitwiseDifference(good_logits, splitk_logits));

    const causal_logits = try a.alloc(f32, @as(usize, batch.row_count) * vocab);
    defer a.free(causal_logits);
    try dispatch.evalBatch(a, &w, &pool, &batch, .{ .wrong_causal_offset = -1 }, causal_logits);
    try std.testing.expect(hasBitwiseDifference(good_logits, causal_logits));

    var rpool = try verify.ReadbackPool.init(a, 8);
    const h0 = try rpool.acquireSlot(0, 100, 1);
    const h1 = try rpool.acquireSlot(1, 101, 1);
    const a0 = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const a1 = [_]f32{ -9, -8, -7, -6, -5, -4, -3, -2 };
    try rpool.writeSlotLogits(h0, &a0, false);
    try std.testing.expectError(error.SlotAliasDetected, rpool.writeSlotLogits(h1, &a1, true));
    try std.testing.expect(hasBitwiseDifference(&a0, try rpool.readSlotLogits(h0)));
    rpool.releaseRetainedAfterDeviceReset();

    const near_max: u32 = std.math.maxInt(u32) - 1;
    const unchecked_wrap: u32 = near_max +% 4;
    try std.testing.expect(unchecked_wrap < 10);
    const pages = [_]u32{ 0, 1, 2, 3 };
    const wrap_req: packer.RequestSpec = .{
        .request_id = 77,
        .slot = 0,
        .anchor_token = 0,
        .draft_tokens = &.{ 1, 2, 3 },
        .kv_len = std.math.maxInt(u32) - 1,
        .page_table = &pages,
        .max_pages_total = 8,
    };
    try std.testing.expectError(error.PositionOverflow, packer.pack(a, fx.geo, &.{wrap_req}, max_metal_buf));

    var rpool2 = try verify.ReadbackPool.init(a, 8);
    const f_handle = try rpool2.acquireSlot(0, 200, 1);
    const AlwaysFail = struct {
        fn wait(_: *anyopaque, _: u64) verify.DrainError!void {
            return error.DeviceLost;
        }
    };
    var dummy: u8 = 0;
    const fail_sync: verify.DrainSync = .{ .ctx = &dummy, .waitFn = AlwaysFail.wait };
    try std.testing.expectError(error.DeviceLost, rpool2.teardownDrain(fail_sync));
    try std.testing.expectEqual(@as(u32, 1), rpool2.retained_count);
    try std.testing.expect(rpool2.slots[f_handle.slot].storage != null);
    rpool2.releaseRetainedAfterDeviceReset();
}

test "MSL contract source encodes fixed K=32 and KV=16 tiles with split-K=1" {
    const src = dispatch.msl_contract_source;
    try std.testing.expect(std.mem.indexOf(u8, src, "K_TILE = 32") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "KV_TILE = 16") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "SPLIT_K = 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "tf_batched_dflash2_paged_attn") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "tf_batched_dflash2_lm_head") != null);
}

test "evalBatch refuses mismatched batch, weights, and pool geometries" {
    const a = std.testing.allocator;
    var fx = try Fixture.init(a);
    defer fx.deinit(a);
    const w = fx.weights();
    const pool = fx.kvPool();

    var big_geo = fx.geo;
    big_geo.vocab = 64;
    const pages = [_]u32{ 0, 1 };
    const big_req: packer.RequestSpec = .{
        .request_id = 1,
        .slot = 0,
        .anchor_token = 55,
        .draft_tokens = &.{ 56, 57 },
        .kv_len = 4,
        .page_table = &pages,
        .max_pages_total = fx.num_pages,
    };
    var big_batch = try packer.pack(a, big_geo, &.{big_req}, max_metal_buf);
    defer big_batch.deinit(a);
    const logits = try a.alloc(f32, @as(usize, big_batch.row_count) * fx.geo.vocab);
    defer a.free(logits);
    try std.testing.expectError(error.GeometryMismatch, dispatch.evalBatch(a, &w, &pool, &big_batch, .{}, logits));

    const ok_req: packer.RequestSpec = .{
        .request_id = 2,
        .slot = 0,
        .anchor_token = 3,
        .draft_tokens = &.{ 4, 5 },
        .kv_len = 4,
        .page_table = &pages,
        .max_pages_total = fx.num_pages,
    };
    var ok_batch = try packer.pack(a, fx.geo, &.{ok_req}, max_metal_buf);
    defer ok_batch.deinit(a);
    var alt_pool = pool;
    alt_pool.geo.page_tokens = 2;
    alt_pool.num_pages = fx.num_pages * 2;
    try std.testing.expectError(error.GeometryMismatch, dispatch.evalBatch(a, &w, &alt_pool, &ok_batch, .{}, logits));

    try dispatch.evalBatch(a, &w, &pool, &ok_batch, .{}, logits);
}
