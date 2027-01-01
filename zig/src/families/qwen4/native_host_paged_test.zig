//! Qwen4 paged host admission, prefix reuse and asynchronous failure tests.
const std = @import("std");
const helpers = @import("native_host_test.zig");
const t = helpers.t;
const a = helpers.a;
const Api = helpers.Api;
const L = helpers.L;
const fixture = helpers.fixture;
const admission = helpers.admission;
const P = helpers.P;
const PV = helpers.PV;
const Box = helpers.Box;

test "Qwen4 native host: paged decision readouts refuse before engine attachment" {
    var f = try fixture.Fixture.openWithConfig(@embedFile("fixtures/paged-dense.json"));
    defer f.close();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    defer a.free(path);
    const H = @import("native_host.zig").Host(PV, Api, L);
    var problem: @import("config.zig").Problem = .{};
    const o: Api.Open = .{ .dir = path, .model_type = "qwen4", .context = 512, .lanes = 1, .device = 1, .lanes_fixed = true, .drafts = false, .prompt_cache_gib = 0 };
    try t.expectError(error.UnsupportedQwen4, H.open(a, std.testing.io, o, &problem));
    try t.expectEqualStrings("TF_QWEN4_KV_PAGES cannot be combined with decision readouts", problem.name());
    try t.expect(PV.live == null);
}

const CountedReply = struct {
    done: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    tokens: std.atomic.Value(u32) = .init(0),
    terminals: std.atomic.Value(u32) = .init(0),
    duplicate_terminal: std.atomic.Value(bool) = .init(false),

    fn event(ptr: *anyopaque, _: Api.Id, value: *const Api.Event) void {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        switch (value.*) {
            .tokens => |ids| _ = self.tokens.fetchAdd(@intCast(ids.len), .acq_rel),
            .finished => |result| {
                self.failed.store(result.reason == .failed, .release);
                if (self.terminals.fetchAdd(1, .acq_rel) != 0) self.duplicate_terminal.store(true, .release);
                self.done.store(true, .release);
            },
            else => {},
        }
    }

    fn wait(self: *@This()) !void {
        const deadline = std.Io.Timestamp.now(std.testing.io, .awake).addDuration(.fromSeconds(20));
        while (!self.done.load(.acquire)) {
            if (std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds > deadline.nanoseconds) return error.Qwen4HostTestTimeout;
            try std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake);
        }
        try t.expect(!self.failed.load(.acquire));
        try t.expectEqual(@as(u32, 1), self.terminals.load(.acquire));
        try t.expect(!self.duplicate_terminal.load(.acquire));
    }
};

test "Qwen4 native host: paged requests reuse full and intermediate exact prefixes" {
    var diagnostic_stage: []const u8 = "open host";
    defer if (diagnostic_stage.len != 0) std.debug.print("R16 exact-prefix test stopped at: {s}\n", .{diagnostic_stage});
    var case_fixture = try fixture.Fixture.openWithConfig(@embedFile("fixtures/paged-dense.json"));
    defer case_fixture.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const case_path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{case_fixture.tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    var confidential_problem: @import("config.zig").Problem = .{};
    try t.expectError(error.UnsupportedQwen4, H.open(a, std.testing.io, .{ .dir = case_path, .model_type = "qwen4", .device = 1, .context = 768, .lanes = 2, .lanes_fixed = true, .drafts = false, .prompt_cache_gib = 0.01, .confidential_keep_seconds = 60 }, &confidential_problem));
    try t.expectEqualStrings("TF_QWEN4_KV_PAGES prefix caching does not support --confidential-keep-seconds", confidential_problem.name());
    var problem: @import("config.zig").Problem = .{};
    const opened = try H.open(a, std.testing.io, .{ .dir = case_path, .model_type = "qwen4", .device = 1, .context = 768, .lanes = 2, .lanes_fixed = true, .drafts = false, .prompt_cache_gib = 0.01 }, &problem);
    defer opened.close(opened.ctx);
    const host: *H = @ptrCast(@alignCast(opened.ctx));
    try t.expect(host.e.?.plan.paged);
    const census_before_readout = host.e.?.pages.?.pool.census();
    var readout_logits: [1]u16 = .{0};
    const readout: L.readout.Spec = .{ .question_spans = &.{.{ 0, 1 }}, .question_types = &.{1}, .option_spans = &.{.{ 1, 2 }}, .option_question = &.{0}, .logits = &readout_logits };
    var readout_stream = try L.Stream.init(a, .{ .id = "paged-readout-refusal", .prompt = &.{ 1, 2 }, .max_new = 0, .readout = &readout });
    defer readout_stream.deinit(a);
    try t.expectError(error.ReadoutsUnsupported, host.adapter.acquire(&readout_stream));
    try t.expectEqualDeep(census_before_readout, host.e.?.pages.?.pool.census());

    try t.expect(opened.engine.info().prompt_cache);
    try t.expect(!host.host.keep_reply);
    try t.expect(opened.engine.info().cache_salt);
    try t.expect(host.host.cache == null);
    try t.expect(host.host.disk.shared != null);
    try t.expectEqual(host.adapter.prefix.?.namespace, host.host.disk.shared_namespace);
    try t.expect(host.host.share_store != null and host.host.share_store.?.salted);
    try t.expect(host.host.info_.admit != null and host.host.info_.ledger == null);
    try t.expect(host.host.kv != null and host.host.kv.?.pool != null);
    try t.expect(host.e.?.pages.?.pool.host != null and host.e.?.pages.?.pool.ledger != null);
    try t.expectEqual(host.e.?.plan.page_fixed_bytes, host.host.kv.?.standing.each);
    try t.expectEqual(@as(u32, 2), host.host.kv.?.standing.streams);
    const capacity = opened.engine.info().prompt_cache_capacity.?;
    const snap_pages = try std.math.divCeil(u64, host.e.?.plan.prefix_snapshot_bytes, @intCast(host.e.?.plan.page_bytes));
    const checkpoint_pages = try std.math.add(u64, snap_pages, 1);
    const minimum = try std.math.mul(u64, checkpoint_pages, @intCast(host.e.?.plan.page_bytes));
    try t.expectEqual(minimum, capacity.minimum_state_bytes);
    const admit = host.host.info_.admit.?;
    const admission_prompt: [32]u32 = @splat(1);
    const admission_request: Api.Request = .{ .prompt = &admission_prompt, .max_tokens = 6, .prefix_policy = .enabled };
    const need = admit.request_need.?(admit.ctx, &admission_request);
    try t.expectEqual(host.e.?.pages.?.pool_layout.pages(38), need.one.n);
    try t.expect(admit.request_fits.?(admit.ctx, &admission_request));

    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast(i % 29);
    const request: Api.Request = .{ .prompt = tokens[0..512], .max_tokens = 6, .history_len = 512, .drafts = false, .prefix_policy = .enabled };
    var first: Box = .{};
    try opened.engine.submit(1, &request, .{ .ctx = &first, .event = Box.event });
    diagnostic_stage = "first paged request completion";
    try first.wait();
    try t.expectEqual(@as(usize, 6), first.count);
    const cached_need = admit.request_need.?(admit.ctx, &request);
    diagnostic_stage = "cached request page count";
    if (cached_need.one.n != host.e.?.pages.?.pool_layout.pages(518) - 1)
        std.debug.print("R16 exact-prefix cached need: got={d} expected={d}\n", .{ cached_need.one.n, host.e.?.pages.?.pool_layout.pages(518) - 1 });
    try t.expectEqual(host.e.?.pages.?.pool_layout.pages(518) - 1, cached_need.one.n);
    diagnostic_stage = "cached request fit";
    if (!admit.request_fits.?(admit.ctx, &request)) std.debug.print("R16 exact-prefix feasibility returned false\n", .{});
    try t.expect(admit.request_fits.?(admit.ctx, &request));
    const prefix_admission = host.adapter.prefix.?.admission(&request);
    diagnostic_stage = "cached prefix ownership counts";
    if (prefix_admission.reusable == 0 or prefix_admission.reusable != prefix_admission.reclaimable_prefix)
        std.debug.print("R16 exact-prefix identity: reusable={d} reclaimable={d}\n", .{ prefix_admission.reusable, prefix_admission.reclaimable_prefix });
    try t.expect(prefix_admission.reusable > 0);
    try t.expectEqual(prefix_admission.reusable, prefix_admission.reclaimable_prefix);
    diagnostic_stage = "cached prefix total-page fit oracle";
    try t.expectEqual(
        host.e.?.pages.?.pool_layout.pages(518),
        admission.requestPagesForFit(host.e.?.pages.?.pool_layout, 518, prefix_admission.reusable, prefix_admission.reclaimable_prefix),
    );
    const pool_metrics = host.host.load.pool.?;
    const state_pages = @as(u64, @intCast(host.e.?.plan.state_run_pages)) * host.e.?.o.streams;
    const token_capacity_pages = @as(u64, @intCast(host.e.?.plan.page_count)) - state_pages;
    diagnostic_stage = "aggregate physical capacity metric";
    try t.expectEqual(token_capacity_pages * host.e.?.plan.page_tokens, pool_metrics.capacity);
    diagnostic_stage = "effective single-request capacity metric";
    try t.expectEqual(
        admission.effectiveSingleRequestTokens(host.e.?.o.capacity, @intCast(token_capacity_pages), host.e.?.plan.page_tokens),
        pool_metrics.effective_single_request_tokens.?,
    );
    diagnostic_stage = "physical total-page metric";
    try t.expectEqual(@as(u64, @intCast(host.e.?.plan.page_count)), pool_metrics.physical_total_pages.?);
    diagnostic_stage = "standing state-page metric";
    try t.expectEqual(state_pages, pool_metrics.standing_state_pages.?);
    diagnostic_stage = "standing state useful-bytes metric";
    try t.expectEqual(host.e.?.plan.state_useful_bytes_per_lane, pool_metrics.standing_state_useful_bytes_per_lane.?);
    diagnostic_stage = "standing state allocated-bytes metric";
    try t.expectEqual(@as(u64, @intCast(host.e.?.plan.state_run_pages)) * host.e.?.plan.page_bytes, pool_metrics.standing_state_allocated_bytes_per_lane.?);
    diagnostic_stage = "standing state padding-bytes metric";
    try t.expectEqual(pool_metrics.standing_state_allocated_bytes_per_lane.? - pool_metrics.standing_state_useful_bytes_per_lane.?, pool_metrics.standing_state_padding_bytes_per_lane.?);
    diagnostic_stage = "standing state frame-count metric";
    try t.expectEqual(@as(u64, @intCast(host.e.?.o.window + 2)), pool_metrics.standing_state_frames_per_lane.?);
    diagnostic_stage = "standing state lane-count metric";
    try t.expectEqual(@as(u64, @intCast(host.e.?.o.streams)), pool_metrics.standing_state_lanes.?);
    diagnostic_stage = "host metadata lower-bound metric";
    try t.expectEqual(host.e.?.plan.host_metadata_lower_bound_bytes, pool_metrics.host_metadata_lower_bound_bytes.?);
    diagnostic_stage = "dynamic radix metadata metric";
    try t.expect(pool_metrics.dynamic_radix_metadata_bytes.? > 0);
    diagnostic_stage = "dynamic page-list metric";
    var page_list_bytes: usize = 0;
    for (host.e.?.pages.?.leases, host.e.?.pages.?.frame_leases) |request_lease, state_lease| {
        page_list_bytes = try std.math.add(usize, page_list_bytes, try std.math.mul(usize, request_lease.ids.capacity, @sizeOf(u32)));
        page_list_bytes = try std.math.add(usize, page_list_bytes, try std.math.mul(usize, state_lease.ids.capacity, @sizeOf(u32)));
    }
    try t.expectEqual(std.math.cast(u64, page_list_bytes), pool_metrics.dynamic_page_list_bytes);
    diagnostic_stage = "retirement capacity metric";
    try t.expect(pool_metrics.retirement_capacity_bytes != null);
    diagnostic_stage = "sampled retained upload-source metric";
    try t.expectEqual(@as(?u64, null), pool_metrics.sampled_retained_upload_source_pinned_bytes);
    diagnostic_stage = "prefix cache target metric";
    try t.expectEqual(@as(u64, @intCast(host.e.?.plan.prefix_pages)), pool_metrics.cache_target_pages.?);
    diagnostic_stage = "host metadata presence metric";
    try t.expect(pool_metrics.host_metadata_lower_bound_bytes.? > 0);
    diagnostic_stage = "snapshot page metric";
    try t.expect(pool_metrics.snapshot_pages.? > 0);
    diagnostic_stage = "active token-page metric";
    try t.expectEqual(@as(u64, 0), pool_metrics.active_token_pages.?);
    const cache_status = host.host.st.cache_status.?;
    diagnostic_stage = "paged pool metrics";
    try t.expect(cache_status.states > 0 and cache_status.bytes > 0 and cache_status.budget_bytes > 0);

    var inspect: Api.ImprintAsk = .{ .op = .where, .prompt = tokens[0..512] };
    try t.expect(opened.engine.imprintAsk(&inspect));
    try t.expect(inspect.wait(std.testing.io, 1000));
    try t.expectEqual(@as(u32, 256), inspect.out.ram);
    var unsupported_identity: Api.ImprintAsk = .{
        .op = .where,
        .prompt = tokens[0..512],
        .raw_prompt = tokens[0..512],
        .prompt_logprobs = true,
    };
    try t.expect(opened.engine.imprintAsk(&unsupported_identity));
    try t.expect(unsupported_identity.wait(std.testing.io, 1000));
    try t.expectEqual(@as(u32, 0), unsupported_identity.out.ram);
    try t.expectEqual(@as(u32, 512), unsupported_identity.out.tokens);
    diagnostic_stage = "unqualified identity imprint";

    const message_starts = [_]u32{ 128, 384 };
    const salted_cache_key = try Api.cache_salt_key.salted(a, tokens[0..512], 0x6453);
    defer a.free(salted_cache_key);
    var salted_request = request;
    salted_request.salted = true;
    salted_request.cache_salt = 0x6453;
    salted_request.cache_key = salted_cache_key;
    salted_request.message_starts = &message_starts;
    var salted_first: Box = .{};
    try opened.engine.submit(9, &salted_request, .{ .ctx = &salted_first, .event = Box.event });
    try salted_first.wait();
    try t.expectEqual(@as(u32, 0), salted_first.cached);
    var salted_second: Box = .{};
    try opened.engine.submit(10, &salted_request, .{ .ctx = &salted_second, .event = Box.event });
    try salted_second.wait();
    diagnostic_stage = "salted prefix reuse";
    try t.expectEqual(@as(u32, 256), salted_second.cached);
    try t.expectEqualSlices(u32, salted_first.tokens[0..salted_first.count], salted_second.tokens[0..salted_second.count]);
    var salted_inspect: Api.ImprintAsk = .{
        .op = .where,
        .prompt = salted_cache_key,
        .raw_prompt = tokens[0..512],
        .message_starts = &message_starts,
        .salt = 0x6453,
    };
    try t.expect(opened.engine.imprintAsk(&salted_inspect));
    try t.expect(salted_inspect.wait(std.testing.io, 1000));
    // Radix leaves one prompt row for the forward pass; the 640-row query below proves the 512-row snapshot is reused.
    try t.expectEqual(@as(u32, 256), salted_inspect.out.ram);
    const wrong_key = try Api.cache_salt_key.salted(a, tokens[0..512], 0x6454);
    defer a.free(wrong_key);
    var wrong_salt: Api.ImprintAsk = .{
        .op = .where,
        .prompt = wrong_key,
        .raw_prompt = tokens[0..512],
        .message_starts = &message_starts,
        .salt = 0x6454,
    };
    try t.expect(opened.engine.imprintAsk(&wrong_salt));
    try t.expect(wrong_salt.wait(std.testing.io, 1000));
    try t.expectEqual(@as(u32, 0), wrong_salt.out.ram);
    var other_request = salted_request;
    other_request.cache_salt = 0x6454;
    other_request.cache_key = wrong_key;
    var other: Box = .{};
    try opened.engine.submit(11, &other_request, .{ .ctx = &other, .event = Box.event });
    try other.wait();
    try t.expectEqual(@as(u32, 0), other.cached);
    try t.expectEqualSlices(u32, salted_first.tokens[0..salted_first.count], other.tokens[0..other.count]);
    var other_forget: Api.ImprintAsk = .{
        .op = .forget_one,
        .prompt = wrong_key[0..256],
        .raw_prompt = tokens[0..256],
        .salt = 0x6454,
    };
    try t.expect(opened.engine.imprintAsk(&other_forget));
    try t.expect(other_forget.wait(std.testing.io, 1000));
    try t.expect(other_forget.failed == null and other_forget.dropped > 0);
    const current_prefix = host.adapter.prefix.?;
    try t.expectEqual(Api.prompt_radix.support.metadataBytes(&current_prefix.store), host.host.load.pool.?.dynamic_radix_metadata_bytes.?);
    var after_other_forget: Api.ImprintAsk = .{ .op = .where, .prompt = wrong_key, .raw_prompt = tokens[0..512], .salt = 0x6454 };
    try t.expect(opened.engine.imprintAsk(&after_other_forget));
    try t.expect(after_other_forget.wait(std.testing.io, 1000));
    try t.expectEqual(@as(u32, 0), after_other_forget.out.ram);
    var preserved_salt: Api.ImprintAsk = .{ .op = .where, .prompt = salted_cache_key, .raw_prompt = tokens[0..512], .salt = 0x6453 };
    try t.expect(opened.engine.imprintAsk(&preserved_salt));
    try t.expect(preserved_salt.wait(std.testing.io, 1000));
    try t.expectEqual(@as(u32, 256), preserved_salt.out.ram);
    var spanned_inspect: Api.ImprintAsk = .{
        .op = .where,
        .prompt = salted_cache_key,
        .raw_prompt = tokens[0..512],
        .message_starts = &message_starts,
        .salt = 0x6453,
        .spans = &.{.{ 500, 512 }},
    };
    try t.expect(opened.engine.imprintAsk(&spanned_inspect));
    try t.expect(spanned_inspect.wait(std.testing.io, 1000));
    try t.expectEqual(@as(u32, 0), spanned_inspect.out.ram);
    const snaps_before_forget = host.adapter.prefix.?.store.tree.snaps;
    try t.expect(snaps_before_forget > 0);
    var forget: Api.ImprintAsk = .{ .op = .forget };
    try t.expect(opened.engine.imprintAsk(&forget));
    try t.expect(forget.wait(std.testing.io, 1000));
    try t.expectEqual(@as(u64, 0), forget.freed);
    try t.expectEqual(snaps_before_forget, host.adapter.prefix.?.store.tree.snaps);

    var resumed: Box = .{};
    try opened.engine.submit(2, &request, .{ .ctx = &resumed, .event = Box.event });
    try resumed.wait();
    // Restored states leave one radix row; partial extension proves the page-aligned final state remains retained.
    try t.expectEqual(@as(u32, 256), resumed.cached);
    try t.expectEqualSlices(u32, first.tokens[0..first.count], resumed.tokens[0..resumed.count]);
    diagnostic_stage = "resumed prefix output";

    var longer_request = request;
    longer_request.prompt = tokens[0..640];
    longer_request.history_len = 640;
    var longer: Box = .{};
    try opened.engine.submit(7, &longer_request, .{ .ctx = &longer, .event = Box.event });
    try longer.wait();
    try t.expectEqual(@as(u32, 512), longer.cached);
    var longer_cold_request = longer_request;
    longer_cold_request.untaught = true;
    var longer_cold: Box = .{};
    try opened.engine.submit(8, &longer_cold_request, .{ .ctx = &longer_cold, .event = Box.event });
    try longer_cold.wait();
    try t.expectEqual(@as(u32, 0), longer_cold.cached);
    try t.expectEqualSlices(u32, longer.tokens[0..longer.count], longer_cold.tokens[0..longer_cold.count]);
    diagnostic_stage = "longer cached prompt output";

    var miss_tokens = tokens;
    miss_tokens[511] = (miss_tokens[511] + 1) % 29;
    var miss_request = request;
    miss_request.prompt = miss_tokens[0..512];
    var miss: Box = .{};
    try opened.engine.submit(3, &miss_request, .{ .ctx = &miss, .event = Box.event });
    try miss.wait();
    try t.expectEqual(@as(u32, 256), miss.cached);
    var miss_cold_request = miss_request;
    miss_cold_request.untaught = true;
    var miss_cold: Box = .{};
    try opened.engine.submit(4, &miss_cold_request, .{ .ctx = &miss_cold, .event = Box.event });
    try miss_cold.wait();
    try t.expectEqual(@as(u32, 0), miss_cold.cached);
    try t.expectEqualSlices(u32, miss.tokens[0..miss.count], miss_cold.tokens[0..miss_cold.count]);
    diagnostic_stage = "near-prefix miss output";

    var concurrent_first: Box = .{};
    var concurrent_second: Box = .{};
    try opened.engine.submit(5, &request, .{ .ctx = &concurrent_first, .event = Box.event });
    try opened.engine.submit(6, &miss_request, .{ .ctx = &concurrent_second, .event = Box.event });
    try concurrent_first.wait();
    try concurrent_second.wait();
    try t.expectEqual(@as(u32, 256), concurrent_first.cached);
    try t.expectEqual(@as(u32, 256), concurrent_second.cached);
    try t.expectEqualSlices(u32, first.tokens[0..first.count], concurrent_first.tokens[0..concurrent_first.count]);
    try t.expectEqualSlices(u32, miss_cold.tokens[0..miss_cold.count], concurrent_second.tokens[0..concurrent_second.count]);
    diagnostic_stage = "concurrent prefix output";

    var flush: Api.ImprintAsk = .{ .op = .flush };
    try t.expect(opened.engine.imprintAsk(&flush));
    try t.expect(flush.wait(std.testing.io, 1000));
    try t.expect(flush.dropped > 0 and flush.ram_freed > 0);
    try t.expectEqual(@as(usize, 0), host.adapter.prefix.?.store.tree.snaps);
    try t.expectEqual(@as(u64, 0), host.host.st.cache_status.?.states);
    try t.expectEqual(@as(?u64, 0), host.host.load.pool.?.snapshot_pages);
    var after_flush: Api.ImprintAsk = .{ .op = .where, .prompt = tokens[0..512] };
    try t.expect(opened.engine.imprintAsk(&after_flush));
    try t.expect(after_flush.wait(std.testing.io, 1000));
    try t.expectEqual(@as(u32, 0), after_flush.out.ram);
    diagnostic_stage = "flush and cache status";

    // Whole-arena quarantine blocks the family callback from exposing a snapshot after an async failure.
    const policy = host.host.share_store.?.query_policy.?;
    const physical_before_quarantine = host.host.load.pool.?.physical_available_pages.?;
    host.e.?.fail();
    try t.expect(!host.e.?.pages.?.pool.fits(0));
    const quarantined_metrics = host.host.load.pool.?;
    try t.expect(quarantined_metrics.quarantined.?);
    try t.expectEqual(@as(u64, 0), quarantined_metrics.capacity);
    try t.expectEqual(@as(?u64, 0), quarantined_metrics.effective_single_request_tokens);
    try t.expectEqual(@as(u64, 0), quarantined_metrics.available);
    try t.expectEqual(@as(u64, 0), quarantined_metrics.reclaimable);
    try t.expectEqual(@as(u64, 0), quarantined_metrics.promised);
    try t.expectEqual(physical_before_quarantine, quarantined_metrics.physical_available_pages.?);
    try t.expect(physical_before_quarantine > 0);
    const failed_query = policy.query(policy.ctx, &inspect, host.host.disk.shared_namespace);
    try t.expect(failed_query == null);
    diagnostic_stage = "quarantine imprint refusal";
    diagnostic_stage = "";
}

test "Qwen4 paged acquisition reclaims its failed lease so a later attempt can proceed" {
    var case_fixture = try fixture.Fixture.openWithConfig(@embedFile("fixtures/paged-dense.json"));
    defer case_fixture.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const case_path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{case_fixture.tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    var problem: @import("config.zig").Problem = .{};
    const opened = try H.open(a, std.testing.io, .{
        .dir = case_path,
        .model_type = "qwen4",
        .device = 1,
        .context = 768,
        .lanes = 2,
        .lanes_fixed = true,
        .drafts = false,
        .prompt_cache_gib = 0,
    }, &problem);
    defer opened.close(opened.ctx);
    const host: *H = @ptrCast(@alignCast(opened.ctx));
    const pages = &host.e.?.pages.?.pool;
    const admit = host.host.info_.admit.?;
    const prompt: [32]u32 = @splat(1);
    const request: Api.Request = .{ .prompt = &prompt, .max_tokens = 700 };
    try t.expect(admit.request_fits.?(admit.ctx, &request));

    // Model a pool race after scheduler feasibility but before Qwen4's physical page promise.
    var blocker: @import("core").kv_pool.Lease = .{};
    try pages.promise(&blocker, pages.available());
    const promised_before = pages.census().promised;
    var stream = try L.Stream.init(a, .{ .id = "admission-race", .prompt = &prompt, .max_new = 700, .drafts = false });
    defer stream.deinit(a);
    try t.expectError(error.LaneMemory, host.adapter.acquire(&stream));
    try t.expectEqual(promised_before, pages.census().promised);
    for (host.e.?.slots) |slot| try t.expect(!slot.leased);
    for (host.adapter.lanes) |lane| try t.expect(lane.stream == null and lane.slot == null);

    pages.unpromise(&blocker);
    try t.expect(admit.request_fits.?(admit.ctx, &request));
    _ = try host.adapter.acquire(&stream);
    const backend = host.adapter.backend();
    const drains_before_paged_release = P.live.?.storage.drains;
    backend.vtable.release(backend.ptr, &stream);
    try t.expectEqual(drains_before_paged_release + 1, P.live.?.storage.drains);
    try t.expectEqual(@as(usize, 0), pages.census().promised);
    try t.expectEqual(@as(usize, host.e.?.plan.state_run_pages * host.e.?.o.streams), pages.census().leased);
    for (0..4) |_| {
        try t.expect(admit.request_fits.?(admit.ctx, &request));
        _ = try host.adapter.acquire(&stream);
        backend.vtable.release(backend.ptr, &stream);
        try t.expectEqual(@as(usize, 0), pages.census().promised);
        try t.expectEqual(@as(usize, host.e.?.plan.state_run_pages * host.e.?.o.streams), pages.census().leased);
    }
}

test "Qwen4 failed suffix reservation after prefix adoption cleans up for requeue" {
    var diagnostic_stage: []const u8 = "open host";
    defer if (diagnostic_stage.len != 0) std.debug.print("R16-01 suffix-reservation test stopped at: {s}\n", .{diagnostic_stage});
    var case_fixture = try fixture.Fixture.openWithConfig(@embedFile("fixtures/paged-dense.json"));
    defer case_fixture.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const case_path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{case_fixture.tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    var problem: @import("config.zig").Problem = .{};
    const opened = H.open(a, std.testing.io, .{
        .dir = case_path,
        .model_type = "qwen4",
        .device = 1,
        .context = 768,
        .lanes = 2,
        .lanes_fixed = true,
        .drafts = false,
        .prompt_cache_gib = 0.01,
    }, &problem) catch |err| {
        std.debug.print("R16-01 suffix-reservation test host open failed: {s} problem={s}\n", .{ @errorName(err), problem.name() });
        return err;
    };
    defer opened.close(opened.ctx);
    diagnostic_stage = "host open";
    const host: *H = @ptrCast(@alignCast(opened.ctx));
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast(i % 29);
    const request: Api.Request = .{ .prompt = &tokens, .max_tokens = 256, .history_len = tokens.len, .drafts = false, .prefix_policy = .enabled };
    var warm: CountedReply = .{};
    try opened.engine.submit(1, &request, .{ .ctx = &warm, .event = CountedReply.event });
    diagnostic_stage = "warm request submitted";
    try warm.wait();
    diagnostic_stage = "warm request complete";
    try t.expectEqual(@as(u32, 256), warm.tokens.load(.acquire));
    const prefix = host.adapter.prefix.?;
    try t.expect(prefix.store.tree.snaps > 0);
    try t.expect(prefix.admission(&request).reusable > 0);
    diagnostic_stage = "prefix cache verified";

    const pages = &host.e.?.pages.?.pool;
    // A simulated reader keeps cached pages physical while the failed suffix promise may evict metadata.
    var pinned: std.ArrayList(u32) = .empty;
    defer pinned.deinit(a);
    var nodes: std.ArrayList(@TypeOf(prefix.store.tree.root)) = .empty;
    defer nodes.deinit(a);
    try nodes.append(a, prefix.store.tree.root);
    while (nodes.pop()) |node| {
        for (node.pages) |id| if (std.mem.indexOfScalar(u32, pinned.items, id) == null) {
            try pinned.append(a, id);
            pages.retain(id);
        };
        if (node.entry) |entry| for (entry.parts) |part| for (part.ids) |id| if (std.mem.indexOfScalar(u32, pinned.items, id) == null) {
            try pinned.append(a, id);
            pages.retain(id);
        };
        for (node.tails.items) |entry| if (entry.tail) |tail| for (tail.ids) |id| if (std.mem.indexOfScalar(u32, pinned.items, id) == null) {
            try pinned.append(a, id);
            pages.retain(id);
        };
        try nodes.appendSlice(a, node.kids.items);
    }
    const cached_before_race = prefix.store.tree.snaps;
    var blocker: @import("core").kv_pool.Lease = .{};
    try pages.promise(&blocker, pages.available());
    const blocked_promises = pages.census().promised;
    diagnostic_stage = "all available pages promised";
    var stream = try L.Stream.init(a, .{ .id = "prefix-adoption-race", .prompt = &tokens, .max_new = 256, .drafts = false, .prefix_policy = .enabled });
    defer stream.deinit(a);
    if (host.adapter.acquire(&stream)) |_| {
        std.debug.print("R16-01 failed suffix reservation unexpectedly acquired a lane; promised={d} free={d} available={d}\n", .{ blocked_promises, pages.census().free, pages.available() });
        return error.Qwen4SuffixReservationUnexpectedSuccess;
    } else |err| {
        if (err != error.LaneMemory) std.debug.print("R16-01 failed suffix reservation returned {s}, expected LaneMemory\n", .{@errorName(err)});
        try t.expect(err == error.LaneMemory);
    }
    diagnostic_stage = "suffix reservation refused and rolled back";
    try t.expectEqual(blocked_promises, pages.census().promised);
    for (host.e.?.slots) |slot| try t.expect(!slot.leased);
    for (host.adapter.lanes) |lane| try t.expect(lane.stream == null and lane.slot == null);
    for (host.e.?.pages.?.leases) |lease| try t.expectEqual(@as(usize, 0), lease.ids.items.len);
    try t.expectEqual(cached_before_race, prefix.store.tree.snaps);

    pages.unpromise(&blocker);
    for (pinned.items) |id| pages.release(id);
    pinned.clearRetainingCapacity();
    const requeued = try host.adapter.acquire(&stream);
    diagnostic_stage = "prefix request readmitted after pressure release";
    try t.expect(requeued.slot.?.state.pos > 0);
    const backend = host.adapter.backend();
    backend.vtable.release(backend.ptr, &stream);
    try t.expectEqual(@as(usize, 0), pages.census().promised);
    try t.expect(host.e.?.healthy());

    // A later pressure reclaim evicts idle entries, proving the failed adoption left the cache healthy.
    try t.expect(prefix.store.tree.snaps > 0);
    try t.expect(!pages.reclaim(pages.total()));
    try t.expectEqual(@as(usize, 0), prefix.store.tree.snaps);
    diagnostic_stage = "cache reclaim verified";
    try t.expectEqual(@as(u32, 1), warm.terminals.load(.acquire));
    try t.expect(!warm.duplicate_terminal.load(.acquire));
    diagnostic_stage = "";
}
