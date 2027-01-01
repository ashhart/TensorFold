//! The Qwen4 lane host automatically requeues and readmits a submitted paged request after pool pressure lifts.
const std = @import("std");
const helpers = @import("native_host_test.zig");
const t = helpers.t;
const a = helpers.a;
const Api = helpers.Api;
const L = helpers.L;
const fixture = helpers.fixture;
const P = helpers.P;
const Pool = @import("core").kv_pool.Pool;
const Lease = @import("core").kv_pool.Lease;
const Notify = @import("core").kv_pool.Notify;
const Radix = @import("engine_api").prompt_radix;

const H = @import("native_host.zig").Host(P, Api, L);

const Lifecycle = struct {
    prefilled: std.atomic.Value(bool) = .init(false),
    first_token: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    terminal_count: std.atomic.Value(u32) = .init(0),
    reason: std.atomic.Value(u8) = .init(0xff),
    cached_rows: std.atomic.Value(u32) = .init(0),
    pause_first_token: bool = false,
    pause_after_first_token: bool = false,
    callback_waiting: std.atomic.Value(bool) = .init(false),
    resume_callback: std.atomic.Value(bool) = .init(false),
    held_after_first_token: std.atomic.Value(bool) = .init(false),
    resume_after_first_token: std.atomic.Value(bool) = .init(false),
    callback_paused: std.atomic.Value(bool) = .init(false),
    callback_timeout: std.atomic.Value(bool) = .init(false),
    overflow: std.atomic.Value(bool) = .init(false),
    tokens: [1024]u32 = undefined,
    count: usize = 0,

    fn event(ptr: *anyopaque, _: Api.Id, event_value: *const Api.Event) void {
        const self: *Lifecycle = @ptrCast(@alignCast(ptr));
        switch (event_value.*) {
            .prefilled => |cached| {
                self.cached_rows.store(cached, .release);
                self.prefilled.store(true, .release);
            },
            .tokens => |ids| {
                if (self.count + ids.len > self.tokens.len) {
                    self.overflow.store(true, .release);
                    return;
                }
                @memcpy(self.tokens[self.count..][0..ids.len], ids);
                self.count += ids.len;
                self.first_token.store(true, .release);
                const first_pause = self.pause_first_token and !self.callback_paused.swap(true, .acq_rel);
                if (first_pause) {
                    self.callback_waiting.store(true, .release);
                    self.waitForResume(&self.resume_callback);
                } else if (self.pause_after_first_token and self.callback_paused.load(.acquire)) {
                    self.held_after_first_token.store(true, .release);
                    self.waitForResume(&self.resume_after_first_token);
                }
            },
            .finished => |result| {
                self.reason.store(@intCast(@backingInt(result.reason)), .release);
                _ = self.terminal_count.fetchAdd(1, .acq_rel);
                self.done.store(true, .release);
            },
            else => {},
        }
    }

    fn waitForResume(self: *@This(), resume_flag: *const std.atomic.Value(bool)) void {
        const deadline = std.Io.Timestamp.now(t.io, .awake).addDuration(.fromSeconds(20));
        while (!resume_flag.load(.acquire)) {
            if (std.Io.Timestamp.now(t.io, .awake).nanoseconds > deadline.nanoseconds) {
                self.callback_timeout.store(true, .release);
                break;
            }
            std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn waitFor(self: *Lifecycle, field: *const std.atomic.Value(bool)) !void {
        const deadline = std.Io.Timestamp.now(t.io, .awake).addDuration(.fromSeconds(20));
        while (!field.load(.acquire)) {
            if (self.done.load(.acquire)) return error.RequestFinishedTooEarly;
            if (std.Io.Timestamp.now(t.io, .awake).nanoseconds > deadline.nanoseconds) return error.Qwen4HostTestTimeout;
            try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
        }
    }

    fn waitDone(self: *Lifecycle) !void {
        const deadline = std.Io.Timestamp.now(t.io, .awake).addDuration(.fromSeconds(20));
        while (!self.done.load(.acquire)) {
            if (std.Io.Timestamp.now(t.io, .awake).nanoseconds > deadline.nanoseconds) return error.Qwen4HostTestTimeout;
            try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
        }
    }

    fn expectReason(self: *const Lifecycle, expected: Api.Reason) !void {
        try t.expectEqual(@as(u8, @intCast(@backingInt(expected))), self.reason.load(.acquire));
        try t.expectEqual(@as(u32, 1), self.terminal_count.load(.acquire));
        try t.expect(!self.overflow.load(.acquire));
        try t.expect(!self.callback_timeout.load(.acquire));
    }
};

const AdmissionGate = struct {
    pool: *Pool,
    store: *Radix.Store,
    blocker: Lease = .{},
    armed: std.atomic.Value(bool) = .init(true),
    planted: std.atomic.Value(bool) = .init(false),
    failed_to_plant: std.atomic.Value(bool) = .init(false),
    release_requested: std.atomic.Value(bool) = .init(false),
    released: std.atomic.Value(bool) = .init(false),
    callbacks: std.atomic.Value(u32) = .init(0),
    available_on_callback: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),
    available_after_plant: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),
    hits_before: u64,
    matched_prefix: std.atomic.Value(bool) = .init(false),
    pin_held: std.atomic.Value(bool) = .init(false),
    pool_previous: Notify,
    previous: Radix.Observer,

    fn pinTree(node: *Radix.Node) void {
        node.pins += 1;
        for (node.kids.items) |child| pinTree(child);
    }

    fn unpinTree(node: *Radix.Node) void {
        std.debug.assert(node.pins > 0);
        node.pins -= 1;
        for (node.kids.items) |child| unpinTree(child);
    }

    fn changed(ctx: *anyopaque, store: *const Radix.Store) void {
        const gate: *@This() = @ptrCast(@alignCast(ctx));
        gate.previous.call(gate.previous.ctx, store);
        _ = gate.callbacks.fetchAdd(1, .acq_rel);
        if (store.tree.counts.hits <= gate.hits_before or !gate.armed.swap(false, .acq_rel)) return;
        gate.matched_prefix.store(true, .release);
        // Keep every cached branch intact while pressure is planted and the request is requeued.
        pinTree(gate.store.tree.root);
        gate.pin_held.store(true, .release);
        // Store.begin runs after host feasibility and before the adapter reserves the suffix pages.
        const reserve = gate.pool.available();
        gate.available_on_callback.store(reserve, .release);
        if (reserve == 0) {
            gate.failed_to_plant.store(true, .release);
            return;
        }
        // Reclaim to satisfy the ledger, then promise reclaimed pages too while the matched node stays pinned.
        var remaining = reserve;
        var attempts: usize = 0;
        while (remaining > 0 and attempts < gate.pool.total()) : (attempts += 1) {
            gate.pool.promise(&gate.blocker, remaining) catch {
                gate.failed_to_plant.store(true, .release);
                return;
            };
            remaining = gate.pool.available();
        }
        if (remaining != 0) {
            gate.failed_to_plant.store(true, .release);
            return;
        }
        gate.available_after_plant.store(gate.pool.available(), .release);
        gate.planted.store(true, .release);
    }

    fn poolChanged(ctx: *anyopaque, pool: *const Pool) void {
        const gate: *@This() = @ptrCast(@alignCast(ctx));
        gate.pool_previous.call(gate.pool_previous.ctx, pool);
        if (!gate.release_requested.load(.acquire) or gate.released.swap(true, .acq_rel)) return;
        if (gate.pin_held.swap(false, .acq_rel)) unpinTree(gate.store.tree.root);
        gate.pool.unpromise(&gate.blocker);
    }
};

fn requeued(host: *H) u64 {
    host.host.lock();
    defer host.host.unlock();
    return host.host.load.requeued;
}

fn waitForRequeues(host: *H, count: u64) !void {
    const deadline = std.Io.Timestamp.now(t.io, .awake).addDuration(.fromSeconds(20));
    while (requeued(host) < count) {
        if (std.Io.Timestamp.now(t.io, .awake).nanoseconds > deadline.nanoseconds) {
            std.debug.print("R16-02 timeout waiting for requeue: want={d} got={d}\n", .{ count, requeued(host) });
            return error.Qwen4HostTestTimeout;
        }
        try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
    }
}

test "Qwen4 paged host automatically requeues, readmits and completes exactly once after pool pressure" {
    var case_fixture = try fixture.Fixture.openWithConfig(@embedFile("fixtures/paged-dense.json"));
    defer case_fixture.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const case_path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{case_fixture.tmp.sub_path});
    var problem: @import("config.zig").Problem = .{};
    const opened = try H.open(a, t.io, .{
        .dir = case_path,
        .model_type = "qwen4",
        .device = 1,
        .context = 768,
        .lanes = 2,
        .lanes_fixed = true,
        .drafts = false,
        .prompt_cache_gib = 0.01,
    }, &problem);
    defer opened.close(opened.ctx);
    const host: *H = @ptrCast(@alignCast(opened.ctx));
    const pool = &host.e.?.pages.?.pool;

    var target_prompt: [512]u32 = undefined;
    for (&target_prompt, 0..) |*token, i| token.* = @intCast(i % 29);
    const target_request: Api.Request = .{
        .prompt = &target_prompt,
        .max_tokens = 6,
        .history_len = target_prompt.len,
        .drafts = false,
        .untaught = false,
        .prefix_policy = .enabled,
    };

    var reference: Lifecycle = .{};
    try opened.engine.submit(1, &target_request, .{ .ctx = &reference, .event = Lifecycle.event });
    try reference.waitDone();
    try reference.expectReason(.length);
    try t.expectEqual(@as(usize, 6), reference.count);
    const prefix = host.adapter.prefix.?;
    const reusable = prefix.admission(&target_request).reusable;
    try t.expect(reusable > 0); // the next submitted request has a real cached page to adopt
    const target_query: Radix.Query = .{
        .key = &target_prompt,
        .prompt_len = @intCast(target_prompt.len),
        .namespace = prefix.namespace,
        .prefilled = @intCast(target_prompt.len),
    };
    try t.expect(prefix.store.find(target_query) != null);

    const effective = host.host.load.pool.?.effective_single_request_tokens.?;
    const admit = host.host.info_.admit.?;
    try t.expect(admit.request_fits.?(admit.ctx, &target_request));
    const anchor_max: u32 = 128;
    try t.expect(effective >= 160);
    var anchor: Lifecycle = .{ .pause_first_token = true, .pause_after_first_token = true };
    defer {
        anchor.resume_callback.store(true, .release);
        anchor.resume_after_first_token.store(true, .release);
    }
    var anchor_prompt: [32]u32 = undefined;
    for (&anchor_prompt, 0..) |*token, i| token.* = @intCast((i * 11 + 5) % 29);
    const anchor_request: Api.Request = .{
        .prompt = &anchor_prompt,
        .max_tokens = anchor_max,
        .history_len = anchor_prompt.len,
        .drafts = false,
        .untaught = true,
        .prefix_policy = .disabled,
    };
    try opened.engine.submit(2, &anchor_request, .{ .ctx = &anchor, .event = Lifecycle.event });
    try anchor.waitFor(&anchor.callback_waiting);
    std.debug.print("R16-02 anchor callback is holding the host worker at a known live-stream boundary\n", .{});

    const previous_observer = prefix.store.observer.?;
    const previous_pool_notify = pool.notify.?;
    var gate: AdmissionGate = .{
        .pool = pool,
        .store = &prefix.store,
        .hits_before = prefix.store.tree.counts.hits,
        .pool_previous = previous_pool_notify,
        .previous = previous_observer,
    };
    prefix.store.observer = .{ .ctx = &gate, .call = AdmissionGate.changed };
    pool.notify = .{ .ctx = &gate, .call = AdmissionGate.poolChanged };
    defer {
        gate.release_requested.store(true, .release);
        anchor.resume_callback.store(true, .release);
        if (host.started) {
            host.host.stop();
            host.started = false;
        }
        pool.notify = previous_pool_notify;
        prefix.store.observer = previous_observer;
        if (gate.pin_held.swap(false, .acq_rel)) AdmissionGate.unpinTree(gate.store.tree.root);
        pool.finish(&gate.blocker);
    }
    var target: Lifecycle = .{};
    try opened.engine.submit(3, &target_request, .{ .ctx = &target, .event = Lifecycle.event });
    anchor.resume_callback.store(true, .release);

    waitForRequeues(host, 1) catch |err| {
        std.debug.print("R16-02 requeue timeout: callbacks={d} matched_prefix={} planted={} failed_to_plant={} available_on_callback={d} after_plant={d} blocker_promised={d} requeued={d} anchor_done={} target_done={} target_reason={d} target_prefilled={} target_first_token={} target_terminals={d}\n", .{
            gate.callbacks.load(.acquire),
            gate.matched_prefix.load(.acquire),
            gate.planted.load(.acquire),
            gate.failed_to_plant.load(.acquire),
            gate.available_on_callback.load(.acquire),
            gate.available_after_plant.load(.acquire),
            gate.blocker.promised,
            requeued(host),
            anchor.done.load(.acquire),
            target.done.load(.acquire),
            target.reason.load(.acquire),
            target.prefilled.load(.acquire),
            target.first_token.load(.acquire),
            target.terminal_count.load(.acquire),
        });
        return err;
    }; // the host itself failed lane admission and returned this request to its queue
    std.debug.print("R16-02 scheduler requeued target; matched_prefix={} planted={} failed_to_plant={} callbacks={d}\n", .{ gate.matched_prefix.load(.acquire), gate.planted.load(.acquire), gate.failed_to_plant.load(.acquire), gate.callbacks.load(.acquire) });
    try t.expect(gate.matched_prefix.load(.acquire));
    try t.expect(gate.planted.load(.acquire));
    try t.expect(!gate.failed_to_plant.load(.acquire));
    try t.expect(gate.blocker.promised > 0);
    try t.expectEqual(@as(u64, 1), requeued(host));
    try anchor.waitFor(&anchor.held_after_first_token);

    // Cancelling the anchor clears the admission cap; its pool cleanup releases pressure before the host retry.
    gate.release_requested.store(true, .release);
    opened.engine.cancel(2);
    anchor.resume_after_first_token.store(true, .release);
    try anchor.waitDone();
    try anchor.expectReason(.cancelled);
    try target.waitDone();
    try target.expectReason(.length);
    try t.expect(gate.released.load(.acquire));
    try t.expect(gate.callbacks.load(.acquire) >= 2);
    try t.expect(target.cached_rows.load(.acquire) >= reusable * host.e.?.plan.page_tokens);
    try t.expectEqual(@as(usize, 6), target.count);
    try t.expectEqualSlices(u32, reference.tokens[0..reference.count], target.tokens[0..target.count]);

    try t.expectEqual(@as(u64, 1), requeued(host));

    try t.expect(!pool.quarantined.load(.acquire));
    for (host.adapter.lanes) |lane| try t.expect(lane.stream == null and lane.slot == null);
    const census = pool.census();
    const standing = host.e.?.plan.state_run_pages * host.e.?.o.streams;
    try t.expectEqual(@as(usize, 0), census.promised);
    try t.expectEqual(@as(usize, 0), census.pending);
    try t.expectEqual(standing, census.leased);
    try t.expectEqual(pool.total() - standing, census.free + census.kept);
    std.debug.print("R16-02 host lifecycle receipt: requeues=1 target_cached={d} target_tokens={d} terminals=1/1/1 free={d} kept={d} leased={d} promised={d}\n", .{ target.cached_rows.load(.acquire), target.count, census.free, census.kept, census.leased, census.promised });
    try t.expectEqual(@as(u32, 1), reference.terminal_count.load(.acquire));
    try t.expectEqual(@as(u32, 1), anchor.terminal_count.load(.acquire));
    try t.expectEqual(@as(u32, 1), target.terminal_count.load(.acquire));
}
