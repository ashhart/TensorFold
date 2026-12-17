const std = @import("std");
const t = std.testing;
const knobs = @import("knobs.zig");
const store = @import("profile.zig");
const gate = @import("verify_gate.zig");
const dispatch = @import("dispatch.zig");
const gov = @import("governor.zig");
const fx = @import("autotune_test.zig");
const harness = @import("idle_scheduler_test.zig");
const Config = knobs.CandidateConfig;
const a = t.allocator;

fn options() !dispatch.Options {
    return .{ .enabled = true, .key = try fx.storeKey(), .hardware = fx.ada, .budget = .{
        .context_tokens = 8192,
        .resident_bytes = 1024,
        .kv_bytes_per_token = 1024,
        .scratch_bytes_per_token = 1024,
    } };
}

fn evidence() !dispatch.Evidence {
    const receipt = try gate.seal(&fx.ref_tokens, .fromFloats(&fx.ref_logits));
    return .{ .reference = receipt, .candidate = receipt, .reference_latency_ns = 10_000, .candidate_latency_ns = 9800 };
}

fn aliases() [2]Config {
    var legacy = Config.canonical;
    legacy.prefill_chunk = .c512;
    var extended = legacy;
    extended.backend_knobs = .{ .horizon = .{ .value = 4 } };
    return .{ legacy, extended };
}

fn refused(o: dispatch.Options, p: *store.Profile, pair: [2]Config) !void {
    for (pair) |cfg| {
        try t.expect(p.isBlacklisted(try cfg.id()));
        try t.expect(!dispatch.canTrial(o, p, cfg));
        try t.expectError(error.Blacklisted, dispatch.promote(a, o, p, cfg, try evidence()));
        const receipt = (try evidence()).reference.seal();
        try t.expectError(error.Blacklisted, p.promote(a, .{
            .id = try cfg.id(),
            .gain_bps = 500,
            .verified = true,
            .reference = receipt,
            .candidate = receipt,
        }));
        try t.expectEqual(.blacklisted, gov.skipReason(p, .cuda, .canonical, cfg).?);
    }
    try t.expectEqual(@as(usize, 0), p.winners.items.len);
    try t.expect(!dispatch.resolveKnobs(o, p).verified);
    var f: harness.Fake = .{};
    var s = try f.scheduler(p, &pair);
    try harness.drive(&s, &f);
    try t.expectEqual(@as(usize, 0), f.starts);
}

test "regression blacklist aliases refuse trials and promotion in both directions after reload" {
    const o = try options();
    const pair = aliases();
    for (0..2) |direction| for (0..512) |bit| {
        var p = store.Profile.init(o.key);
        defer p.deinit(a);
        _ = try dispatch.promote(a, o, &p, pair[1 - direction], try evidence());
        var drift = try evidence();
        drift.candidate_latency_ns = 0;
        const digest = if (bit < 256) &drift.candidate.token_digest else &drift.candidate.logit_digest;
        digest[(bit % 256) / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        try t.expectEqual(dispatch.Promotion.blacklisted, try dispatch.promote(a, o, &p, pair[direction], drift));
        try refused(o, &p, pair);
        const bytes = try p.encode(a);
        defer a.free(bytes);
        var loaded = (try store.decode(a, bytes, o.key)).hit;
        defer loaded.deinit(a);
        try refused(o, &loaded, pair);
        try t.expectEqual(dispatch.BlacklistEntry.of(o.key, try pair[0].id()).digest(), dispatch.BlacklistEntry.of(o.key, try pair[1].id()).digest());
    };
}

const BucketRunner = struct {
    scoped_reference: bool = true,
    config: Config = .canonical,
    work: gov.Work = .measure,
    signals: gov.Signals = .{},
    now: u64 = 100,
    references: [65]u32 = @splat(0),
    candidates: [65]u32 = @splat(0),
    token: [1]u32 = .{0},

    fn of(ptr: *anyopaque) *BucketRunner {
        return @ptrCast(@alignCast(ptr));
    }

    fn clock(ptr: *anyopaque) u64 {
        return of(ptr).now;
    }

    fn shouldYield(_: *anyopaque) bool {
        return false;
    }

    fn start(ptr: *anyopaque, cfg: Config, work: gov.Work, _: u64) gov.TrialError!void {
        of(ptr).config = cfg;
        of(ptr).work = work;
    }

    fn poll(ptr: *anyopaque, _: u64) gov.TrialError!gov.Step {
        const self = of(ptr);
        if (self.work == .warmup) return .warmed;
        const bucket = self.config.concurrency;
        const reference = self.config.prefill_chunk == .c2048;
        if (reference) self.references[bucket] += 1 else self.candidates[bucket] += 1;
        self.token[0] = if (self.scoped_reference) bucket else 1;
        const base = if (self.scoped_reference) @as(u64, bucket) * 10_000 else 10_000;
        const ns = if (reference) base else base * 96 / 100;
        return .{ .measured = .{ .latency_ns = ns, .tokens = &self.token, .logits = .fromFloats(&fx.ref_logits) } };
    }

    fn cancel(_: *anyopaque) void {}

    fn scheduler(self: *BucketRunner, p: *store.Profile, registry: []const Config) !gov.Scheduler {
        return gov.Scheduler.init(a, p, &self.signals, .{ .ptr = self, .vtable = &.{
            .should_yield = shouldYield,
            .start = start,
            .poll = poll,
            .cancel = cancel,
        } }, .{ .ptr = self, .now_ns = clock }, .cuda, .mixed, registry, .{ .warmup_steps = 0, .measured_steps = 1 }, .{ .cooldown_ns = 1 });
    }

    fn drive(self: *BucketRunner, s: *gov.Scheduler) !void {
        for (0..2000) |_| {
            self.now = @max(self.now, s.ready_at);
            if (try s.tick() == .completed) return;
        }
        return error.DidNotFinish;
    }
};

fn winner(cfg: Config, gain: u32) !store.Winner {
    const seal = (try evidence()).reference.seal();
    return .{ .id = try cfg.id(), .gain_bps = gain, .verified = true, .reference = seal, .candidate = seal };
}

test "regression scheduler retains the better winner in the candidate concurrency bucket" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var incumbent = Config.canonical;
    incumbent.prefill_chunk = .c1024;
    try p.promote(a, try winner(incumbent, 300));
    incumbent.concurrency = 2;
    try p.promote(a, try winner(incumbent, 1000));
    var candidate = incumbent;
    candidate.prefill_chunk = .c512;
    var f: BucketRunner = .{ .scoped_reference = false };
    var s = try f.scheduler(&p, &.{candidate});
    try f.drive(&s);
    try t.expectEqual(@as(u32, 1000), p.winnerForBucket(.mixed, 2).?.gain_bps);
    try t.expectEqual(@as(u32, 300), p.winnerForBucket(.mixed, 1).?.gain_bps);
    try t.expectEqual(@as(u32, 1), f.references[2]);
    try t.expectEqual(@as(u32, 1), f.candidates[2]);
    try t.expectEqual(@as(u32, 0), s.counts.promoted);
    try t.expectEqual(@as(usize, 0), p.blacklisted.items.len);
}

test "regression scheduler prepares all buckets and uses matching canonical references without allocations" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var registry: [64]Config = undefined;
    for (&registry, 1..) |*cfg, bucket| {
        cfg.* = Config.canonical;
        cfg.prefill_chunk = .c512;
        cfg.concurrency = @intCast(bucket);
    }
    var f: BucketRunner = .{};
    var s = try f.scheduler(&p, &registry);
    var fail = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
    s.allocator = fail.allocator();
    try f.drive(&s);
    try t.expect(!fail.has_induced_failure);
    try t.expectEqual(@as(usize, 64), p.winners.items.len);
    try t.expectEqual(@as(u32, 128), s.counts.trials);
    for (1..65) |bucket| {
        try t.expectEqual(@as(u32, 1), f.references[bucket]);
        try t.expectEqual(@as(u32, 1), f.candidates[bucket]);
        try t.expectEqual(@as(u32, 400), p.winnerForBucket(.mixed, @intCast(bucket)).?.gain_bps);
    }
    try t.expectEqual(@as(usize, 0), p.blacklisted.items.len);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const disk = fx.tmpStore(&tmp);
    s.allocator = a;
    try s.checkpoint(disk);
    var loaded = (try disk.load(a, p.key)).hit;
    defer loaded.deinit(a);
    var o = try options();
    for (1..65) |bucket| {
        o.concurrency_bucket = @intCast(bucket);
        const resolved = dispatch.resolveKnobs(o, &loaded);
        try t.expect(resolved.verified and resolved.config.concurrency == bucket and resolved.gain_bps == 400);
    }
}

test "regression blacklist covers every legacy default alias without merging distinct assignments" {
    const o = try options();
    for (std.enums.values(knobs.PrefillChunk)) |chunk| {
        for (std.enums.values(knobs.TrafficDomain)) |domain| {
            for (1..65) |bucket| for (1..17) |depth| {
                var pair = aliases();
                for (&pair) |*cfg| {
                    cfg.prefill_chunk = chunk;
                    cfg.domain = domain;
                    cfg.concurrency = @intCast(bucket);
                }
                pair[0].draft_depth.value = @intCast(depth);
                pair[1].backend_knobs.?.horizon.value = @intCast(depth);
                for (0..2) |direction| {
                    var p = store.Profile.init(o.key);
                    defer p.deinit(a);
                    try p.promote(a, try winner(pair[1 - direction], 200));
                    try p.blacklist(a, gate.markerFor(try pair[direction].id(), .logit_bit_mismatch).?);
                    for (pair) |cfg| try t.expect(p.isBlacklisted(try cfg.id()));
                    try t.expectEqual(@as(usize, 0), p.winners.items.len);
                    var distinct = pair[1];
                    distinct.concurrency = if (bucket == 64) 1 else @intCast(bucket + 1);
                    try t.expect(!p.isBlacklisted(try distinct.id()));
                    distinct = pair[1];
                    distinct.backend_knobs.?.horizon.value = 0;
                    try t.expect(!p.isBlacklisted(try distinct.id()));
                    distinct = pair[1];
                    distinct.backend_knobs.?.kernel = .{ .cuda_graph_depth = 4 };
                    try t.expect(!p.isBlacklisted(try distinct.id()));
                    distinct = pair[0];
                    distinct.dispatch = .cuda_graph;
                    try t.expect(!p.isBlacklisted(try distinct.id()));
                }
            };
        }
    }
}

test "regression historical raw alias markers remain loadable and contradictory winners fail closed" {
    const o = try options();
    const pair = aliases();
    var p = store.Profile.init(o.key);
    defer p.deinit(a);
    for (pair) |cfg| try p.blacklisted.append(a, gate.markerFor(try cfg.id(), .token_mismatch).?);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const disk = fx.tmpStore(&tmp);
    try disk.save(a, &p);
    var loaded = (try disk.load(a, o.key)).hit;
    defer loaded.deinit(a);
    try refused(o, &loaded, pair);
    try loaded.blacklist(a, gate.markerFor(try pair[0].id(), .logit_bit_mismatch).?);
    try t.expectEqual(@as(usize, 2), loaded.blacklisted.items.len);
    for (pair) |cfg| {
        try p.winners.append(a, try winner(cfg, 200));
        const bytes = try p.encode(a);
        defer a.free(bytes);
        try t.expectEqual(store.Miss.corrupt, (try store.decode(a, bytes, o.key)).miss);
        p.winners.clearRetainingCapacity();
    }
}

test "regression queued aliases never run after drift and allocation failure preserves refusal" {
    const o = try options();
    const pair = aliases();
    for (0..2) |direction| {
        var p = store.Profile.init(o.key);
        defer p.deinit(a);
        var f: harness.Fake = .{};
        var s = try f.scheduler(&p, &pair);
        try t.expectEqual(@as(usize, 1), s.registry_len);
        try p.blacklist(a, gate.markerFor(try pair[direction].id(), .token_mismatch).?);
        try harness.drive(&s, &f);
        try t.expectEqual(@as(usize, 0), f.starts);
        var poisoned = store.Profile.init(o.key);
        defer poisoned.deinit(a);
        _ = try dispatch.promote(a, o, &poisoned, pair[1 - direction], try evidence());
        var fail = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
        var drift = try evidence();
        drift.candidate.token_digest[0] ^= 1;
        try t.expectError(error.OutOfMemory, dispatch.promote(fail.allocator(), o, &poisoned, pair[direction], drift));
        try refused(o, &poisoned, pair);
        const bytes = try poisoned.encode(a);
        defer a.free(bytes);
        var loaded = (try store.decode(a, bytes, o.key)).hit;
        defer loaded.deinit(a);
        try refused(o, &loaded, pair);
    }
}

test "regression historical equivalent winners are invalidated on reload while retaining the blacklist" {
    const o = try options();
    const pair = aliases();
    for (0..2) |direction| {
        var p = store.Profile.init(o.key);
        defer p.deinit(a);
        try p.blacklisted.append(a, gate.markerFor(try pair[direction].id(), .token_mismatch).?);
        try p.winners.append(a, try winner(pair[1 - direction], 200));
        const bytes = try p.encode(a);
        defer a.free(bytes);
        var loaded = (try store.decode(a, bytes, o.key)).hit;
        defer loaded.deinit(a);
        try refused(o, &loaded, pair);
        try t.expectEqual(@as(usize, 1), loaded.blacklisted.items.len);
        const saved = try loaded.encode(a);
        defer a.free(saved);
        var reloaded = (try store.decode(a, saved, o.key)).hit;
        defer reloaded.deinit(a);
        try refused(o, &reloaded, pair);
    }
}
