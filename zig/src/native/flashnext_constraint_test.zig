//! A single constrained request uses the same compiler, mask walk and target rounds as a two-slot lane host.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const run = @import("flashnext_constraint_run.zig");
const a = std.testing.allocator;
const io = std.testing.io;

test {
    _ = @import("flashnext_constraint_state.zig");
}

const Box = struct {
    tokens: std.ArrayList(u32) = .empty,
    reason: api.Reason = .failed,
    stats: api.Stats = .{},
    done: std.atomic.Value(bool) = .init(false),
    cancel: std.atomic.Value(bool) = .init(false),
    cancel_tokens: bool = false,
    prefilled: usize = 0,
    cached: u32 = 0,
    fn event(ptr: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ptr));
        switch (e.*) {
            .tokens => |tokens| {
                b.tokens.appendSlice(a, tokens) catch unreachable;
                if (b.cancel_tokens) b.cancel.store(true, .release);
            },
            .prefilled => |cached| {
                b.prefilled += 1;
                b.cached = cached;
            },
            .finished => |f| {
                b.reason = f.reason;
                b.stats = f.stats;
                b.done.store(true, .release);
            },
            else => {},
        }
    }
    fn cancelled(ptr: *anyopaque) bool {
        return @as(*Box, @ptrCast(@alignCast(ptr))).cancel.load(.acquire);
    }
    fn hooks(b: *Box) run.Hooks {
        return .{ .sink = .{ .ctx = b, .event = event }, .cancelled = cancelled };
    }
    fn wait(b: *Box) !void {
        const start = std.Io.Clock.awake.now(io).toNanoseconds();
        while (!b.done.load(.acquire)) {
            if (std.Io.Clock.awake.now(io).toNanoseconds() - start > 5 * std.time.ns_per_s) return error.TimedOut;
            std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

const facts: lanes.Model = .{ .exact_width = 16, .gpu_tokens = true, .hidden_rows = true, .mtp = true, .shared_costs = &.{ .{ .width = 1, .ms = 1 }, .{ .width = 32, .ms = 32 } }, .speculate = true, .drafts = 8 };

fn two(target: *lanes.fake.Fake, request: *const api.Request, box: *Box) !void {
    var cfg = try lanes.Config.init(a, facts, 16, 15);
    defer cfg.deinit(a);
    var clock: lanes.backend.WallClock = .{ .io = io };
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, io, &core, .{ .lanes = 2, .structures = true });
    try host.start();
    defer host.stop();
    try host.engine().submit(1, request, box.hooks().sink);
    try box.wait();
}

test "Flash Next constraint: one and two slots return the same masked tokens with drafts and seeds" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    var err: [512]u8 = undefined;
    for ([_]api.Structure{ .{ .kind = .json }, .{ .kind = .json_schema, .text = "object" }, .{ .kind = .structural_tag, .text = "required" }, .{ .kind = .structural_tag, .text = "named" }, .{ .kind = .structural_tag, .text = "auto strict" } }) |st| {
        const compiled = try compiler.compile(io, @fromBackingInt(@intCast(@backingInt(st.kind))), st.text, &err);
        defer compiled.free();
        for ([_]?api.Sampling{ null, .{ .seed = 7, .temperature = 0.7 }, .{ .seed = 1904, .temperature = 0.9 } }) |sampling| {
            for ([_]bool{ false, true }) |drafts| {
                var structure = st;
                structure.compiler = &compiler;
                structure.compiled = compiled;
                const request: api.Request = .{ .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_tokens = 48, .sampling = sampling, .drafts = drafts, .structure = structure };
                var target: lanes.fake.Fake = .{ .gpa = a };
                defer target.deinit();
                var first: Box = .{};
                defer first.tokens.deinit(a);
                const before = lanes.grammar_fake.compiles;
                const f = try run.run(a, io, target.backend(), facts, .{ .lanes = 1, .structures = true }, null, 1, &request, first.hooks());
                try std.testing.expectEqual(api.Reason.length, f.reason);
                try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
                try std.testing.expectEqual(before, lanes.grammar_fake.compiles);
                try std.testing.expect(!first.done.load(.acquire));
                var second: Box = .{};
                defer second.tokens.deinit(a);
                try two(&target, &request, &second);
                try std.testing.expectEqualSlices(u32, second.tokens.items, first.tokens.items);
                try std.testing.expectEqual(@as(usize, 48), first.tokens.items.len);
                try std.testing.expectEqual(@as(usize, 1), first.prefilled);
                // The fake library's independent allowed-token rule, including the first token and every kept draft.
                const g = 1 + @as(usize, @intCast(@backingInt(st.kind))) * 1000 + st.text.len;
                for (first.tokens.items, 0..) |token, step| try std.testing.expectEqual(@as(usize, 0), (token + g + step) % 3);
                if (!drafts) try std.testing.expectEqual(@as(u64, 0), f.stats.drafted);
            }
        }
    }
}

test "Flash Next constraint: plain requests allocate no lane and compilation errors release the target" {
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var box: Box = .{};
    defer box.tokens.deinit(a);
    const request: api.Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 4 };
    try std.testing.expectError(error.UnconstrainedRequest, run.run(a, io, target.backend(), facts, .{ .lanes = 1 }, null, 1, &request, box.hooks()));
    try std.testing.expectEqual(@as(usize, 0), target.prefill_count);
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    var bad = request;
    bad.structure = .{ .kind = .json_schema, .text = "bad", .compiler = &compiler };
    const f = try run.run(a, io, target.backend(), facts, .{ .lanes = 1 }, null, 2, &bad, box.hooks());
    try std.testing.expectEqual(api.Reason.failed, f.reason);
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
    try std.testing.expectEqual(@as(usize, 0), box.tokens.items.len);
}

test "Flash Next constraint: cancellation and GPU failures end the job before the next reply" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    const request: api.Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 100000, .structure = .{ .kind = .json, .compiler = &compiler } };
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var box: Box = .{ .cancel_tokens = true };
    defer box.tokens.deinit(a);
    const cancelled = try run.run(a, io, target.backend(), facts, .{ .lanes = 1 }, null, 1, &request, box.hooks());
    try std.testing.expectEqual(api.Reason.cancelled, cancelled.reason);
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
    var next = request;
    next.max_tokens = 12;
    box.cancel_tokens = false;
    box.cancel.store(false, .release);
    box.tokens.clearRetainingCapacity();
    target.fail_round = target.rounds + 1;
    const failed = try run.run(a, io, target.backend(), facts, .{ .lanes = 1 }, null, 2, &next, box.hooks());
    try std.testing.expectEqual(api.Reason.failed, failed.reason);
    try std.testing.expectEqualStrings("GpuFailed", failed.text());
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
    target.fail_round = null;
    box.tokens.clearRetainingCapacity();
    const final = try run.run(a, io, target.backend(), facts, .{ .lanes = 1 }, null, 3, &next, box.hooks());
    try std.testing.expectEqual(api.Reason.length, final.reason);
    try std.testing.expectEqual(@as(usize, 12), box.tokens.items.len);
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
}

const CacheProbe = struct {
    target: *lanes.fake.Fake,
    saves: usize = 0,
    restores: usize = 0,
    drops: usize = 0,
    fn of(ptr: *anyopaque) *CacheProbe {
        return @ptrCast(@alignCast(ptr));
    }
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const p = of(ptr);
        p.saves += 1;
        return p.target.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(ptr: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) !void {
        of(ptr).restores += 1;
        return error.BackendRestores;
    }
    fn drop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const p = of(ptr);
        p.drops += 1;
        p.target.drop(saved);
    }
};

/// The constrained store's snapshots over the fake backend a reply runs on (`Cache.on`).
const Constrained = struct {
    var fake: ?*lanes.fake.Fake = null; // the drops after a reply (deinit) find the fake here
    var saves: usize = 0;
    const vtable: api.prompt_cache.Snapshots.VTable = .{ .bytes = CacheProbe.bytes, .save = save, .restore = restore, .drop = drop };
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const target: *lanes.fake.Fake = @ptrCast(@alignCast(run.Cache.of(ptr).on orelse return error.NoConstrainedReply));
        saves += 1;
        return target.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) !void {
        return error.BackendRestores;
    }
    fn drop(_: *anyopaque, saved: api.prompt_cache.Saved) void {
        fake.?.drop(saved);
    }
};

test "Flash Next constraint: an own store (image prompts) keeps and resumes its states, and the driver's stays untouched" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    for ([_]bool{ false, true }) |populated| {
        var target: lanes.fake.Fake = .{ .gpa = a };
        defer target.deinit();
        Constrained.fake = &target;
        Constrained.saves = 0;
        var probe: CacheProbe = .{ .target = &target };
        var driver = api.prompt_cache.Store.init(a, .{ .ptr = &probe, .vtable = &.{ .bytes = CacheProbe.bytes, .save = CacheProbe.save, .restore = CacheProbe.restore, .drop = CacheProbe.drop } }, .{ .min_gap = 1, .min_prompt = 0, .chunk = 4 }, 1 << 20);
        defer driver.deinit();
        if (populated) {
            var early = try lanes.Stream.init(a, .{ .id = "driver", .prompt = prompt[0..4], .max_new = 1 });
            defer early.deinit(a);
            try target.backend().prefill(&early);
            defer target.backend().release(&early);
            try std.testing.expect(driver.keep(&prompt, 4, &early, &.{}, &.{}));
        }
        const before = driver;
        const saved = if (populated) driver.entries.items[0].* else null;
        const callbacks = .{ probe.saves, probe.restores, probe.drops };
        var slot: ?*run.Cache = null;
        defer if (slot) |c| c.deinit();
        const request: api.Request = .{ .prompt = &prompt, .chunks = &.{ 0, 4, 8, 12 }, .history_len = 8, .max_tokens = 24, .structure = .{ .kind = .json, .compiler = &compiler } };
        var cached: [2]u32 = undefined;
        var tokens: [2][]u32 = undefined;
        for (&cached, &tokens, 1..) |*c, *t, id| {
            const cache = (try run.Cache.open(a, &slot, &driver, &Constrained.vtable)).?;
            var box: Box = .{};
            defer box.tokens.deinit(a);
            const f = try run.run(a, io, target.backend(), facts, .{ .lanes = 1, .structures = true }, cache.begin(&driver, &target), id, &request, box.hooks());
            cache.end(&driver);
            try std.testing.expectEqual(api.Reason.length, f.reason);
            c.* = box.cached;
            t.* = try a.dupe(u32, box.tokens.items);
        }
        defer for (tokens) |t| a.free(t);
        try std.testing.expectEqual(@as(u32, 0), cached[0]);
        try std.testing.expectEqual(@as(u32, 8), cached[1]); // the history mark: the prefix every next turn shares
        try std.testing.expectEqualSlices(u32, tokens[0], tokens[1]);
        try std.testing.expect(Constrained.saves > 0 and slot.?.store.entries.items.len > 0);
        // The driver's store: same rules, counts, entries and callbacks; its budget leaves the constrained states room.
        try std.testing.expectEqualDeep(before.rules, driver.rules);
        try std.testing.expectEqualDeep(before.counts, driver.counts);
        try std.testing.expectEqual(before.held, driver.held);
        try std.testing.expectEqual(before.entries.items.len, driver.entries.items.len);
        try std.testing.expectEqualDeep(callbacks, .{ probe.saves, probe.restores, probe.drops });
        if (saved) |e| try std.testing.expectEqualDeep(e, driver.entries.items[0].*);
        try std.testing.expectEqual((1 << 20) - slot.?.store.held, driver.budget);
        try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
    }
}

/// The fake's prompt calls: four rows at a time, as a backend with a four-row step cuts them.
fn fourRows(_: void, at: u32, end: u32) u32 {
    return @min(4, end - at);
}

test "Flash Next constraint: an own store resumes a request with no chunk starts, as the server sends it, at the backend's cuts" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    // server.zig plans chunk starts only for an engine with a prefill step; Flash Next's host advertises none
    const sent: api.Request = .{ .prompt = &prompt, .history_len = 8, .max_tokens = 24, .structure = .{ .kind = .json, .compiler = &compiler } };
    for ([_]bool{ false, true }) |plan| {
        var target: lanes.fake.Fake = .{ .gpa = a };
        defer target.deinit();
        Constrained.fake = &target;
        var probe: CacheProbe = .{ .target = &target };
        var driver = api.prompt_cache.Store.init(a, .{ .ptr = &probe, .vtable = &.{ .bytes = CacheProbe.bytes, .save = CacheProbe.save, .restore = CacheProbe.restore, .drop = CacheProbe.drop } }, .{ .min_gap = 1, .min_prompt = 0, .chunk = 4 }, 1 << 20);
        defer driver.deinit();
        var slot: ?*run.Cache = null;
        defer if (slot) |c| c.deinit();
        var cached: [2]u32 = undefined;
        var tokens: [2][]u32 = undefined;
        for (&cached, &tokens, 1..) |*c, *t, id| {
            const cache = (try run.Cache.open(a, &slot, &driver, &Constrained.vtable)).?;
            const store = cache.begin(&driver, &target);
            // the reply's request: unchanged as sent (#5982 alone), or with the backend's cuts as its chunk starts
            const strict = if (plan) try run.planned(a, &sent, store, {}, fourRows) else sent;
            defer run.unplanned(a, &strict, &sent);
            if (plan) try std.testing.expectEqualSlices(u32, &.{ 0, 4, 8, 12 }, strict.chunks);
            var box: Box = .{};
            defer box.tokens.deinit(a);
            const f = try run.run(a, io, target.backend(), facts, .{ .lanes = 1, .structures = true }, store, id, &strict, box.hooks());
            cache.end(&driver);
            try std.testing.expectEqual(api.Reason.length, f.reason);
            c.* = box.cached;
            t.* = try a.dupe(u32, box.tokens.items);
        }
        defer for (tokens) |t| a.free(t);
        try std.testing.expectEqual(@as(u32, 0), cached[0]);
        // the device run's 0 without the cuts: a planned store keeps only at chunk starts, and the request names none
        try std.testing.expectEqual(@as(u32, if (plan) 8 else 0), cached[1]);
        try std.testing.expectEqualSlices(u32, tokens[0], tokens[1]);
    }
}

/// Rows of a Metal prompt call (prefill_metal.rows) at positions under the step's halving: the staggered split.
fn metalRows(_: void, at: u32, end: u32) u32 {
    return @intCast(@import("stagger").next(end - at, 8192, 4096).rows);
}

/// A backend whose call to a start differs from its call to the end: half the rows left, two or fewer whole.
fn halves(_: void, at: u32, end: u32) u32 {
    return if (end - at > 2) (end - at + 1) / 2 else end - at;
}

test "Flash Next constraint: strict replies' chunk starts are where an uncached pass cuts, and a start that moves a call is left out" {
    for ([_]struct { u32, []const u32 }{ .{ 4821, &.{0} }, .{ 16384, &.{0} }, .{ 20000, &.{ 0, 10000 } }, .{ 40001, &.{ 0, 13334, 26668 } } }) |c| {
        const got = try run.cuts(a, c[0], {}, metalRows);
        defer a.free(got);
        try std.testing.expectEqualSlices(u32, c[1], got); // 4821, the reporter's prompt: one call, so no state to keep
        for (got, 0..) |at, k| try std.testing.expectEqual(if (k + 1 < got.len) got[k + 1] - at else c[0] - at, metalRows({}, at, c[0]));
    }
    const got = try run.cuts(a, 16, {}, halves); // the calls 0, 8, 12, 14 cut; a pass told 8 would call 4 rows first
    defer a.free(got);
    try std.testing.expectEqualSlices(u32, &.{0}, got);
    var store = api.prompt_cache.Store.init(a, .{ .ptr = undefined, .vtable = &Constrained.vtable }, .{ .planned = true }, 0);
    defer store.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const named: api.Request = .{ .prompt = &prompt, .chunks = &.{ 0, 4 }, .max_tokens = 1 };
    // one start: the request as sent
    const whole = try run.planned(a, &.{ .prompt = &prompt, .max_tokens = 1 }, &store, {}, halves);
    try std.testing.expectEqual(@as(usize, 0), whole.chunks.len);
    try std.testing.expectEqual(named.chunks.ptr, (try run.planned(a, &named, &store, {}, fourRows)).chunks.ptr);
    try std.testing.expectEqual(@as(usize, 0), (try run.planned(a, &.{ .prompt = &prompt, .max_tokens = 1 }, null, {}, fourRows)).chunks.len);
}

test "Flash Next constraint: strict text replies keep and resume in the ordinary store, and a plain reply's state serves them" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    // the request as the server sends it: no chunk starts; the history ends before the generation prompt
    const sent: api.Request = .{ .prompt = &prompt, .history_len = 8, .max_tokens = 24, .structure = .{ .kind = .json, .compiler = &compiler } };
    for ([_]bool{ false, true }) |plain_first| {
        var target: lanes.fake.Fake = .{ .gpa = a };
        defer target.deinit();
        Constrained.fake = &target;
        var probe: CacheProbe = .{ .target = &target };
        // the ordinary store's rules (flashnext_host.zig): any row, warm passes kept
        var ordinary = api.prompt_cache.Store.init(a, .{ .ptr = &probe, .vtable = &.{ .bytes = CacheProbe.bytes, .save = CacheProbe.save, .restore = CacheProbe.restore, .drop = CacheProbe.drop } }, .{ .lookahead = 1, .chunk = 1, .warm = .on }, 1 << 20);
        defer ordinary.deinit();
        if (plain_first) { // a plain reply's pass kept its state at 4
            var early = try lanes.Stream.init(a, .{ .id = "plain", .prompt = prompt[0..4], .max_new = 1 });
            defer early.deinit(a);
            try target.backend().prefill(&early);
            defer target.backend().release(&early);
            try std.testing.expect(ordinary.keep(&prompt, 4, &early, &.{}, &.{}));
        }
        var slot: ?*run.Cache = null;
        defer if (slot) |c| c.deinit();
        var cached: [2]u32 = undefined;
        var tokens: [2][]u32 = undefined;
        for (&cached, &tokens, 1..) |*c, *t, id| {
            const picked = try run.pick(a, &slot, &ordinary, &sent, &Constrained.vtable, &target);
            defer run.done(picked, &ordinary);
            try std.testing.expect(picked.shared and picked.store == &ordinary);
            var box: Box = .{};
            defer box.tokens.deinit(a);
            const f = try run.run(a, io, target.backend(), facts, .{ .lanes = 1, .structures = true }, picked.store, id, &sent, box.hooks());
            try std.testing.expectEqual(api.Reason.length, f.reason);
            c.* = box.cached;
            t.* = try a.dupe(u32, box.tokens.items);
        }
        defer for (tokens) |t| a.free(t);
        try std.testing.expectEqual(@as(u32, if (plain_first) 4 else 0), cached[0]);
        try std.testing.expectEqual(@as(u64, 1 << 20), ordinary.budget); // its states hold none of the ordinary room
        try std.testing.expectEqualSlices(u32, tokens[0], tokens[1]);
        try std.testing.expect(slot == null); // no store of its own
        try std.testing.expect(ordinary.counts.hits >= 1 and ordinary.counts.kept >= 1); // strict lookups and keeps
    }
}

test "Flash Next constraint: an image prompt's strict reply keeps its own store, and none without the ordinary one" {
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    Constrained.fake = &target;
    var probe: CacheProbe = .{ .target = &target };
    var ordinary = api.prompt_cache.Store.init(a, .{ .ptr = &probe, .vtable = &.{ .bytes = CacheProbe.bytes, .save = CacheProbe.save, .restore = CacheProbe.restore, .drop = CacheProbe.drop } }, .{ .lookahead = 1, .chunk = 1, .warm = .on }, 1 << 20);
    defer ordinary.deinit();
    var slot: ?*run.Cache = null;
    defer if (slot) |c| c.deinit();
    const pixels = [_]f32{0};
    const image: api.Image = .{ .pixels = &pixels, .gh = 1, .gw = 1, .at = 1, .tokens = 1 };
    const prompt = [_]u32{ 1, 2, 3, 4 };
    const pictured: api.Request = .{ .prompt = &prompt, .images = &.{image}, .max_tokens = 1 };
    const picked = try run.pick(a, &slot, &ordinary, &pictured, &Constrained.vtable, &target);
    try std.testing.expect(!picked.shared and picked.own == slot.? and picked.store == &slot.?.store);
    run.done(picked, &ordinary);
    try std.testing.expectEqual(ordinary.budget, @as(u64, 1 << 20)); // its states leave the ordinary store all the room
    const text: api.Request = .{ .prompt = &prompt, .max_tokens = 1 };
    const none = try run.pick(a, &slot, null, &text, &Constrained.vtable, &target);
    try std.testing.expect(none.store == null and !none.shared);
}

test "Flash Next constraint: a host that keeps no prompt states gives strict replies none" {
    var slot: ?*run.Cache = null;
    try std.testing.expect((try run.Cache.open(a, &slot, null, &Constrained.vtable)) == null);
    try std.testing.expect(slot == null);
}
