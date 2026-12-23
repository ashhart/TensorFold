//! Host tests for single-Mac GLM-5.3-Flash structured output, mixed windows, draft rollback, and pair refusal.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const tf = @import("tensorfold");
const slot_masks = tf.glm.slot_masks;
const Win = tf.glm.slots.Win;
const a = std.testing.allocator;
const io = std.testing.io;

const glm_facts: lanes.Model = .{
    .exact_width = 16,
    .first_copy_rows = 4,
    .mtp = true,
    .speculate = true,
    .gpu_tokens = true,
    .speculate_early = false,
    .plain_guard = true,
    .drafts = 4,
    .streams_exact = true,
    .hidden_rows = true,
    .batch_rows = 16,
    .max_streams = 4,
    .draft_streams = true,
    .shared_costs = &tf.glm.backend.one_mac_shared_costs,
};

const Box = struct {
    tokens: std.ArrayList(u32) = .empty,
    reason: api.Reason = .failed,
    stats: api.Stats = .{},
    done: std.atomic.Value(bool) = .init(false),
    err_buf: [256]u8 = undefined,
    err_len: usize = 0,

    fn event(ptr: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ptr));
        switch (e.*) {
            .tokens => |tokens| b.tokens.appendSlice(a, tokens) catch unreachable,
            .finished => |f| {
                b.reason = f.reason;
                b.stats = f.stats;
                const msg = f.message;
                const n = @min(msg.len, b.err_buf.len);
                @memcpy(b.err_buf[0..n], msg[0..n]);
                b.err_len = n;
                b.done.store(true, .release);
            },
            else => {},
        }
    }

    fn sink(b: *Box) api.Sink {
        return .{ .ctx = b, .event = event };
    }

    fn wait(b: *Box) !void {
        const start = std.Io.Clock.awake.now(io).toNanoseconds();
        while (!b.done.load(.acquire)) {
            if (std.Io.Clock.awake.now(io).toNanoseconds() - start > 5 * std.time.ns_per_s) return error.TimedOut;
            std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

/// Wraps lanes.fake.Fake to exercise production slot_masks.stageBits on every verify round.
const SpyBackend = struct {
    inner: *lanes.fake.Fake,
    pair_refuse: bool = false,
    first_masked_calls: usize = 0,
    held_calls: usize = 0,
    mixed_rounds: usize = 0,
    staged_rounds: usize = 0,
    vtable: lanes.backend.Backend.VTable = undefined,

    fn init(inner: *lanes.fake.Fake, pair_refuse: bool) SpyBackend {
        return .{ .inner = inner, .pair_refuse = pair_refuse };
    }

    fn backend(s: *SpyBackend) lanes.backend.Backend {
        const base = s.inner.backend();
        s.vtable = base.vtable.*;
        s.vtable.prefill = prefill;
        s.vtable.first = first;
        s.vtable.first_masked = if (s.pair_refuse) null else firstMasked;
        s.vtable.held = held;
        s.vtable.queue = queue;
        s.vtable.read = read;
        s.vtable.verify = verify;
        s.vtable.keep = keep;
        s.vtable.draft = draft;
        s.vtable.release = release;
        return .{ .ptr = s, .vtable = &s.vtable, .chunk_invariant = base.chunk_invariant };
    }

    fn self(ptr: *anyopaque) *SpyBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn prefill(ptr: *anyopaque, st: *lanes.Stream) anyerror!void {
        const s = self(ptr);
        return s.inner.backend().vtable.prefill(s.inner, st);
    }

    fn first(ptr: *anyopaque, st: *lanes.Stream, pos: u64) anyerror!u64 {
        const s = self(ptr);
        return s.inner.backend().vtable.first(s.inner, st, pos);
    }

    fn firstMasked(ptr: *anyopaque, st: *lanes.Stream, pos: u64, mask: []const u32) anyerror!u64 {
        const s = self(ptr);
        s.first_masked_calls += 1;
        return s.inner.backend().vtable.first_masked.?(s.inner, st, pos, mask);
    }

    fn held(ptr: *anyopaque, st: *lanes.Stream, out: []u32) anyerror!void {
        const s = self(ptr);
        s.held_calls += 1;
        return s.inner.backend().vtable.held.?(s.inner, st, out);
    }

    fn queue(ptr: *anyopaque, st: *lanes.Stream, feed: lanes.backend.Feed, pos: u64) anyerror!u64 {
        const s = self(ptr);
        return s.inner.backend().vtable.queue(s.inner, st, feed, pos);
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const s = self(ptr);
        return s.inner.backend().vtable.read(s.inner, handle);
    }

    fn verify(ptr: *anyopaque, windows: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
        const s = self(ptr);
        var wins: [16]Win = undefined;
        var has_masked = false;
        var has_free = false;
        var words: usize = 0;
        for (windows, 0..) |w, i| {
            wins[i] = .{ .slot = @intCast(i), .pending = w.pending, .held = w.held, .tokens = w.tokens, .masks = w.masks };
            if (w.masks.len > 0) {
                has_masked = true;
                words = w.masks.len / w.rows();
            } else {
                has_free = true;
            }
        }
        if (has_masked) {
            if (s.pair_refuse) return error.Unsupported;
            if (has_free) s.mixed_rounds += 1;
            var buf: [16 * 8]u32 = undefined;
            const staged = try slot_masks.stageBits(words, 16, wins[0..windows.len], &buf);
            if (!staged) return error.ExpectedStagedMasks;
            s.staged_rounds += 1;
        }
        return s.inner.backend().vtable.verify(s.inner, windows, out);
    }

    fn keep(ptr: *anyopaque, windows: []const lanes.backend.Window, paths: []const []const u32) anyerror!void {
        const s = self(ptr);
        return s.inner.backend().vtable.keep(s.inner, windows, paths);
    }

    fn draft(ptr: *anyopaque, reqs: []const lanes.backend.DraftRequest) anyerror!void {
        const s = self(ptr);
        return s.inner.backend().vtable.draft(s.inner, reqs);
    }

    fn release(ptr: *anyopaque, st: *lanes.Stream) void {
        const s = self(ptr);
        s.inner.backend().vtable.release(s.inner, st);
    }
};

fn runOne(target: *lanes.fake.Fake, req: *const api.Request, box: *Box) !void {
    var spy = SpyBackend.init(target, false);
    var cfg = try lanes.Config.init(a, glm_facts, 16, 15);
    defer cfg.deinit(a);
    var clock: lanes.backend.WallClock = .{ .io = io };
    var core = lanes.Engine.init(a, &cfg, spy.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, io, &core, .{ .name = "glm-zig", .lanes = 2, .structures = slot_masks.supported(false) });
    try host.start();
    defer host.stop();
    try host.engine().submit(1, req, box.sink());
    try box.wait();
}

test "GLM Metal structures: single-Mac supported and pair refused" {
    try std.testing.expect(slot_masks.supported(false));
    try std.testing.expect(!slot_masks.supported(true));
}

test "GLM Metal structures: stageBits handles all-free, mixed constrained/free, and invalid inputs" {
    const words: usize = 2;
    var out: [16 * words]u32 = @splat(0xAAAA_AAAA);

    // All-free windows leave the staging buffer untouched and return false.
    const free_wins = [_]Win{
        .{ .slot = 0, .pending = 1, .held = 2, .tokens = &.{} },
        .{ .slot = 1, .pending = 2, .held = 0, .tokens = &.{ 3, 4 } },
    };
    try std.testing.expect(!try slot_masks.stageBits(words, 16, &free_wins, &out));
    try std.testing.expectEqual(@as(u32, 0xAAAA_AAAA), out[0]);

    // Mixed: free stream (2 rows) + constrained stream (3 rows) + free stream (1 row).
    const m0 = [_]u32{ 0x0001_0002, 0x0003_0004, 0x0005_0006, 0x0007_0008, 0x0009_000A, 0x000B_000C };
    const mixed = [_]Win{
        .{ .slot = 0, .pending = 1, .held = 1, .tokens = &.{} },
        .{ .slot = 1, .pending = 2, .held = 1, .tokens = &.{9}, .masks = &m0 },
        .{ .slot = 2, .pending = 3, .held = 0, .tokens = &.{} },
    };
    try std.testing.expect(try slot_masks.stageBits(words, 16, &mixed, &out));
    for (out[0 .. 2 * words]) |w| try std.testing.expectEqual(@as(u32, 0xffff_ffff), w);
    try std.testing.expectEqualSlices(u32, &m0, out[2 * words .. 5 * words]);
    for (out[5 * words .. 6 * words]) |w| try std.testing.expectEqual(@as(u32, 0xffff_ffff), w);

    // Invalid mask word count fails before writing.
    @memset(&out, 0x5555_5555);
    const bad_len = [_]Win{.{ .slot = 0, .pending = 1, .held = 1, .tokens = &.{}, .masks = &.{ 1, 2, 3 } }};
    try std.testing.expectError(error.InvalidGrammarMasks, slot_masks.stageBits(words, 16, &bad_len, &out));
    try std.testing.expectEqual(@as(u32, 0x5555_5555), out[0]);

    // Row overflow fails cleanly.
    const overflow = [_]Win{
        .{ .slot = 0, .pending = 1, .held = 8, .tokens = &.{} },
        .{ .slot = 1, .pending = 2, .held = 8, .tokens = &.{}, .masks = &m0 },
    };
    try std.testing.expectError(error.InvalidGrammarMasks, slot_masks.stageBits(words, 16, &overflow, &out));
}

test "GLM Metal structures: JSON, schema, and forced tool_choice match plain with held-draft rollback" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    var err_buf: [512]u8 = undefined;

    const cases = [_]api.Structure{
        .{ .kind = .json },
        .{ .kind = .json_schema, .text = "object" },
        .{ .kind = .structural_tag, .text = "required" },
        .{ .kind = .structural_tag, .text = "named" },
    };
    for (cases) |st| {
        const compiled = try compiler.compile(io, @fromBackingInt(@intCast(@backingInt(st.kind))), st.text, &err_buf);
        defer compiled.free();
        for ([_]?api.Sampling{ null, .{ .seed = 19, .temperature = 0.7 } }) |sampling| {
            var structure = st;
            structure.compiler = &compiler;
            structure.compiled = compiled;
            const plain_req: api.Request = .{ .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_tokens = 32, .sampling = sampling, .drafts = false, .structure = structure };
            var plain_target: lanes.fake.Fake = .{ .gpa = a };
            defer plain_target.deinit();
            var plain_box: Box = .{};
            defer plain_box.tokens.deinit(a);
            try runOne(&plain_target, &plain_req, &plain_box);
            try std.testing.expectEqual(api.Reason.length, plain_box.reason);
            try std.testing.expectEqual(@as(usize, 32), plain_box.tokens.items.len);

            // Force rejected held drafts (0, 1, and 2 accepts before mismatch) to prove grammar rollback parity.
            for ([_]usize{ 0, 1, 2 }) |accepts| {
                var drafted_req = plain_req;
                drafted_req.drafts = true;
                var drafted_target: lanes.fake.Fake = .{ .gpa = a, .head_accepts = accepts };
                defer drafted_target.deinit();
                var drafted_box: Box = .{};
                defer drafted_box.tokens.deinit(a);
                try runOne(&drafted_target, &drafted_req, &drafted_box);
                try std.testing.expectEqual(api.Reason.length, drafted_box.reason);
                try std.testing.expectEqualSlices(u32, plain_box.tokens.items, drafted_box.tokens.items);
                const g = 1 + @as(usize, @intCast(@backingInt(st.kind))) * 1000 + st.text.len;
                for (drafted_box.tokens.items, 0..) |tok, step| {
                    try std.testing.expectEqual(@as(usize, 0), (tok + g + step) % 3);
                }
            }
        }
    }
}

test "GLM Metal structures: mixed constrained and free streams match solo runs bit-for-bit" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    var err_buf: [512]u8 = undefined;
    const compiled = try compiler.compile(io, .structural_tag, "required", &err_buf);
    defer compiled.free();

    const constrained_req: api.Request = .{
        .prompt = &.{ 2, 4, 6, 8, 10 },
        .max_tokens = 36,
        .sampling = .{ .seed = 77, .temperature = 0.8 },
        .drafts = true,
        .structure = .{ .kind = .structural_tag, .text = "required", .compiler = &compiler, .compiled = compiled },
    };
    const free_req: api.Request = .{
        .prompt = &.{ 3, 5, 7, 9, 11 },
        .max_tokens = 36,
        .sampling = .{ .seed = 88, .temperature = 0.7 },
        .drafts = true,
    };

    var solo_c_target: lanes.fake.Fake = .{ .gpa = a, .head_accepts = 1 };
    defer solo_c_target.deinit();
    var solo_c: Box = .{};
    defer solo_c.tokens.deinit(a);
    try runOne(&solo_c_target, &constrained_req, &solo_c);

    var solo_f_target: lanes.fake.Fake = .{ .gpa = a, .head_accepts = 1 };
    defer solo_f_target.deinit();
    var solo_f: Box = .{};
    defer solo_f.tokens.deinit(a);
    try runOne(&solo_f_target, &free_req, &solo_f);

    var mixed_target: lanes.fake.Fake = .{ .gpa = a, .head_accepts = 1 };
    defer mixed_target.deinit();
    var spy = SpyBackend.init(&mixed_target, false);
    var cfg = try lanes.Config.init(a, glm_facts, 16, 15);
    defer cfg.deinit(a);
    var clock: lanes.backend.WallClock = .{ .io = io };
    var core = lanes.Engine.init(a, &cfg, spy.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, io, &core, .{ .name = "glm-zig", .lanes = 2, .structures = slot_masks.supported(false) });
    try host.start();
    defer host.stop();

    var mix_c: Box = .{};
    defer mix_c.tokens.deinit(a);
    var mix_f: Box = .{};
    defer mix_f.tokens.deinit(a);
    try host.engine().submit(1, &constrained_req, mix_c.sink());
    try host.engine().submit(2, &free_req, mix_f.sink());
    try mix_c.wait();
    try mix_f.wait();

    try std.testing.expectEqual(api.Reason.length, mix_c.reason);
    try std.testing.expectEqual(api.Reason.length, mix_f.reason);
    try std.testing.expectEqualSlices(u32, solo_c.tokens.items, mix_c.tokens.items);
    try std.testing.expectEqualSlices(u32, solo_f.tokens.items, mix_f.tokens.items);
    try std.testing.expect(spy.first_masked_calls >= 1);
    try std.testing.expect(spy.held_calls >= 1);
    try std.testing.expect(spy.staged_rounds >= 1);
}

test "GLM Metal structures: speed-up pair control refuses structured requests" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    var err_buf: [512]u8 = undefined;
    const compiled = try compiler.compile(io, .json, "", &err_buf);
    defer compiled.free();

    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var spy = SpyBackend.init(&target, true);
    var cfg = try lanes.Config.init(a, glm_facts, 16, 15);
    defer cfg.deinit(a);
    var clock: lanes.backend.WallClock = .{ .io = io };
    var core = lanes.Engine.init(a, &cfg, spy.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, io, &core, .{ .name = "glm-zig", .lanes = 2, .greedy_only = true, .structures = slot_masks.supported(true) });
    try std.testing.expect(!host.engine().info().capability(.structures));
    try host.start();
    defer host.stop();

    const req: api.Request = .{
        .prompt = &.{ 1, 2, 3, 4 },
        .max_tokens = 8,
        .structure = .{ .kind = .json, .compiler = &compiler, .compiled = compiled },
    };
    var box: Box = .{};
    defer box.tokens.deinit(a);
    try host.engine().submit(1, &req, box.sink());
    try box.wait();
    try std.testing.expectEqual(api.Reason.failed, box.reason);
    try std.testing.expectEqual(@as(usize, 0), box.tokens.items.len);
    try std.testing.expectEqualStrings("StructuresUnsupported", box.err_buf[0..box.err_len]);
}
