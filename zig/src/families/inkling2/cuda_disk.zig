//! Inkling 2 CUDA kept-state layout, validation and identity for persistent prefixes.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("loop_engine.zig");
const Allocator = std.mem.Allocator;

pub fn View(comptime Owner: type) type {
    return struct {
        pub const Target = Owner;
        pub const State = engine.Model.Saved;
        pub const Words = extern struct { at: u64, visits: u64, passes: u64, hidden: u64 };
        pub const probe_seed: u64 = 0x6932;
        pub const one_rank = true;

        pub fn driver(t: *Target) *const cuda.Driver {
            return t.model.d;
        }

        pub fn stream(t: *Target) cuda.Stream {
            return t.stream;
        }

        pub fn wordsOf(st: *const State) Words {
            return .{ .at = st.at, .visits = st.visits, .passes = st.passes, .hidden = st.hidden };
        }

        fn word(value: u64) !u32 {
            return std.math.cast(u32, value) orelse error.KeptWordsDiffer;
        }

        pub fn setWords(st: *State, w: Words) !void {
            const at = try word(w.at);
            if (at != st.at) return error.KeptWordsDiffer;
            const visits = try word(w.visits);
            const passes = try word(w.passes);
            const hidden = try word(w.hidden);
            st.* = .{ .at = at, .visits = visits, .passes = passes, .hidden = hidden, .buf = st.buf };
        }

        pub fn parts(t: *const Target, at: u32, out: anytype, a: Allocator) !void {
            try out.append(a, .{ .bytes = t.model.snapshotBytes(at) });
        }

        pub fn buffers(st: *const State) [2]?cuda.DeviceBuffer {
            return .{ st.buf, null };
        }

        pub fn blank(t: *Target, at: u32) !*State {
            return t.model.blank(at);
        }

        pub fn drafts(_: *const Target) bool {
            return false;
        }

        pub fn context(t: *const Target) usize {
            return t.model.context;
        }

        pub fn save(t: *Target, s: *lanes.Stream, at: u32) !*State {
            return t.backend.saveState(s, at);
        }

        pub fn drop(t: *Target, st: *State) void {
            t.backend.dropState(st);
        }

        pub fn whole(t: *const Target, st: *const State) bool {
            const m = &t.model;
            const lp = m.w.c.text.loop.?;
            if (st.visits != m.w.p.n_visits or st.passes != lp.passes or st.hidden != m.w.c.text.hidden) return false;
            return st.at != 0 and st.at <= m.context and st.buf.len >= m.snapshotBytes(st.at);
        }

        pub fn facts(t: *const Target) [7]u64 {
            const m = &t.model;
            return .{
                m.w.p.n_visits,
                m.w.c.text.loop.?.passes,
                m.w.c.text.hidden,
                m.context,
                m.w.c.text.window,
                m.layout.bytes,
                m.snapshotBytes(m.context),
            };
        }
    };
}

test "Inkling disk words preserve all snapshot metadata and reject overflow" {
    const V = View(struct { model: engine.Model });
    var st: engine.Model.Saved = .{ .at = 81, .visits = 48, .passes = 3, .hidden = 2048, .buf = undefined };
    const words = V.wordsOf(&st);
    try std.testing.expectEqual(@as(u64, 81), words.at);
    var restored: engine.Model.Saved = .{ .at = 81, .visits = 0, .passes = 0, .hidden = 0, .buf = undefined };
    try V.setWords(&restored, words);
    try std.testing.expectEqual(st.at, restored.at);
    try std.testing.expectEqual(st.visits, restored.visits);
    try std.testing.expectEqual(st.passes, restored.passes);
    try std.testing.expectEqual(st.hidden, restored.hidden);
    try std.testing.expectError(error.KeptWordsDiffer, V.setWords(&restored, .{ .at = std.math.maxInt(u32) + 1, .visits = 0, .passes = 0, .hidden = 0 }));
    try std.testing.expectError(error.KeptWordsDiffer, V.setWords(&restored, .{ .at = 80, .visits = 48, .passes = 3, .hidden = 2048 }));
    try std.testing.expectEqual(@as(u32, 81), restored.at);
}

test "Inkling disk parts cover the complete compact snapshot" {
    const Owner = struct { model: engine.Model };
    const V = View(Owner);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: @import("config.zig").Why = .{};
    var w: @import("loop_weights.zig").Weights = undefined;
    w.c = try @import("config.zig").parse(a, @import("config_test.zig").mini, &why);
    var precisions: [24]@import("plan.zig").Precision = @splat(.nvfp4);
    w.p = try @import("plan.zig").build(&w.c.text, &precisions);
    var owner: Owner = undefined;
    owner.model = .{ .gpa = a, .d = @ptrFromInt(0x1000), .w = &w, .context = 8192, .layout = undefined };
    owner.model.layout = try @import("loop.zig").CacheLayout.init(&w.c.text, &w.p, @intCast(owner.model.context));
    var list: std.ArrayList(struct { bytes: u64, row: u32 = 0 }) = .empty;
    defer list.deinit(a);
    try V.parts(&owner, 4096, &list, a);
    try std.testing.expectEqual(@as(usize, 1), list.items.len);
    try std.testing.expectEqual(owner.model.snapshotBytes(4096), list.items[0].bytes);
    const initial_facts = V.facts(&owner);
    owner.model.context += 1;
    try std.testing.expect(!std.mem.eql(u64, &initial_facts, &V.facts(&owner)));
}

test "Inkling disk wholeness rejects wrong geometry and truncated storage" {
    const Owner = struct { model: engine.Model };
    const V = View(Owner);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: @import("config.zig").Why = .{};
    var w: @import("loop_weights.zig").Weights = undefined;
    w.c = try @import("config.zig").parse(a, @import("config_test.zig").mini, &why);
    var precisions: [24]@import("plan.zig").Precision = @splat(.nvfp4);
    w.p = try @import("plan.zig").build(&w.c.text, &precisions);
    var owner: Owner = undefined;
    owner.model = .{ .gpa = a, .d = @ptrFromInt(0x1000), .w = &w, .context = 8192, .layout = undefined };
    owner.model.layout = try @import("loop.zig").CacheLayout.init(&w.c.text, &w.p, @intCast(owner.model.context));
    const bytes = owner.model.snapshotBytes(4096);
    var st: engine.Model.Saved = .{ .at = 4096, .visits = w.p.n_visits, .passes = w.c.text.loop.?.passes, .hidden = w.c.text.hidden, .buf = .{ .d = owner.model.d, .ptr = 0, .len = bytes } };
    try std.testing.expect(V.whole(&owner, &st));
    st.visits += 1;
    try std.testing.expect(!V.whole(&owner, &st));
    st.visits -= 1;
    st.buf.len = bytes - 1;
    try std.testing.expect(!V.whole(&owner, &st));
    st.buf.len = bytes;
    st.at = 0;
    try std.testing.expect(!V.whole(&owner, &st));
}
