//! A request's static patterns fill empty copy offers; the ordinary target verifier owns every acceptance.
pub fn Pair(comptime Proposer: type) type {
    return struct {
        const Self = @This();
        base: Proposer,
        patterns: Proposer,
        selected: Proposer,
        table: Proposer.VTable,

        pub fn init(base: Proposer, patterns: Proposer) Self {
            var table = base.vtable.*;
            table.propose = propose;
            table.propose_after = after;
            table.last_match = matched;
            table.last_end = if (base.vtable.last_end != null) end else null;
            table.observe = observe;
            table.round = round;
            table.voted = if (base.vtable.voted != null) voted else null;
            table.skip_chain = if (base.vtable.skip_chain != null) skip else null;
            table.propose_shared = if (base.vtable.propose_shared != null) shared else null;
            return .{ .base = base, .patterns = patterns, .selected = base, .table = table };
        }

        pub fn proposer(s: *Self) Proposer {
            return .{ .ptr = s, .vtable = &s.table, .minority_match = s.base.minority_match, .preview = s.base.preview orelse s.patterns.preview };
        }

        fn self(ptr: *anyopaque) *Self {
            return @ptrCast(@alignCast(ptr));
        }

        fn choose(s: *Self, got: []const u32, history: []const u32, tail: []const u32, limit: i64) ![]const u32 {
            s.selected = s.base;
            if (got.len > 0) return got;
            const extra = try s.patterns.proposeAfter(history, tail, limit);
            if (extra.len > 0) s.selected = s.patterns;
            return extra;
        }

        fn propose(ptr: *anyopaque, history: []const u32, limit: i64) anyerror![]const u32 {
            const s = self(ptr);
            return s.choose(try s.base.propose(history, limit), history, &.{}, limit);
        }

        fn after(ptr: *anyopaque, history: []const u32, tail: []const u32, limit: i64) anyerror![]const u32 {
            const s = self(ptr);
            return s.choose(try s.base.proposeAfter(history, tail, limit), history, tail, limit);
        }

        fn shared(ptr: *anyopaque, history: []const u32, limit: i64) anyerror![]const u32 {
            const s = self(ptr);
            return s.choose(try s.base.pricedWindow(history, limit, false), history, &.{}, limit);
        }

        fn matched(ptr: *anyopaque) i64 {
            return self(ptr).selected.lastMatch();
        }

        fn end(ptr: *anyopaque) usize {
            return self(ptr).selected.lastEnd() orelse @import("std").math.maxInt(usize);
        }

        fn observe(ptr: *anyopaque, proposed: i64, accepted: i64) void {
            self(ptr).selected.observe(proposed, accepted);
        }

        fn round(ptr: *anyopaque, rows: u32, kept: u32) void {
            self(ptr).base.round(rows, kept);
        }

        fn voted(ptr: *anyopaque) bool {
            const chosen = self(ptr).selected;
            return if (chosen.vtable.voted) |f| f(chosen.ptr) else false;
        }

        fn skip(ptr: *anyopaque, count: usize) bool {
            const chosen = self(ptr).selected;
            return if (chosen.vtable.skip_chain) |f| f(chosen.ptr, count) else true;
        }
    };
}
