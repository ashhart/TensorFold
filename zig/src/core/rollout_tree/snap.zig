//! A rollout tree in one `.tfsnap` file: its trunk's frozen session, with the tree's journal as the tool state.
const std = @import("std");
const journal = @import("journal.zig");
const tree = @import("tree.zig");
const Allocator = std.mem.Allocator;

/// Trees in files of `format`, the file format's own module: it is passed in, for a Zig file has one module.
pub fn In(comptime format: type) type {
    return struct {
        pub const Thawed = struct {
            /// The trunk's rows: put back in the prompt store, they save the first fill its prefill.
            session: format.ThawedSession,
            tree: tree.Tree,

            pub fn deinit(x: *Thawed) void {
                x.tree.deinit();
                x.session.deinit();
            }
        };

        /// The file of `t`; `trunk` is the session of its shared prompt alone, as a backend froze it.
        pub fn freeze(gpa: Allocator, t: *const tree.Tree, trunk: format.SessionState) !format.FreezeResult {
            try check(gpa, t, trunk);
            const text = try journal.save(t, gpa);
            defer gpa.free(text);
            var s = trunk;
            s.tool_state_json = text;
            return format.freeze(gpa, s);
        }

        /// What `freeze` wrote, for the model and the engine contract it was written under.
        pub fn thaw(gpa: Allocator, bytes: []const u8, model: [32]u8, contract: [32]u8, limits: tree.Limits) !Thawed {
            var session = try format.thaw(gpa, bytes, model, contract);
            errdefer session.deinit();
            var t = try journal.load(gpa, session.tool_state_json, limits);
            errdefer t.deinit();
            try check(gpa, &t, session.view());
            return .{ .session = session, .tree = t };
        }

        /// A session of other tokens, or of another model, would hand every branch the wrong rows.
        fn check(gpa: Allocator, t: *const tree.Tree, s: format.SessionState) error{ NotTheTrunk, OutOfMemory }!void {
            const words = try t.text(gpa, tree.trunk);
            defer gpa.free(words);
            if (!std.mem.eql(u32, words, s.tokens)) return error.NotTheTrunk;
            if (!std.mem.eql(u8, &t.spec.model, &s.model_digest)) return error.NotTheTrunk;
            if (!std.mem.eql(u8, &t.spec.contract, &s.contract_digest)) return error.NotTheTrunk;
        }
    };
}
