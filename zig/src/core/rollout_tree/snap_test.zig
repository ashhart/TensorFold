//! A tree's file with a stand-in for the `.tfsnap` format, whose own checks are its module's.
const std = @import("std");
const tree = @import("tree.zig");
const rc = @import("receipt.zig");
const snap = @import("snap.zig");
const Allocator = std.mem.Allocator;
const testing = std.testing;
const gpa = testing.allocator;
const expectEqual = testing.expectEqual;
const expectError = testing.expectError;

/// The part of the format that snap.zig uses: a file here is a byte a token, then the tool state.
const Format = struct {
    pub const SessionState = struct {
        model_digest: [32]u8 = @splat(1),
        contract_digest: [32]u8 = @splat(2),
        tokens: []const u32,
        tool_state_json: []const u8 = "",
    };
    pub const FreezeResult = struct { bytes: []u8 };
    pub const ThawedSession = struct {
        gpa: Allocator,
        tokens: []u32,
        tool_state_json: []u8,

        pub fn deinit(x: *ThawedSession) void {
            x.gpa.free(x.tokens);
            x.gpa.free(x.tool_state_json);
        }
        pub fn view(x: *const ThawedSession) SessionState {
            return .{ .tokens = x.tokens, .tool_state_json = x.tool_state_json };
        }
    };
    const Error = error{ OutOfMemory, ModelDigestMismatch };

    pub fn freeze(a: Allocator, s: SessionState) Error!FreezeResult {
        const bytes = try a.alloc(u8, s.tokens.len + s.tool_state_json.len);
        for (bytes[0..s.tokens.len], s.tokens) |*b, id| b.* = @intCast(id);
        @memcpy(bytes[s.tokens.len..], s.tool_state_json);
        return .{ .bytes = bytes };
    }

    pub fn thaw(a: Allocator, bytes: []const u8, model: ?[32]u8, _: ?[32]u8) Error!ThawedSession {
        if (model.?[0] != 1) return error.ModelDigestMismatch;
        const tokens = try a.alloc(u32, prompt.len);
        errdefer a.free(tokens);
        for (tokens, bytes[0..prompt.len]) |*id, b| id.* = b;
        return .{ .gpa = a, .tokens = tokens, .tool_state_json = try a.dupe(u8, bytes[prompt.len..]) };
    }
};

const Files = snap.In(Format);
const prompt = [_]u32{ 5, 6, 7 };
const limits: tree.Limits = .{ .width = 4, .pins = 2 };
const spec: rc.Spec = .{ .model = @splat(1), .contract = @splat(2), .sampling = null, .max_new = 2 };
const trunk: Format.SessionState = .{ .tokens = &prompt };

fn begin() !tree.Tree {
    var t = try tree.Tree.init(gpa, spec, limits, &prompt);
    errdefer t.deinit();
    for (0..2) |i| _ = try t.branch(tree.trunk, @intCast(i), &.{9});
    return t;
}

test "a tree comes back from its trunk's file and goes on" {
    var t = try begin();
    defer t.deinit();
    try t.recall(1, &.{ 8, 8 }, .length);
    const file = try Files.freeze(gpa, &t, trunk);
    defer gpa.free(file.bytes);
    var back = try Files.thaw(gpa, file.bytes, @splat(1), @splat(2), limits);
    defer back.deinit();
    try testing.expectEqualSlices(u32, &prompt, back.session.tokens);
    try expectEqual(try t.receipt(1), try back.tree.receipt(1));
    try expectEqual(tree.trunk, back.tree.next().?.fill.id);
    try expectError(error.ModelDigestMismatch, Files.thaw(gpa, file.bytes, @splat(7), @splat(2), limits));
}

test "a session of other tokens or of another model is not its trunk" {
    var t = try begin();
    defer t.deinit();
    var other = trunk;
    other.tokens = prompt[0..2];
    try expectError(error.NotTheTrunk, Files.freeze(gpa, &t, other));
    other = trunk;
    other.contract_digest[0] ^= 1;
    try expectError(error.NotTheTrunk, Files.freeze(gpa, &t, other));
    other = trunk;
    other.model_digest[0] ^= 1;
    try expectError(error.NotTheTrunk, Files.freeze(gpa, &t, other));
    const file = try Files.freeze(gpa, &t, trunk);
    defer gpa.free(file.bytes);
    file.bytes[0] ^= 1; // the first token
    try expectError(error.NotTheTrunk, Files.thaw(gpa, file.bytes, @splat(1), @splat(2), limits));
}
