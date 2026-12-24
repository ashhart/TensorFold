//! The golden suite: greedy replies recorded on one chip, which the image must repeat there token for token.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const schema_name = "tensorfold.golden.v1";

pub const Suite = struct {
    schema: []const u8,
    cases: []const Case,
};

/// One recorded reply, kept as its length and the `token_sha256` that the server and `tensorfold verify` report.
pub const Case = struct {
    name: []const u8,
    prompt_ids: []const u32,
    tokens: u32,
    token_sha256: []const u8,

    /// Passes only the recorded tokens. There is no tolerance to set.
    pub fn check(case: Case, reply: []const u32) error{ GoldenLength, GoldenMismatch }!void {
        if (reply.len != case.tokens) return error.GoldenLength;
        if (!std.mem.eql(u8, &tokenSha256(reply), case.token_sha256)) return error.GoldenMismatch;
    }
};

/// SHA-256 over the token ids in decimal, joined by commas.
pub fn tokenSha256(ids: []const u32) [64]u8 {
    var h = Sha256.init(.{});
    var buf: [16]u8 = undefined;
    for (ids, 0..) |id, i| {
        if (i > 0) h.update(",");
        h.update(std.fmt.bufPrint(&buf, "{d}", .{id}) catch unreachable);
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

/// Reads a suite, refusing one that could pass without checking anything.
pub fn parse(gpa: std.mem.Allocator, json: []const u8) error{ OutOfMemory, BadGolden }!std.json.Parsed(Suite) {
    const parsed = std.json.parseFromSlice(Suite, gpa, json, .{ .allocate = .alloc_always }) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadGolden,
    };
    errdefer parsed.deinit();
    const suite = parsed.value;
    if (!std.mem.eql(u8, suite.schema, schema_name) or suite.cases.len == 0) return error.BadGolden;
    for (suite.cases) |case| {
        if (case.name.len == 0 or case.prompt_ids.len == 0 or case.tokens == 0) return error.BadGolden;
        if (case.token_sha256.len != 64) return error.BadGolden;
        for (case.token_sha256) |c| if (!std.ascii.isDigit(c) and (c < 'a' or c > 'f')) return error.BadGolden;
    }
    return parsed;
}

/// SHA-256 of `1,23,456,4294967295`, kept out of the JSON because gitleaks flags a digest beside its field name.
const reply_sha256 = "59ce3a8d28d46b5fe396be42f190dd3dd26a64b88007ad56d7cd3609fd42bf8c";

test "tfimage golden: a case passes its own tokens and nothing else" {
    const gpa = std.testing.allocator;
    const parsed = try parse(gpa,
        \\{"schema":"tensorfold.golden.v1","cases":[{"name":"count","prompt_ids":[1,2,3],"tokens":4,
        \\"token_sha256":"
    ++ reply_sha256 ++ "\"}]}");
    defer parsed.deinit();
    const case = parsed.value.cases[0];
    try case.check(&.{ 1, 23, 456, 0xffffffff });
    try std.testing.expectError(error.GoldenMismatch, case.check(&.{ 1, 23, 456, 0xfffffffe }));
    try std.testing.expectError(error.GoldenMismatch, case.check(&.{ 12, 3, 456, 0xffffffff }));
    try std.testing.expectError(error.GoldenLength, case.check(&.{ 1, 23, 456 }));
}

test "tfimage golden: a suite that checks nothing is refused" {
    const upper = "59CE3A8D28D46B5FE396BE42F190DD3DD26A64B88007AD56D7CD3609FD42BF8C";
    const bad = [_][]const u8{
        "",
        "{}",
        \\{"schema":"tensorfold.golden.v1","cases":[]}
        ,
        \\{"cases":[{"name":"a","prompt_ids":[1],"tokens":1,"token_sha256":"
        ++ reply_sha256 ++ "\"}]}",
        \\{"schema":"tensorfold.golden.v1","cases":[{"name":"a","prompt_ids":[],"tokens":1,"token_sha256":"
        ++ reply_sha256 ++ "\"}]}",
        \\{"schema":"tensorfold.golden.v1","cases":[{"name":"a","prompt_ids":[1],"tokens":0,"token_sha256":"
        ++ reply_sha256 ++ "\"}]}",
        \\{"schema":"tensorfold.golden.v1","cases":[{"name":"a","prompt_ids":[1],"tokens":1,"token_sha256":"59ce"}]}
        ,
        \\{"schema":"tensorfold.golden.v1","cases":[{"name":"a","prompt_ids":[1],"tokens":1,"token_sha256":"
        ++ upper ++ "\"}]}",
    };
    for (bad) |json| try std.testing.expectError(error.BadGolden, parse(std.testing.allocator, json));
}
