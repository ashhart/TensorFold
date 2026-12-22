const std = @import("std");
const hive = @import("hive_client.zig");
const support = @import("hive_client_test_support.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;
const Mock = support.Mock;
const health = "{\"ok\":true,\"service\":\"tensorfold-myelin-hive\",\"schema\":\"myelin.pckg.v2\",\"pinned_publishers\":1}";
const mutation = "{\"ok\":true,\"genome_id\":\"g1\",\"verifications\":1}";

fn fetchFailure(genome: []const u8, expected: hive.ClientError) !void {
    const body = try support.fetchResponse(t.allocator, genome);
    defer t.allocator.free(body);
    var mock = Mock{ .body = body };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org", mock.transport(), .{});
    defer client.deinit();
    if (client.fetchGenome(t.allocator, "g1")) |value| {
        var genome_result = value;
        genome_result.deinit();
        return error.TestExpectedError;
    } else |err| try t.expectEqual(expected, err);
}

test "security: Worker upload cap and percent-encoded filter values" {
    try t.expectEqual(@as(usize, 256 * 1024), hive.max_genome_request_bytes);
    var mock = Mock{ .body = mutation };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org", mock.transport(), .{});
    defer client.deinit();
    const body = try t.allocator.alloc(u8, hive.max_genome_request_bytes + 1);
    defer t.allocator.free(body);
    @memset(body, ' ');
    _ = try client.publishGenome(t.allocator, body[0 .. 64 * 1024 + 1]);
    _ = try client.publishGenome(t.allocator, body[0..hive.max_genome_request_bytes]);
    try t.expectError(error.RequestTooLarge, client.publishGenome(t.allocator, body));
    mock.body = "{\"genomes\":[]}";
    var list = try client.listGenomes(t.allocator, .{ .chip = "M5 & GPU", .arch = "caf\u{e9}", .backend = "cuda 13" });
    defer list.deinit(t.allocator);
    try t.expectEqualStrings("https://hive.example.org/v1/genomes?chip=M5%20%26%20GPU&arch=caf%C3%A9&backend=cuda%2013", mock.url());
    try t.expectError(error.UrlRefused, hive.Client.init(t.allocator, "https://hive.example.org?x=1", mock.transport(), .{}));
    var long: [hive.max_url_bytes + 1]u8 = @splat('/');
    const prefix = "https://hive.example.org";
    @memcpy(long[0..prefix.len], prefix);
    try t.expectError(error.UrlRefused, hive.Client.init(t.allocator, &long, mock.transport(), .{}));
}

test "security: exact requested identity, negative zero and strict lowercase wire hex" {
    for ([_][]const u8{ "-0", "-0.0", "-0e0", "1e999", "NaN", "Infinity", "-1", "501" }) |gain| {
        const genome = try support.genomeJson(t.allocator, "g1", gain, true);
        defer t.allocator.free(genome);
        try fetchFailure(genome, error.InvalidResponse);
    }
    const other = try support.genomeJson(t.allocator, "other", "1", true);
    defer t.allocator.free(other);
    try fetchFailure(other, error.InvalidResponse);
    const genome = try support.genomeJson(t.allocator, "g1", "1", true);
    defer t.allocator.free(genome);
    for ([_]struct { u8, u8, usize, hive.ClientError }{
        .{ 'a', 'A', 64, error.InvalidResponse }, .{ 'b', 'B', 128, error.MissingSignature },
        .{ 'c', 'C', 64, error.InvalidResponse },
    }) |case| {
        const old = try support.repeatChar(t.allocator, case[0], case[2]);
        defer t.allocator.free(old);
        const new = try support.repeatChar(t.allocator, case[1], case[2]);
        defer t.allocator.free(new);
        const changed = try std.mem.replaceOwned(u8, t.allocator, genome, old, new);
        defer t.allocator.free(changed);
        try fetchFailure(changed, case[3]);
    }
}

fn rejectSecond(_: Allocator, value: std.json.Value) hive.ClientError!void {
    const gid = value.object.get("genome_id").?.string;
    if (std.mem.eql(u8, gid, "g2")) return error.SignatureInvalid;
}
fn oomHook(_: Allocator, _: std.json.Value) hive.ClientError!void {
    return error.OutOfMemory;
}

test "security: verification is fail-closed for both fetch and partially built lists" {
    const g1 = try support.genomeJson(t.allocator, "g1", "1", true);
    defer t.allocator.free(g1);
    const g2 = try support.genomeJson(t.allocator, "g2", "2", true);
    defer t.allocator.free(g2);
    const body = try std.fmt.allocPrint(t.allocator, "{{\"genomes\":[{s},{s}]}}", .{ g1, g2 });
    defer t.allocator.free(body);
    var mock = Mock{ .body = body };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org", mock.transport(), .{ .verify_fn = rejectSecond });
    defer client.deinit();
    try t.expectError(error.SignatureInvalid, client.listGenomes(t.allocator, .{}));
    const fetch = try support.fetchResponse(t.allocator, g2);
    defer t.allocator.free(fetch);
    mock.body = fetch;
    try t.expectError(error.SignatureInvalid, client.fetchGenome(t.allocator, "g2"));
    client.verify_fn = oomHook;
    try t.expectError(error.OutOfMemory, client.fetchGenome(t.allocator, "g2"));
}

fn operation(a: Allocator, kind: u8, body: []const u8) !void {
    var mock = Mock{ .body = body };
    var client = try hive.Client.init(a, "https://hive.example.org", mock.transport(), .{ .bearer_token = "fixture-token" });
    defer client.deinit();
    switch (kind) {
        0 => _ = try client.health(a),
        1 => {
            var g = try client.fetchGenome(a, "g1");
            g.deinit();
        },
        2 => {
            var list = try client.listGenomes(a, .{});
            list.deinit(a);
        },
        3 => _ = try client.publishGenome(a, "{}"),
        4 => _ = try client.submitVote(a, "{}"),
        else => unreachable,
    }
}
fn allocationCase(a: Allocator, kind: u8, body: []const u8, expected: ?hive.ClientError) !void {
    operation(a, kind, body) catch |err| {
        if (expected != null and err == expected.?) return;
        return err;
    };
    try t.expect(expected == null);
}
fn sweep(kind: u8, body: []const u8, expected: ?hive.ClientError) !void {
    var stable = t.FailingAllocator.init(t.allocator, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(stable.allocator(), allocationCase, .{ kind, body, expected });
    try t.expectEqual(stable.allocated_bytes, stable.freed_bytes);
}

test "security: exhaustive allocations balance on successful parsing, malformed responses and response caps" {
    const genome = try support.genomeJson(t.allocator, "g1", "1", true);
    defer t.allocator.free(genome);
    const fetch = try support.fetchResponse(t.allocator, genome);
    defer t.allocator.free(fetch);
    const list = try std.fmt.allocPrint(t.allocator, "{{\"genomes\":[{s}]}}", .{genome});
    defer t.allocator.free(list);
    try sweep(0, health, null);
    try sweep(1, fetch, null);
    try sweep(2, list, null);
    try sweep(3, mutation, null);
    try sweep(4, mutation, null);
    for ([_][]const u8{ "{broken", "{}{}", "{\"ok\":true,\"ok\":false}", "{\"x\":\"\\ud800\"}", "\xff" }) |bad| {
        try sweep(0, bad, error.InvalidResponse);
    }
    const huge = try support.repeatChar(t.allocator, ' ', hive.max_response_bytes + 1);
    defer t.allocator.free(huge);
    try sweep(0, huge, error.ResponseTooLarge);
}

const Once = struct {
    failing: t.FailingAllocator,
    fn allocator(self: *Once) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *Once = @ptrCast(@alignCast(ctx));
        const result = self.failing.allocator().rawAlloc(n, alignment, ra);
        if (result == null) self.failing.fail_index = std.math.maxInt(usize);
        return result;
    }
    fn resize(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) bool {
        return false;
    }
    fn remap(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
        return null;
    }
    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self: *Once = @ptrCast(@alignCast(ctx));
        self.failing.allocator().rawFree(memory, alignment, ra);
    }
};

test "security: transient allocation failures propagate without being classified as malformed responses" {
    var count = Once{ .failing = t.FailingAllocator.init(t.allocator, .{}) };
    try operation(count.allocator(), 0, health);
    for (0..count.failing.alloc_index) |index| {
        var once = Once{ .failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = index }) };
        try t.expectError(error.OutOfMemory, operation(once.allocator(), 0, health));
        try t.expectEqual(once.failing.allocated_bytes, once.failing.freed_bytes);
    }
}

test "security: Ed25519 helper accepts established-library signatures and rejects uppercase encoding" {
    const Ed = std.crypto.sign.Ed25519;
    const pair = try Ed.KeyPair.generateDeterministic(@splat(7));
    const sig = try pair.sign("hive-message", null);
    const key_hex = std.fmt.bytesToHex(pair.public_key.toBytes(), .lower);
    const sig_hex = std.fmt.bytesToHex(sig.toBytes(), .lower);
    const upper_key = std.fmt.bytesToHex(pair.public_key.toBytes(), .upper);
    const upper_sig = std.fmt.bytesToHex(sig.toBytes(), .upper);
    try t.expect(hive.verifyEd25519Hex(&key_hex, "hive-message", &sig_hex));
    try t.expect(!hive.verifyEd25519Hex(&upper_key, "hive-message", &sig_hex));
    try t.expect(!hive.verifyEd25519Hex(&key_hex, "hive-message", &upper_sig));
}

test "security: malformed hardware and path-injecting or oversized genome ids are refused" {
    const genome = try support.genomeJson(t.allocator, "g1", "1", true);
    defer t.allocator.free(genome);
    for ([_]struct { []const u8, []const u8 }{ .{ "apple-m5", "---" }, .{ "metal", "   " } }) |case| {
        const changed = try std.mem.replaceOwned(u8, t.allocator, genome, case[0], case[1]);
        defer t.allocator.free(changed);
        try fetchFailure(changed, error.InvalidResponse);
    }
    var mock = Mock{ .body = "{}" };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org", mock.transport(), .{});
    defer client.deinit();
    for ([_][]const u8{ "%2f", "a?x=y", "a#fragment", "a\\b", "a\x00b" }) |id| {
        try t.expectError(error.InvalidGenomeId, client.fetchGenome(t.allocator, id));
    }
    var id: [65]u8 = @splat('a');
    try t.expectError(error.InvalidGenomeId, client.fetchGenome(t.allocator, &id));
    try t.expectEqual(@as(usize, 0), mock.calls);
    const long_genome = try support.genomeJson(t.allocator, id[0..64], "1", true);
    defer t.allocator.free(long_genome);
    const body = try support.fetchResponse(t.allocator, long_genome);
    defer t.allocator.free(body);
    mock.body = body;
    var got = try client.fetchGenome(t.allocator, id[0..64]);
    got.deinit();
}
