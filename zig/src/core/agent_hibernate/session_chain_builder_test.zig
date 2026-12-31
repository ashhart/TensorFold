//! Host tests for native Zig turn-chained session receipt builder, Ed25519 signer, and tamper/fork controls (Refs
const std = @import("std");
const sc = @import("session_chain.zig");
const b = @import("session_chain_builder.zig");
const t = std.testing;

fn testKeyPair() sc.Ed25519.KeyPair {
    const seed: [32]u8 = @splat(0x42);
    return sc.Ed25519.KeyPair.generateDeterministic(seed) catch unreachable;
}

fn replaceOnce(gpa: std.mem.Allocator, hay: []const u8, needle: []const u8, rep: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, hay, needle) orelse return error.NeedleNotFound;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, hay[0..idx]);
    try out.appendSlice(gpa, rep);
    try out.appendSlice(gpa, hay[idx + needle.len ..]);
    return out.toOwnedSlice(gpa);
}

fn sampleEngine(adapter: ?[]const u8) b.EngineSpec {
    return .{
        .version = "1.5.3",
        .backend = "metal",
        .tp_ranks = 1,
        .model = "Qwen4-35B-A3B",
        .adapter_sha256 = adapter,
    };
}

test "session_chain_builder: multi-turn signed chain binds prior receipts, state, tools, and resumes cleanly" {
    const gpa = t.allocator;
    const kp = testKeyPair();
    const cfg_digest = b.hashBytes("{\"model_type\":\"qwen4\",\"hidden_size\":3072}");
    const p0 = b.hashBytes("turn 0 prompt");
    const p1 = b.hashBytes("turn 1 prompt");
    const p2 = b.hashBytes("turn 2 prompt");
    const s0 = b.hashBytes("{\"slot\":0}");
    const s1 = b.hashBytes("state-1");
    const s2 = b.hashBytes("state-2");
    const snap1 = b.hashBytes("tfsnap-1");

    var builder = try b.ChainBuilder.init(gpa, "sess-agent-0001");
    defer builder.deinit();

    const r0 = try builder.appendTurn(.{
        .prompt_sha256 = &p0,
        .tokens_in = 64,
        .seed = 7,
        .temperature = 0.0,
        .response_tokens = &.{ 10, 20, 30 },
        .finish_reason = "tool_calls",
        .tool_calls = &.{.{ .name = "search", .args_json = "{\"q\":\"receipts\",\"limit\":3}" }},
        .state = .{ .state_sha256 = &s0, .kv_fork_id = "kvf_0123456789abcdef0123456789abcdef", .descriptor_json = "{\"slot\":0}" },
        .engine = sampleEngine(&cfg_digest),
    }, kp);
    var r0_copy: [64]u8 = undefined;
    @memcpy(&r0_copy, r0);

    const r1 = try builder.appendTurn(.{
        .prompt_sha256 = &p1,
        .tokens_in = 92,
        .temperature = 0.25,
        .response_tokens = &.{ 40, 50 },
        .finish_reason = "stop",
        .state = .{ .state_sha256 = &s1, .tfsnap_sha256 = &snap1 },
        .engine = sampleEngine(&cfg_digest),
    }, kp);
    try t.expect(!std.mem.eql(u8, &r0_copy, r1));
    try t.expectEqual(@as(usize, 2), builder.turnCount());

    const json2 = try builder.toJson(gpa);
    defer gpa.free(json2);

    const sum2 = try b.verifyStrict(gpa, json2, kp.public_key.bytes);
    try t.expectEqual(@as(usize, 2), sum2.turns);
    try t.expectEqual(@as(usize, 2), sum2.signatures_present);
    try t.expectEqualStrings(builder.headHex().?, &sum2.head);

    // Resume from verified serialized chain and append turn 2.
    var resumed = try b.ChainBuilder.fromExisting(gpa, json2, kp.public_key.bytes);
    defer resumed.deinit();
    _ = try resumed.appendTurn(.{
        .prompt_sha256 = &p2,
        .tokens_in = 128,
        .response_tokens = &.{ 60, 70, 80 },
        .finish_reason = "stop",
        .state = .{ .state_sha256 = &s2 },
        .engine = sampleEngine(&cfg_digest),
    }, kp);
    const json3 = try resumed.toJson(gpa);
    defer gpa.free(json3);

    var ver = try sc.verifyChain(gpa, json3, .{ .expected_pubkey = kp.public_key.bytes });
    defer ver.deinit();
    try t.expect(ver.passed());
    try t.expectEqual(@as(usize, 3), ver.turns);
    try t.expectEqual(@as(usize, 3), ver.signatures_present);
    try t.expectEqualStrings("-", ver.rows[0].parent);
    try t.expectEqualStrings(r0_copy[0..12], ver.rows[1].parent);
    try t.expectEqualStrings(sum2.head[0..12], ver.rows[2].parent);
}

test "session_chain_builder: strict verification rejects tampering, gaps, forks, reordering, and bad signatures" {
    const gpa = t.allocator;
    const kp = testKeyPair();
    const wrong_kp = sc.Ed25519.KeyPair.generateDeterministic(@splat(0x99)) catch unreachable;
    const p0 = b.hashBytes("p0");
    const p1 = b.hashBytes("p1");
    const p2 = b.hashBytes("p2");
    const s0 = b.hashBytes("s0");
    const s1 = b.hashBytes("s1");
    const s2 = b.hashBytes("s2");

    var builder = try b.ChainBuilder.init(gpa, "sess-neg-ctrl-01");
    defer builder.deinit();
    const r0_slice = try builder.appendTurn(.{
        .prompt_sha256 = &p0,
        .tokens_in = 10,
        .response_tokens = &.{ 1, 2 },
        .state = .{ .state_sha256 = &s0 },
        .engine = sampleEngine(null),
    }, kp);
    var r0: [64]u8 = undefined;
    @memcpy(&r0, r0_slice);
    const r1_slice = try builder.appendTurn(.{
        .prompt_sha256 = &p1,
        .tokens_in = 20,
        .response_tokens = &.{ 3, 4 },
        .state = .{ .state_sha256 = &s1 },
        .engine = sampleEngine(null),
    }, kp);
    var r1: [64]u8 = undefined;
    @memcpy(&r1, r1_slice);
    _ = try builder.appendTurn(.{
        .prompt_sha256 = &p2,
        .tokens_in = 30,
        .response_tokens = &.{ 5, 6 },
        .state = .{ .state_sha256 = &s2 },
        .engine = sampleEngine(null),
    }, kp);
    const good = try builder.toJson(gpa);
    defer gpa.free(good);

    // 1. Wrong public key fails closed.
    try t.expectError(error.VerificationFailed, b.verifyStrict(gpa, good, wrong_kp.public_key.bytes));

    // 2. Prompt tamper breaks chain head / parent receipt binding.
    var bad_p0 = p0;
    bad_p0[0] = if (bad_p0[0] == 'a') 'b' else 'a';
    const prompt_tamper = try replaceOnce(gpa, good, &p0, &bad_p0);
    defer gpa.free(prompt_tamper);
    try t.expectError(error.VerificationFailed, b.verifyStrict(gpa, prompt_tamper, null));

    // 3. Output token tamper breaks tokens_sha256.
    const tok_tamper = try replaceOnce(gpa, good, "\"tokens\":[3,4]", "\"tokens\":[3,9]");
    defer gpa.free(tok_tamper);
    try t.expectError(error.VerificationFailed, b.verifyStrict(gpa, tok_tamper, null));

    // 4. Model/config tamper breaks receipt binding.
    const model_tamper = try replaceOnce(gpa, good, "Qwen4-35B-A3B", "Qwen4-99B-A3B");
    defer gpa.free(model_tamper);
    try t.expectError(error.VerificationFailed, b.verifyStrict(gpa, model_tamper, null));

    // 5. Turn-index gap (turn 1 -> turn 5) fails closed.
    const gap_doc = try replaceOnce(gpa, good, "\"turn_index\":1", "\"turn_index\":5");
    defer gpa.free(gap_doc);
    try t.expectError(error.VerificationFailed, b.verifyStrict(gpa, gap_doc, null));

    // 6. Forked parent_receipt_sha256 (turn 2 points to turn 0 instead of turn 1) fails closed.
    const fork_needle = try std.fmt.allocPrint(gpa, "\"parent_receipt_sha256\":\"{s}\"", .{r1});
    defer gpa.free(fork_needle);
    const fork_rep = try std.fmt.allocPrint(gpa, "\"parent_receipt_sha256\":\"{s}\"", .{r0});
    defer gpa.free(fork_rep);
    const fork_doc = try replaceOnce(gpa, good, fork_needle, fork_rep);
    defer gpa.free(fork_doc);
    try t.expectError(error.VerificationFailed, b.verifyStrict(gpa, fork_doc, null));

    // 7. Reordered turns ([turn0, turn2, turn1]) fails closed.
    var parsed = try sc.parseDocument(gpa, good);
    defer parsed.deinit();
    const turns = parsed.value.object.getPtr("turns").?.array.items;
    std.mem.swap(std.json.Value, &turns[1], &turns[2]);
    const reordered = try sc.canonicalJson(gpa, parsed.value);
    defer gpa.free(reordered);
    try t.expectError(error.VerificationFailed, b.verifyStrict(gpa, reordered, null));

    // 8. Builder input validation rejects bad session ID, bad hex, mismatched token digest, and empty toJson.
    try t.expectError(error.InvalidSessionId, b.ChainBuilder.init(gpa, "short"));
    var empty_b = try b.ChainBuilder.init(gpa, "sess-empty-0001");
    defer empty_b.deinit();
    try t.expectError(error.EmptyChain, empty_b.toJson(gpa));
    try t.expectError(error.TokensHashMismatch, empty_b.appendTurn(.{
        .prompt_sha256 = &p0,
        .tokens_in = 1,
        .response_tokens = &.{1},
        .response_tokens_sha256 = &p0,
        .state = .{ .state_sha256 = &s0 },
        .engine = sampleEngine(null),
    }, null));
    try t.expectError(error.VerificationFailed, b.ChainBuilder.fromExisting(gpa, fork_doc, null));
}

test "session_chain_builder: zero leaks across allocation failures" {
    const run = struct {
        fn f(a: std.mem.Allocator) !void {
            const p0 = b.hashBytes("oom-p0");
            const s0 = b.hashBytes("oom-s0");
            const p1 = b.hashBytes("oom-p1");
            const s1 = b.hashBytes("oom-s1");
            var builder = try b.ChainBuilder.init(a, "sess-oom-check-01");
            defer builder.deinit();
            _ = try builder.appendTurn(.{
                .prompt_sha256 = &p0,
                .tokens_in = 4,
                .response_tokens = &.{ 1, 2 },
                .state = .{ .state_sha256 = &s0 },
                .engine = sampleEngine(null),
            }, null);
            _ = try builder.appendTurn(.{
                .prompt_sha256 = &p1,
                .tokens_in = 8,
                .response_tokens = &.{ 3, 4 },
                .state = .{ .state_sha256 = &s1 },
                .engine = sampleEngine(null),
            }, null);
            const raw = try builder.toJson(a);
            defer a.free(raw);
            _ = try b.verifyStrict(a, raw, null);
        }
    }.f;
    try t.checkAllAllocationFailures(t.allocator, run, .{});
}
