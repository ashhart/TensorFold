//! Host tests for the v0 session-receipt chain emitter.
const std = @import("std");
const emit = @import("session_chain_emit.zig");
const sc = @import("session_chain.zig");
const canon = @import("session_chain_canon.zig");
const sc_test = @import("session_chain_test.zig");
const t = std.testing;

fn baseInput(session_id: []const u8) emit.TurnInput {
    return .{
        .session_id = session_id,
        .engine_model = "qwen-test-7b",
        .engine_version = "1.4.10",
        .prompt_sha256 = @splat(0x11),
        .tokens_in = 4,
        .tokens = &[_]u32{ 1, 2, 3, 4 },
        .state = @splat(0x22),
        .tfsnap = @splat(0x33),
    };
}

fn appendInput(state_byte: u8, parent: [32]u8, sid: []const u8) emit.TurnInput {
    var in = baseInput(sid);
    in.state = @splat(state_byte);
    in.parent_state = parent;
    in.tfsnap = @splat(0x34);
    in.prompt_sha256 = @splat(0x12);
    in.tokens_in = 7;
    in.tokens = &[_]u32{ 5, 6, 7 };
    return in;
}

fn replaceFirst(gpa: std.mem.Allocator, input: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, input, needle) orelse return error.NotFound;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, input[0..idx]);
    try out.appendSlice(gpa, replacement);
    try out.appendSlice(gpa, input[idx + needle.len ..]);
    return out.toOwnedSlice(gpa);
}

fn expectValid(gpa: std.mem.Allocator, bytes: []const u8, pubkey: ?[32]u8) !void {
    var res = try sc.verifyChain(gpa, bytes, .{ .expected_pubkey = pubkey });
    defer res.deinit();
    try t.expect(res.passed());
}

fn expectCanonicalRoundTrip(gpa: std.mem.Allocator, bytes: []const u8) !void {
    var parsed = try canon.parseDocument(gpa, bytes);
    defer parsed.deinit();
    const again = try canon.canonicalJson(gpa, parsed.value);
    defer gpa.free(again);
    try t.expectEqualStrings(bytes, again);
}

test "session_emit: turn 0 passes verifyChain, is deterministic, canonical, and head is turn 0 receipt" {
    const gpa = t.allocator;
    const in = baseInput("sess-emit-0001");
    const a = try emit.newChain(gpa, in, null);
    defer gpa.free(a);
    const b = try emit.newChain(gpa, in, null);
    defer gpa.free(b);
    try t.expectEqualStrings(a, b);
    try expectCanonicalRoundTrip(gpa, a);
    try expectValid(gpa, a, null);

    var res = try sc.verifyChain(gpa, a, .{});
    defer res.deinit();
    try t.expectEqual(@as(usize, 1), res.turns);
    try t.expectEqualStrings("sess-emit-0001", res.session);
    try t.expectEqualStrings("length", res.rows[0].finish);
    try t.expectEqualStrings("-", res.rows[0].parent);
    const head = try emit.chainHead(gpa, a);
    defer gpa.free(head);
    try t.expectEqualStrings(res.head.?, head);
    try t.expectEqualStrings(res.rows[0].receipt, head);
    try t.expectEqual(@as(usize, 1), try emit.chainTurnCount(gpa, a));
}

test "session_emit: append turn 1 links receipt chain and inherits session id" {
    const gpa = t.allocator;
    const first = try emit.newChain(gpa, baseInput("sess-emit-0002"), null);
    defer gpa.free(first);
    const second = try emit.appendTurn(gpa, first, appendInput(0x44, @splat(0x22), ""), null);
    defer gpa.free(second);
    try expectCanonicalRoundTrip(gpa, second);
    try expectValid(gpa, second, null);

    var res1 = try sc.verifyChain(gpa, first, .{});
    defer res1.deinit();
    var res2 = try sc.verifyChain(gpa, second, .{});
    defer res2.deinit();
    try t.expectEqual(@as(usize, 2), res2.turns);
    try t.expectEqualStrings("sess-emit-0002", res2.session);
    try t.expectEqualStrings(res1.rows[0].receipt[0..12], res2.rows[1].parent);
    try t.expectEqualStrings(res2.rows[1].receipt, res2.head.?);
    try t.expectEqual(@as(usize, 2), try emit.chainTurnCount(gpa, second));
    const head = try emit.chainHead(gpa, second);
    defer gpa.free(head);
    try t.expectEqualStrings(res2.head.?, head);
}

test "session_emit: wrong parent state refuses and leaves the input chain untouched" {
    const gpa = t.allocator;
    const first = try emit.newChain(gpa, baseInput("sess-emit-0003"), null);
    defer gpa.free(first);
    const before = try gpa.dupe(u8, first);
    defer gpa.free(before);
    try t.expectError(error.ParentStateMismatch, emit.appendTurn(gpa, first, appendInput(0x44, @splat(0x99), ""), null));
    try t.expectEqualStrings(before, first);
    try expectValid(gpa, first, null);
    try t.expectEqual(@as(usize, 1), try emit.chainTurnCount(gpa, first));
    var missing = appendInput(0x44, @splat(0x22), "");
    missing.parent_state = null;
    try t.expectError(error.ParentStateMismatch, emit.appendTurn(gpa, first, missing, null));
}

test "session_emit: signed chains verify with the expected key and unsigned chains fail closed" {
    const gpa = t.allocator;
    const kp = try emit.Ed25519.KeyPair.generateDeterministic(@splat(7));
    const pk_bytes = kp.public_key.toBytes();
    const other = try emit.Ed25519.KeyPair.generateDeterministic(@splat(8));
    const sid = "sess-emit-0004";
    const first = try emit.newChain(gpa, baseInput(sid), kp);
    defer gpa.free(first);
    try expectValid(gpa, first, pk_bytes);
    const second = try emit.appendTurn(gpa, first, appendInput(0x44, @splat(0x22), sid), kp);
    defer gpa.free(second);
    try expectCanonicalRoundTrip(gpa, second);
    try expectValid(gpa, second, pk_bytes);
    try t.expectError(error.VerifyFailed, emit.appendTurn(gpa, first, appendInput(0x44, @splat(0x22), sid), other));

    var res = try sc.verifyChain(gpa, second, .{ .expected_pubkey = pk_bytes });
    defer res.deinit();
    try t.expect(res.passed());
    try t.expectEqual(@as(usize, 2), res.signatures_present);

    const unsigned = try emit.newChain(gpa, baseInput(sid), null);
    defer gpa.free(unsigned);
    var fail = try sc.verifyChain(gpa, unsigned, .{ .expected_pubkey = pk_bytes });
    defer fail.deinit();
    try t.expect(!fail.passed());
}

test "session_emit: tampered or malformed chain refuses append" {
    const gpa = t.allocator;
    const first = try emit.newChain(gpa, baseInput("sess-emit-0005"), null);
    defer gpa.free(first);
    const tampered = try replaceFirst(gpa, first, "\"tokens\":[1,2,3,4]", "\"tokens\":[1,2,3,5]");
    defer gpa.free(tampered);
    var res = try sc.verifyChain(gpa, tampered, .{});
    defer res.deinit();
    try t.expect(!res.passed());
    try t.expectError(error.InvalidChain, emit.appendTurn(gpa, tampered, appendInput(0x44, @splat(0x22), ""), null));
    try t.expectError(error.InvalidChain, emit.appendTurn(gpa, "{\"chain_version\":\"0\"}", appendInput(0x44, @splat(0x22), ""), null));
    try t.expectError(error.InvalidChain, emit.appendTurn(gpa, "not json", appendInput(0x44, @splat(0x22), ""), null));
}

test "session_emit: session id checks refuse bad ids and mismatched appends" {
    const gpa = t.allocator;
    try t.expect(emit.validSessionId("abcd-123"));
    try t.expect(emit.validSessionId("sess-emit-0006"));
    try t.expect(emit.validSessionId("A.b_c-9zZ"));
    try t.expect(!emit.validSessionId("short"));
    try t.expect(!emit.validSessionId("bad:session"));
    try t.expect(!emit.validSessionId("bad session"));
    try t.expect(!emit.validSessionId("01234567890123456789012345678901234567890123456789012345678901234"));
    try t.expectError(error.InvalidSessionId, emit.newChain(gpa, baseInput("bad:session"), null));

    const first = try emit.newChain(gpa, baseInput("sess-emit-0006"), null);
    defer gpa.free(first);
    try t.expectError(error.SessionIdMismatch, emit.appendTurn(gpa, first, appendInput(0x44, @splat(0x22), "sess-other-01"), null));
    try t.expectError(error.InvalidSessionId, emit.appendTurn(gpa, first, appendInput(0x44, @splat(0x22), "bad:session"), null));
    var with_parent = baseInput("sess-emit-0007");
    with_parent.parent_state = @splat(0x22);
    try t.expectError(error.UnexpectedParentState, emit.newChain(gpa, with_parent, null));
}

test "session_emit: greedy nulls, seeded temperature text, and default length finish reason" {
    const gpa = t.allocator;
    const greedy = try emit.newChain(gpa, baseInput("sess-emit-0008"), null);
    defer gpa.free(greedy);
    try t.expect(std.mem.indexOf(u8, greedy, "\"seed\":null,\"temperature\":null") != null);
    try t.expect(std.mem.indexOf(u8, greedy, "\"finish_reason\":\"length\"") != null);
    try t.expect(std.mem.indexOf(u8, greedy, "\"tool_calls\":[]") != null);
    try t.expect(std.mem.indexOf(u8, greedy, "\"tp_ranks\":1") != null);
    try t.expect(std.mem.indexOf(u8, greedy, "\"kv_fork_id\":null") != null);
    try t.expect(std.mem.indexOf(u8, greedy, "\"signature\":null") != null);

    var seeded = baseInput("sess-emit-0009");
    seeded.seed = 42;
    seeded.temperature = 0.7;
    seeded.kv_fork_id = "kvf_0123456789abcdef0123456789abcdef";
    const out = try emit.newChain(gpa, seeded, null);
    defer gpa.free(out);
    try t.expect(std.mem.indexOf(u8, out, "\"seed\":42,\"temperature\":0.7") != null);
    try t.expect(std.mem.indexOf(u8, out, "\"kv_fork_id\":\"kvf_0123456789abcdef0123456789abcdef\"") != null);
    try expectValid(gpa, out, null);
    try expectCanonicalRoundTrip(gpa, out);

    var bad_kv = baseInput("sess-emit-0009");
    bad_kv.kv_fork_id = "kvf_XYZ";
    try t.expectError(error.InvalidKvForkId, emit.newChain(gpa, bad_kv, null));
    var bad_temp = baseInput("sess-emit-0009");
    bad_temp.temperature = -1.0;
    try t.expectError(error.InvalidTemperature, emit.newChain(gpa, bad_temp, null));
    bad_temp.temperature = std.math.nan(f64);
    try t.expectError(error.InvalidTemperature, emit.newChain(gpa, bad_temp, null));
    var bad_fin = baseInput("sess-emit-0009");
    bad_fin.finish_reason = "";
    try t.expectError(error.InvalidFinishReason, emit.newChain(gpa, bad_fin, null));
    var bad_engine = baseInput("sess-emit-0009");
    bad_engine.engine_model = "";
    try t.expectError(error.InvalidEngine, emit.newChain(gpa, bad_engine, null));
}

test "session_emit: notes on a golden-fixture chain survive append and the golden head links" {
    const gpa = t.allocator;
    const noted = try replaceFirst(gpa, sc_test.golden_json, "\"notes\":null", "\"notes\":{\"label\":\"keep\",\"n\":1}");
    defer gpa.free(noted);
    try expectValid(gpa, noted, null);

    var parent: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&parent, "98d1c27082bfac4e3e907d59ca98ba31a99e39c3e86ea39ea28d9ad42d121a56");
    const in = appendInput(0x55, parent, "");
    const out = try emit.appendTurn(gpa, noted, in, null);
    defer gpa.free(out);
    try expectCanonicalRoundTrip(gpa, out);
    try expectValid(gpa, out, null);

    var res = try sc.verifyChain(gpa, out, .{});
    defer res.deinit();
    try t.expectEqual(@as(usize, 4), res.turns);
    try t.expectEqualStrings("sess-0000-0000-0001", res.session);
    try t.expectEqualStrings(sc_test.golden_head[0..12], res.rows[3].parent);
    try t.expectEqualStrings("length", res.rows[3].finish);
    try t.expect(std.mem.indexOf(u8, out, "\"notes\":{\"label\":\"keep\",\"n\":1}") != null);
    try t.expectEqual(@as(usize, 3), std.mem.count(u8, out, "\"notes\":null"));
}

test "session_emit: chain flag parser consumes values and reports missing values" {
    var flags: emit.ChainFlags = .{};
    const args1 = [_][]const u8{ "--chain", "chain.json", "--session-id", "sess-emit-0011" };
    var i: usize = 0;
    try t.expectEqual(emit.ChainFlagOutcome.matched, emit.parseChainFlag(&args1, &i, &flags));
    try t.expectEqual(@as(usize, 1), i);
    i += 1;
    try t.expectEqual(emit.ChainFlagOutcome.matched, emit.parseChainFlag(&args1, &i, &flags));
    try t.expectEqual(@as(usize, 3), i);
    try t.expectEqualStrings("chain.json", flags.chain_path.?);
    try t.expectEqualStrings("sess-emit-0011", flags.session_id.?);

    var idx_model: usize = 0;
    const args2 = [_][]const u8{ "--model", "m.gguf", "--chain" };
    try t.expectEqual(emit.ChainFlagOutcome.not_chain, emit.parseChainFlag(&args2, &idx_model, &flags));
    var idx_tail: usize = 2;
    try t.expectEqual(emit.ChainFlagOutcome.missing_value, emit.parseChainFlag(&args2, &idx_tail, &flags));
    try t.expectEqual(@as(usize, 2), idx_tail);
}

test "session_emit: generated turn canonical bytes match Python-style sorted compact JSON" {
    const gpa = t.allocator;
    const out = try emit.newChain(gpa, baseInput("sess-emit-0010"), null);
    defer gpa.free(out);
    try t.expect(std.mem.startsWith(u8, out, "{\"chain_version\":\"0\",\"head\":\""));
    try t.expect(std.mem.indexOf(u8, out, "\"engine\":{\"adapter_sha256\":null,\"backend\":\"cpu\",\"model\":\"qwen-test-7b\",\"tp_ranks\":1,\"version\":\"1.4.10\"}") != null);
    try t.expect(std.mem.indexOf(u8, out, "\"request\":{\"prompt_sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"seed\":null,\"temperature\":null,\"tokens_in\":4}") != null);
    try t.expect(std.mem.indexOf(u8, out, "\"response\":{\"finish_reason\":\"length\",\"tokens\":[1,2,3,4],\"tokens_sha256\":\"") != null);
    try t.expect(std.mem.indexOf(u8, out, "\"state\":{\"descriptor\":null,\"kv_fork_id\":null,\"parent_state_sha256\":null,\"state_sha256\":\"2222222222222222222222222222222222222222222222222222222222222222\",\"tfsnap_sha256\":\"3333333333333333333333333333333333333333333333333333333333333333\"}") != null);
    try t.expect(std.mem.endsWith(u8, out, ",\"version\":\"0\"}]}"));
    try t.expect(std.mem.lastIndexOf(u8, out, ",") != null);
}

// ---- session receipt chain review-fix tests ----

test "session_emit: mixed signing refuses to append and leaves the chain untouched" {
    const gpa = t.allocator;
    const kp = try emit.Ed25519.KeyPair.generateDeterministic(@splat(9));
    const pk_bytes = kp.public_key.toBytes();
    const sid = "sess-emit-mix1";

    const signed = try emit.newChain(gpa, baseInput(sid), kp);
    defer gpa.free(signed);
    const signed_before = try gpa.dupe(u8, signed);
    defer gpa.free(signed_before);
    try t.expectError(error.MixedSigning, emit.appendTurn(gpa, signed, appendInput(0x44, @splat(0x22), sid), null));
    try t.expectEqualStrings(signed_before, signed);
    try expectValid(gpa, signed, pk_bytes);

    const unsigned = try emit.newChain(gpa, baseInput(sid), null);
    defer gpa.free(unsigned);
    const unsigned_before = try gpa.dupe(u8, unsigned);
    defer gpa.free(unsigned_before);
    try t.expectError(error.MixedSigning, emit.appendTurn(gpa, unsigned, appendInput(0x44, @splat(0x22), sid), kp));
    try t.expectEqualStrings(unsigned_before, unsigned);
    try expectValid(gpa, unsigned, null);
}
