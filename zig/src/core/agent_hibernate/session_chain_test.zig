//! Host tests for the v0 session-receipt chain verifier (golden vector + negative controls).
const std = @import("std");
const sc = @import("session_chain.zig");
const t = std.testing;

pub const golden_head = "1521eda97a724422eb5f2629923a2a3ee60878ed8dead2fc37d7dfe009e7c39d";

pub const golden_json =
    \\{"chain_version":"0","session_id":"sess-0000-0000-0001","head":"1521eda97a724422eb5f2629923a2a3ee60878ed8dead2fc37d7dfe009e7c39d","turns":[{"version":"0","session_id":"sess-0000-0000-0001","turn_index":0,"parent_receipt_sha256":null,"request":{"prompt_sha256":"b471b5dc9022ace887d13967942f4a4f33f4acb395811223a7eb321861bb18b9","tokens_in":120,"seed":null,"temperature":0.0},"response":{"tokens_sha256":"2cf1ee462c2e4d4d71708e98fada31a1e3ac05105e151d5587c1a748b973c32c","tokens":[100,200,300],"finish_reason":"stop","tool_calls":[{"name":"lookup","args_sha256":"d4aae3ea4034e70210778c4ae2ceaca659a62d870eba9f3c0b57559be7a1ea89","args":{"table":"rows","row":0}}]},"state":{"state_sha256":"98ffcc48a563840baf7f0b72020ffb77035034ba530753522bbfc54cd5dd3278","parent_state_sha256":null,"tfsnap_sha256":null,"kv_fork_id":null,"descriptor":{"snapshot":"tfsnap","slot":0}},"engine":{"version":"1.0.0","backend":"cpu","tp_ranks":1,"model":"Example-Model","adapter_sha256":null},"signature":null,"notes":null},{"version":"0","session_id":"sess-0000-0000-0001","turn_index":1,"parent_receipt_sha256":"8cc0e20d75643a1661578c3e697020897d3b85e808b7ce4e0c6a723cc85b5f10","request":{"prompt_sha256":"7ed65932e8020d4d9f9f6a3685dd16ea62b9bd0477726edcf734750de827e343","tokens_in":121,"seed":null,"temperature":0.0},"response":{"tokens_sha256":"aa6456bf410e6b617b2c6048f43e5f091143d532fdb862e28fd9a4060e98bd39","tokens":[101,201,301],"finish_reason":"stop","tool_calls":[{"name":"lookup","args_sha256":"233cd0f03377da051d4ac9cf5a4419d47588d6c8fc121892877c73b40bdc044a","args":{"table":"rows","row":1}}]},"state":{"state_sha256":"a1248bec75420ad51680a88483cb7e9e7a339638dbdc5aeaa5b8098a824c74a8","parent_state_sha256":"98ffcc48a563840baf7f0b72020ffb77035034ba530753522bbfc54cd5dd3278","tfsnap_sha256":null,"kv_fork_id":null,"descriptor":{"snapshot":"tfsnap","slot":1}},"engine":{"version":"1.0.0","backend":"cpu","tp_ranks":1,"model":"Example-Model","adapter_sha256":null},"signature":null,"notes":null},{"version":"0","session_id":"sess-0000-0000-0001","turn_index":2,"parent_receipt_sha256":"fc6ddb788ef9b867572f16c62b0453f8f173e91fc83ffb9008b77a4c599d7a66","request":{"prompt_sha256":"4fa87b9db139b966f397df83744edc0242967c6b0aac4f5edb71a35202daf7bf","tokens_in":122,"seed":null,"temperature":0.0},"response":{"tokens_sha256":"9a488a15a1c203873e9ab29f36ecc3828b5f10e91c7b941bcd39ae270a2a13f1","tokens":[102,202,302],"finish_reason":"stop","tool_calls":[{"name":"lookup","args_sha256":"f12ede64b88b791fdd332ef43ddf0b86090daba1ecd6311359509c4b68c6ace5","args":{"table":"rows","row":2}}]},"state":{"state_sha256":"98d1c27082bfac4e3e907d59ca98ba31a99e39c3e86ea39ea28d9ad42d121a56","parent_state_sha256":"a1248bec75420ad51680a88483cb7e9e7a339638dbdc5aeaa5b8098a824c74a8","tfsnap_sha256":null,"kv_fork_id":null,"descriptor":{"snapshot":"tfsnap","slot":2}},"engine":{"version":"1.0.0","backend":"cpu","tp_ranks":1,"model":"Example-Model","adapter_sha256":null},"signature":null,"notes":null}]}
;

const turn0_canonical_py = "{\"engine\":{\"adapter_sha256\":null,\"backend\":\"cpu\",\"model\":\"Example-Model\",\"tp_ranks\":1,\"version\":\"1.0.0\"},\"notes\":null,\"parent_receipt_sha256\":null,\"request\":{\"prompt_sha256\":\"b471b5dc9022ace887d13967942f4a4f33f4acb395811223a7eb321861bb18b9\",\"seed\":null,\"temperature\":0.0,\"tokens_in\":120},\"response\":{\"finish_reason\":\"stop\",\"tokens\":[100,200,300],\"tokens_sha256\":\"2cf1ee462c2e4d4d71708e98fada31a1e3ac05105e151d5587c1a748b973c32c\",\"tool_calls\":[{\"args\":{\"row\":0,\"table\":\"rows\"},\"args_sha256\":\"d4aae3ea4034e70210778c4ae2ceaca659a62d870eba9f3c0b57559be7a1ea89\",\"name\":\"lookup\"}]},\"session_id\":\"sess-0000-0000-0001\",\"signature\":null,\"state\":{\"descriptor\":{\"slot\":0,\"snapshot\":\"tfsnap\"},\"kv_fork_id\":null,\"parent_state_sha256\":null,\"state_sha256\":\"98ffcc48a563840baf7f0b72020ffb77035034ba530753522bbfc54cd5dd3278\",\"tfsnap_sha256\":null},\"turn_index\":0,\"version\":\"0\"}";

const signature_template = "{\"alg\":\"ed25519\",\"domain\":\"tensorfold-session-receipt-v0\",\"public_key\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"signature\":\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"}";
const pub_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const sig_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const sig_b_short = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn replaceFirst(gpa: std.mem.Allocator, input: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, input, needle) orelse return error.NotFound;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, input[0..idx]);
    try out.appendSlice(gpa, replacement);
    try out.appendSlice(gpa, input[idx + needle.len ..]);
    return out.toOwnedSlice(gpa);
}

fn replaceLast(gpa: std.mem.Allocator, input: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const idx = std.mem.lastIndexOf(u8, input, needle) orelse return error.NotFound;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, input[0..idx]);
    try out.appendSlice(gpa, replacement);
    try out.appendSlice(gpa, input[idx + needle.len ..]);
    return out.toOwnedSlice(gpa);
}

fn expectFailure(result: *const sc.VerifyResult, name: []const u8, where: ?[]const u8) !void {
    try t.expect(!result.passed());
    for (result.failures) |f| {
        if (std.mem.eql(u8, f.name, name) and (where == null or std.mem.indexOf(u8, f.where, where.?) != null)) return;
    }
    std.debug.print("missing failure name={s} where={?s} (got {d} failures)\n", .{ name, where, result.failures.len });
    for (result.failures) |f| std.debug.print("  FAIL {s} {s} {s}\n", .{ f.where, f.name, f.detail });
    return error.MissingFailure;
}

fn expectMutationFailure(gpa: std.mem.Allocator, base: []const u8, needle: []const u8, replacement: []const u8, name: []const u8, where: ?[]const u8) !void {
    const mutated = try replaceFirst(gpa, base, needle, replacement);
    defer gpa.free(mutated);
    var res = try sc.verifyChain(gpa, mutated, .{});
    defer res.deinit();
    try expectFailure(&res, name, where);
    try t.expect(std.mem.indexOf(u8, mutated, needle) == null or !std.mem.eql(u8, needle, replacement));
}

test "session_chain: golden chain passes with the expected head and check count" {
    const gpa = t.allocator;
    var res = try sc.verifyChain(gpa, golden_json, .{});
    defer res.deinit();
    try t.expect(res.passed());
    try t.expectEqual(@as(usize, 0), res.failures.len);
    try t.expectEqual(@as(usize, 99), res.checks);
    try t.expectEqual(@as(usize, 3), res.turns);
    try t.expectEqual(@as(usize, 0), res.signatures_present);
    try t.expectEqualStrings("sess-0000-0000-0001", res.session);
    try t.expectEqualStrings(golden_head, res.head.?);
    try t.expectEqual(@as(usize, 3), res.rows.len);
    try t.expectEqualStrings("-", res.rows[0].parent);
    try t.expectEqualStrings("8cc0e20d7564", res.rows[1].parent);
    try t.expectEqualStrings("fc6ddb788ef9", res.rows[2].parent);
    try t.expectEqualStrings("1521eda97a724422eb5f2629923a2a3ee60878ed8dead2fc37d7dfe009e7c39d", res.rows[2].receipt);
    try t.expectEqualStrings("98ffcc48a563", res.rows[0].state);
    try t.expectEqualStrings("stop", res.rows[0].finish);
}

test "session_chain: canonical JSON bytes match tools/perf_receipt.py literals" {
    const gpa = t.allocator;
    var parsed = try sc.parseDocument(gpa, golden_json);
    defer parsed.deinit();
    const turns = parsed.value.object.get("turns").?.array.items;
    const got = try sc.canonicalJson(gpa, turns[0]);
    defer gpa.free(got);
    try t.expectEqualStrings(turn0_canonical_py, got);
    const resp0 = try sc.canonicalJson(gpa, turns[0].object.get("response").?);
    defer gpa.free(resp0);
    try t.expectEqualStrings("{\"finish_reason\":\"stop\",\"tokens\":[100,200,300],\"tokens_sha256\":\"2cf1ee462c2e4d4d71708e98fada31a1e3ac05105e151d5587c1a748b973c32c\",\"tool_calls\":[{\"args\":{\"row\":0,\"table\":\"rows\"},\"args_sha256\":\"d4aae3ea4034e70210778c4ae2ceaca659a62d870eba9f3c0b57559be7a1ea89\",\"name\":\"lookup\"}]}", resp0);

    var floats = try sc.parseDocument(gpa, "[0.0, 0.8, 1.0, 1e-05, 2.5e-07, 1e16, 1e15, 0.0001, -0.0]");
    defer floats.deinit();
    const fbytes = try sc.canonicalJson(gpa, floats.value);
    defer gpa.free(fbytes);
    try t.expectEqualStrings("[0.0,0.8,1.0,1e-05,2.5e-07,1e+16,1000000000000000.0,0.0001,-0.0]", fbytes);

    var strings = try sc.parseDocument(gpa, "{\"z\":\"caf\\u00e9\\ud83d\\ude00\\u007f\\n\\t\\\"\\\\\",\"a\":true}");
    defer strings.deinit();
    const sbytes = try sc.canonicalJson(gpa, strings.value);
    defer gpa.free(sbytes);
    try t.expectEqualStrings("{\"a\":true,\"z\":\"caf\\u00e9\\ud83d\\ude00\\u007f\\n\\t\\\"\\\\\"}", sbytes);
}

test "session_chain: receiptSha256 matches Python cross-reference" {
    const gpa = t.allocator;
    var parsed = try sc.parseDocument(gpa, golden_json);
    defer parsed.deinit();
    const turns = parsed.value.object.get("turns").?.array.items;
    const r0 = try sc.receiptSha256(gpa, turns[0]);
    defer gpa.free(r0);
    try t.expectEqualStrings("8cc0e20d75643a1661578c3e697020897d3b85e808b7ce4e0c6a723cc85b5f10", r0);
    const r1 = try sc.receiptSha256(gpa, turns[1]);
    defer gpa.free(r1);
    try t.expectEqualStrings("fc6ddb788ef9b867572f16c62b0453f8f173e91fc83ffb9008b77a4c599d7a66", r1);
}

test "session_chain: unknown versions, links, hex, head, turn_index, session_id" {
    const gpa = t.allocator;
    try expectMutationFailure(gpa, golden_json, "\"chain_version\":\"0\"", "\"chain_version\":\"1\"", "version", "chain");
    try expectMutationFailure(gpa, golden_json, "\"version\":\"0\",\"session_id\":\"sess-0000-0000-0001\",\"turn_index\":1", "\"version\":\"1\",\"session_id\":\"sess-0000-0000-0001\",\"turn_index\":1", "version", "turn[1]");
    try expectMutationFailure(gpa, golden_json, "\"parent_receipt_sha256\":\"8cc0e20d75643a1661578c3e697020897d3b85e808b7ce4e0c6a723cc85b5f10\"", "\"parent_receipt_sha256\":null", "parent_receipt_sha256", "turn[1].parent_receipt_sha256");
    try expectMutationFailure(gpa, golden_json, "\"parent_receipt_sha256\":\"8cc0e20d75643a1661578c3e697020897d3b85e808b7ce4e0c6a723cc85b5f10\"", "\"parent_receipt_sha256\":\"9cc0e20d75643a1661578c3e697020897d3b85e808b7ce4e0c6a723cc85b5f10\"", "parent_receipt_sha256", "turn[1].parent_receipt_sha256");
    try expectMutationFailure(gpa, golden_json, "\"parent_receipt_sha256\":\"8cc0e20d75643a1661578c3e697020897d3b85e808b7ce4e0c6a723cc85b5f10\"", "\"parent_receipt_sha256\":\"8CC0E20D75643A1661578C3E697020897D3B85E808B7CE4E0C6A723CC85B5F10\"", "hex", "turn[1].parent_receipt_sha256");
    try expectMutationFailure(gpa, golden_json, "\"prompt_sha256\":\"b471b5dc9022ace887d13967942f4a4f33f4acb395811223a7eb321861bb18b9\"", "\"prompt_sha256\":\"b471b5dc9022ace887d13967942f4a4f33f4acb395811223a7eb321861bb18b\"", "hex", "turn[0].request.prompt_sha256");
    try expectMutationFailure(gpa, golden_json, "\"head\":\"1521eda97a724422eb5f2629923a2a3ee60878ed8dead2fc37d7dfe009e7c39d\"", "\"head\":\"2521eda97a724422eb5f2629923a2a3ee60878ed8dead2fc37d7dfe009e7c39d\"", "head", "chain");
    try expectMutationFailure(gpa, golden_json, "\"turn_index\":1,", "\"turn_index\":2,", "turn_index", "turn[1].turn_index");
    try expectMutationFailure(gpa, golden_json, "\"session_id\":\"sess-0000-0000-0001\",\"turn_index\":1", "\"session_id\":\"sess-0000-0000-0002\",\"turn_index\":1", "session_id", "turn[1].session_id");
    try expectMutationFailure(gpa, golden_json, "\"state\":{\"state_sha256\":\"a1248bec75420ad51680a88483cb7e9e7a339638dbdc5aeaa5b8098a824c74a8\",\"parent_state_sha256\":\"98ffcc48a563840baf7f0b72020ffb77035034ba530753522bbfc54cd5dd3278\"", "\"state\":{\"state_sha256\":\"a1248bec75420ad51680a88483cb7e9e7a339638dbdc5aeaa5b8098a824c74a8\",\"parent_state_sha256\":\"99ffcc48a563840baf7f0b72020ffb77035034ba530753522bbfc54cd5dd3278\"", "parent_state_sha256", "turn[1].state.parent_state_sha256");

    // A parent link mismatch names both turns.
    const m = try replaceFirst(gpa, golden_json, "\"parent_receipt_sha256\":\"8cc0e20d75643a1661578c3e697020897d3b85e808b7ce4e0c6a723cc85b5f10\"", "\"parent_receipt_sha256\":\"9cc0e20d75643a1661578c3e697020897d3b85e808b7ce4e0c6a723cc85b5f10\"");
    defer gpa.free(m);
    var res = try sc.verifyChain(gpa, m, .{});
    defer res.deinit();
    var found_both = false;
    for (res.failures) |f| {
        if (std.mem.eql(u8, f.name, "parent_receipt_sha256") and std.mem.indexOf(u8, f.detail, "turn[0] receipt") != null) found_both = true;
    }
    try t.expect(found_both);
}

test "session_chain: recomputation mismatches on tokens, args and descriptor" {
    const gpa = t.allocator;
    try expectMutationFailure(gpa, golden_json, "\"tokens\":[101,201,301]", "\"tokens\":[1,2,3]", "tokens_sha256", "turn[1].response");
    try expectMutationFailure(gpa, golden_json, "{\"table\":\"rows\",\"row\":1}", "{\"table\":\"other\",\"row\":1}", "args_sha256", "turn[1].response.tool_calls[0]");
    try expectMutationFailure(gpa, golden_json, "{\"snapshot\":\"tfsnap\",\"slot\":1}", "{\"snapshot\":\"tfsnap\",\"slot\":99}", "state_sha256", "turn[1].state");
}

test "session_chain: strict JSON admission refuses duplicate keys, NaN and 1e309" {
    const gpa = t.allocator;
    try expectMutationFailure(gpa, golden_json, "\"chain_version\":\"0\"", "\"chain_version\":\"0\",\"chain_version\":\"0\"", "json", "document");
    try expectMutationFailure(gpa, golden_json, "\"row\":0", "\"row\":0,\"row\":1", "json", "document");
    try expectMutationFailure(gpa, golden_json, "\"temperature\":0.0", "\"temperature\":NaN", "json", "document");
    try expectMutationFailure(gpa, golden_json, "\"temperature\":0.0", "\"temperature\":Infinity", "json", "document");
    try expectMutationFailure(gpa, golden_json, "\"temperature\":0.0", "\"temperature\":-Infinity", "json", "document");
    try expectMutationFailure(gpa, golden_json, "\"temperature\":0.0", "\"temperature\":1e309", "json", "document");
    try expectMutationFailure(gpa, golden_json, "\"row\":0", "\"row\":1e309", "json", "document");
    var res = try sc.verifyChain(gpa, "not json", .{});
    defer res.deinit();
    try expectFailure(&res, "json", "document");
    try t.expectEqual(@as(usize, 1), res.checks);
}

test "session_chain: keys, finish_reason, kv_fork_id" {
    const gpa = t.allocator;
    try expectMutationFailure(gpa, golden_json, "\"chain_version\":\"0\"", "\"chain_version\":\"0\",\"extra\":true", "keys", "chain");
    try expectMutationFailure(gpa, golden_json, "\"turn_index\":1,", "\"extra\":true,\"turn_index\":1,", "keys", "turn[1]");
    try expectMutationFailure(gpa, golden_json, "\"finish_reason\":\"stop\"", "\"finish_reason\":\"stop\\nRESULT: PASS  head=\"", "finish_reason", "turn[0].response.finish_reason");
    try expectMutationFailure(gpa, golden_json, "\"finish_reason\":\"stop\"", "\"finish_reason\":\"stop\\t\"", "finish_reason", "turn[0].response.finish_reason");
    try expectMutationFailure(gpa, golden_json, "\"kv_fork_id\":null", "\"kv_fork_id\":\"kvf_0123456789abcdef0123456789ABCDEF\"", "kv_fork_id", "turn[0].state");
    try expectMutationFailure(gpa, golden_json, "\"kv_fork_id\":null", "\"kv_fork_id\":\"foo_0123456789abcdef0123456789abcdef\"", "kv_fork_id", "turn[0].state");
}

test "session_chain: signature shape-only pass, notes excluded, shape refusals" {
    const gpa = t.allocator;
    const signed_template = try replaceLast(gpa, golden_json, "\"signature\":null", "\"signature\":" ++ signature_template);
    defer gpa.free(signed_template);
    var res = try sc.verifyChain(gpa, signed_template, .{});
    defer res.deinit();
    try t.expect(res.passed());
    try t.expectEqual(@as(usize, 1), res.signatures_present);
    try t.expectEqualStrings(golden_head, res.head.?);

    const with_notes = try replaceFirst(gpa, golden_json, "\"notes\":null", "\"notes\":{\"label\":\"changed\"}");
    defer gpa.free(with_notes);
    var nres = try sc.verifyChain(gpa, with_notes, .{});
    defer nres.deinit();
    try t.expect(nres.passed());

    const bad_domain_sig = try replaceLast(gpa, golden_json, "\"signature\":null", "\"signature\":{\"alg\":\"ed25519\",\"domain\":\"other-domain\",\"public_key\":\"" ++ pub_a ++ "\",\"signature\":\"" ++ sig_b ++ "\"}");
    defer gpa.free(bad_domain_sig);
    var dres = try sc.verifyChain(gpa, bad_domain_sig, .{});
    defer dres.deinit();
    try expectFailure(&dres, "signature.format", "turn[2].signature");

    const bad_alg_sig = try replaceLast(gpa, golden_json, "\"signature\":null", "\"signature\":{\"alg\":\"rsa\",\"domain\":\"tensorfold-session-receipt-v0\",\"public_key\":\"" ++ pub_a ++ "\",\"signature\":\"" ++ sig_b ++ "\"}");
    defer gpa.free(bad_alg_sig);
    var ares = try sc.verifyChain(gpa, bad_alg_sig, .{});
    defer ares.deinit();
    try expectFailure(&ares, "signature.format", "turn[2].signature");

    const bad_len_sig = try replaceLast(gpa, golden_json, "\"signature\":null", "\"signature\":{\"alg\":\"ed25519\",\"domain\":\"tensorfold-session-receipt-v0\",\"public_key\":\"" ++ pub_a ++ "\",\"signature\":\"" ++ sig_b_short ++ "\"}");
    defer gpa.free(bad_len_sig);
    var lres = try sc.verifyChain(gpa, bad_len_sig, .{});
    defer lres.deinit();
    try expectFailure(&lres, "signature.format", "turn[2].signature");
}

fn signatureObjectFor(gpa: std.mem.Allocator, kp: sc.Ed25519.KeyPair, receipt_hex: []const u8) ![]u8 {
    var msg: std.ArrayList(u8) = .empty;
    defer msg.deinit(gpa);
    try msg.appendSlice(gpa, sc.sign_prefix);
    try msg.appendSlice(gpa, receipt_hex);
    const sig = try kp.sign(msg.items, null);
    const pk_hex = std.fmt.bytesToHex(kp.public_key.toBytes(), .lower);
    const sig_hex = std.fmt.bytesToHex(sig.toBytes(), .lower);
    return std.fmt.allocPrint(
        gpa,
        "\"signature\":{{\"alg\":\"ed25519\",\"domain\":\"{s}\",\"public_key\":\"{s}\",\"signature\":\"{s}\"}}",
        .{ sc.domain, &pk_hex, &sig_hex },
    );
}

fn buildSignedChain(gpa: std.mem.Allocator, kp: sc.Ed25519.KeyPair) ![]u8 {
    var parsed = try sc.parseDocument(gpa, golden_json);
    defer parsed.deinit();
    const turns = parsed.value.object.get("turns").?.array.items;
    const receipt2 = try sc.receiptSha256(gpa, turns[2]);
    defer gpa.free(receipt2);
    const sig_obj = try signatureObjectFor(gpa, kp, receipt2);
    defer gpa.free(sig_obj);
    return replaceLast(gpa, golden_json, "\"signature\":null", sig_obj);
}

/// Signs turns 0 and 1 of the golden chain and leaves the head turn (turn 2) unsigned.
fn buildSignedPrefixChain(gpa: std.mem.Allocator, kp: sc.Ed25519.KeyPair) ![]u8 {
    var parsed = try sc.parseDocument(gpa, golden_json);
    defer parsed.deinit();
    const turns = parsed.value.object.get("turns").?.array.items;
    const receipt0 = try sc.receiptSha256(gpa, turns[0]);
    defer gpa.free(receipt0);
    const sig0 = try signatureObjectFor(gpa, kp, receipt0);
    defer gpa.free(sig0);
    const receipt1 = try sc.receiptSha256(gpa, turns[1]);
    defer gpa.free(receipt1);
    const sig1 = try signatureObjectFor(gpa, kp, receipt1);
    defer gpa.free(sig1);
    const signed0 = try replaceFirst(gpa, golden_json, "\"signature\":null", sig0);
    defer gpa.free(signed0);
    return replaceFirst(gpa, signed0, "\"signature\":null", sig1);
}

fn nestedArrayDoc(gpa: std.mem.Allocator, depth: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var i: usize = 0;
    while (i < depth) : (i += 1) try out.append(gpa, '[');
    try out.append(gpa, '0');
    i = 0;
    while (i < depth) : (i += 1) try out.append(gpa, ']');
    return out.toOwnedSlice(gpa);
}

test "session_chain: Ed25519 verification accepts the right key and rejects tampering" {
    const gpa = t.allocator;
    const seed: [sc.Ed25519.KeyPair.seed_length]u8 = @splat(0x55);
    const kp = try sc.Ed25519.KeyPair.generateDeterministic(seed);
    const other_seed: [sc.Ed25519.KeyPair.seed_length]u8 = @splat(0x66);
    const other_kp = try sc.Ed25519.KeyPair.generateDeterministic(other_seed);

    const signed = try buildSignedChain(gpa, kp);
    defer gpa.free(signed);

    var ok_res = try sc.verifyChain(gpa, signed, .{ .expected_pubkey = kp.public_key.toBytes() });
    defer ok_res.deinit();
    try t.expect(ok_res.passed());
    try t.expectEqual(@as(usize, 1), ok_res.signatures_present);
    try t.expectEqualStrings(golden_head, ok_res.head.?);

    // Shape-only (no expected key) still passes.
    var shape_res = try sc.verifyChain(gpa, signed, .{});
    defer shape_res.deinit();
    try t.expect(shape_res.passed());

    // Wrong expected key fails signature.value.
    var wrong_res = try sc.verifyChain(gpa, signed, .{ .expected_pubkey = other_kp.public_key.toBytes() });
    defer wrong_res.deinit();
    try expectFailure(&wrong_res, "signature.value", "turn[2].signature");

    // Tampered signature bytes fail signature.value.
    const marker = "\"signature\":\"";
    const s_idx = std.mem.indexOf(u8, signed, marker).?;
    const hex_start = s_idx + marker.len;
    var flipped_buf: std.ArrayList(u8) = .empty;
    defer flipped_buf.deinit(gpa);
    try flipped_buf.appendSlice(gpa, signed[0..hex_start]);
    const orig = signed[hex_start];
    try flipped_buf.append(gpa, if (orig == '0') '1' else '0');
    try flipped_buf.appendSlice(gpa, signed[hex_start + 1 ..]);
    var flip_res = try sc.verifyChain(gpa, flipped_buf.items, .{ .expected_pubkey = kp.public_key.toBytes() });
    defer flip_res.deinit();
    try expectFailure(&flip_res, "signature.value", "turn[2].signature");

    // Tampering a committed field of the signed turn changes its receipt bytes.
    const tampered_receipt = try replaceLast(gpa, signed, "\"finish_reason\":\"stop\"", "\"finish_reason\":\"length\"");
    defer gpa.free(tampered_receipt);
    var tamper_res = try sc.verifyChain(gpa, tampered_receipt, .{ .expected_pubkey = kp.public_key.toBytes() });
    defer tamper_res.deinit();
    try expectFailure(&tamper_res, "signature.value", "turn[2].signature");
    try expectFailure(&tamper_res, "head", "chain");
}

test "session_chain: --pubkey fails closed when the head turn is unsigned" {
    const gpa = t.allocator;
    const seed: [sc.Ed25519.KeyPair.seed_length]u8 = @splat(0x55);
    const kp = try sc.Ed25519.KeyPair.generateDeterministic(seed);

    // All-unsigned chain fails under --pubkey.
    var res = try sc.verifyChain(gpa, golden_json, .{ .expected_pubkey = kp.public_key.toBytes() });
    defer res.deinit();
    try expectFailure(&res, "signature.value", "turn[2].signature");
    var found = false;
    for (res.failures) |f| {
        if (std.mem.eql(u8, f.name, "signature.value") and std.mem.indexOf(u8, f.detail, "signed head turn is required") != null) found = true;
    }
    try t.expect(found);
    try t.expectEqual(@as(usize, 0), res.signatures_present);

    // Without --pubkey the same chain still passes shape-only.
    var shape = try sc.verifyChain(gpa, golden_json, .{});
    defer shape.deinit();
    try t.expect(shape.passed());

    // Signed prefix with an unsigned head turn also fails under --pubkey.
    const prefix = try buildSignedPrefixChain(gpa, kp);
    defer gpa.free(prefix);
    var pres = try sc.verifyChain(gpa, prefix, .{ .expected_pubkey = kp.public_key.toBytes() });
    defer pres.deinit();
    try expectFailure(&pres, "signature.value", "turn[2].signature");
    try t.expectEqual(@as(usize, 2), pres.signatures_present);
    for (pres.failures) |f| {
        if (std.mem.eql(u8, f.where, "turn[0].signature") or std.mem.eql(u8, f.where, "turn[1].signature")) {
            return error.SignedPrefixTurnShouldNotFail;
        }
    }

    // Shape-only accepts the same signed-prefix chain and its head is unchanged.
    var pshape = try sc.verifyChain(gpa, prefix, .{});
    defer pshape.deinit();
    try t.expect(pshape.passed());
    try t.expectEqualStrings(golden_head, pshape.head.?);
}

test "session_chain: deeply nested JSON fails cleanly as json and valid nesting still passes" {
    const gpa = t.allocator;
    const deep = try nestedArrayDoc(gpa, 100_000);
    defer gpa.free(deep);
    var res = try sc.verifyChain(gpa, deep, .{});
    defer res.deinit();
    try expectFailure(&res, "json", "document");
    try t.expectEqual(@as(usize, 1), res.checks);
    var found = false;
    for (res.failures) |f| {
        if (std.mem.eql(u8, f.name, "json") and std.mem.indexOf(u8, f.detail, "nesting too deep") != null) found = true;
    }
    try t.expect(found);

    // One past the cap is refused as json.
    const over = try nestedArrayDoc(gpa, sc.max_nesting_depth + 1);
    defer gpa.free(over);
    var ores = try sc.verifyChain(gpa, over, .{});
    defer ores.deinit();
    try expectFailure(&ores, "json", "document");

    // At the cap it parses and fails on shape instead of json.
    const at_cap = try nestedArrayDoc(gpa, sc.max_nesting_depth);
    defer gpa.free(at_cap);
    var ares = try sc.verifyChain(gpa, at_cap, .{});
    defer ares.deinit();
    try expectFailure(&ares, "schema", "chain");
    for (ares.failures) |f| try t.expect(!std.mem.eql(u8, f.name, "json"));

    // A legitimate depth-2 chain still passes.
    var ok = try sc.verifyChain(gpa, golden_json, .{});
    defer ok.deinit();
    try t.expect(ok.passed());
}
