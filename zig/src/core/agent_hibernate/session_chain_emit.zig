//! Host emitter for v0 turn-chained session receipts (docs/session-receipts.md).
const std = @import("std");
const Allocator = std.mem.Allocator;
const canon = @import("session_chain_canon.zig");
const chain = @import("session_chain.zig");

pub const Ed25519 = std.crypto.sign.Ed25519;
pub const chain_version = "0";
pub const turn_version = "0";
pub const default_finish_reason = "length";
pub const min_session_id_len: usize = 8;
pub const max_session_id_len: usize = 64;

pub const TurnInput = struct {
    session_id: []const u8,
    engine_model: []const u8,
    engine_version: []const u8,
    engine_backend: []const u8 = "cpu",
    prompt_sha256: [32]u8,
    tokens_in: u32,
    tokens: []const u32,
    state: [32]u8,
    parent_state: ?[32]u8 = null,
    tfsnap: [32]u8,
    kv_fork_id: ?[]const u8 = null,
    seed: ?u64 = null,
    temperature: ?f64 = null,
    finish_reason: []const u8 = default_finish_reason,
};

pub const ChainFlagOutcome = enum { not_chain, matched, missing_value };

pub const ChainFlags = struct {
    chain_path: ?[]const u8 = null,
    session_id: ?[]const u8 = null,
};

/// Parses `--chain FILE` / `--session-id ID` at args[i.*] and advances i past the value.
pub fn parseChainFlag(args: []const []const u8, i: *usize, dst: *ChainFlags) ChainFlagOutcome {
    const arg = args[i.*];
    const is_chain = std.mem.eql(u8, arg, "--chain");
    const is_sid = std.mem.eql(u8, arg, "--session-id");
    if (!is_chain and !is_sid) return .not_chain;
    if (i.* + 1 >= args.len) return .missing_value;
    if (is_chain) dst.chain_path = args[i.* + 1] else dst.session_id = args[i.* + 1];
    i.* += 1;
    return .matched;
}

/// Session ids accepted by the emitter: 8..64 chars from [A-Za-z0-9._-].
pub fn validSessionId(s: []const u8) bool {
    if (s.len < min_session_id_len or s.len > max_session_id_len) return false;
    for (s) |ch| {
        const ok = (ch >= 'A' and ch <= 'Z') or (ch >= 'a' and ch <= 'z') or
            (ch >= '0' and ch <= '9') or ch == '.' or ch == '_' or ch == '-';
        if (!ok) return false;
    }
    return true;
}

fn validKvForkId(s: []const u8) bool {
    if (s.len != 36 or !std.mem.startsWith(u8, s, "kvf_")) return false;
    for (s[4..]) |ch| {
        if (!((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'))) return false;
    }
    return true;
}

fn validFinishReason(s: []const u8) bool {
    if (s.len == 0 or s.len > 32) return false;
    for (s) |ch| if (ch < 0x21 or ch > 0x7e) return false;
    return true;
}

fn validateCommon(in: TurnInput) !void {
    if (in.engine_model.len == 0 or in.engine_version.len == 0 or in.engine_backend.len == 0)
        return error.InvalidEngine;
    if (!validFinishReason(in.finish_reason)) return error.InvalidFinishReason;
    if (in.temperature) |t| {
        if (!std.math.isFinite(t) or t < 0.0) return error.InvalidTemperature;
    }
    if (in.kv_fork_id) |kv| {
        if (!validKvForkId(kv)) return error.InvalidKvForkId;
    }
}

fn hex32(a: Allocator, bytes: [32]u8) ![]const u8 {
    const hex = std.fmt.bytesToHex(bytes, .lower);
    return a.dupe(u8, &hex);
}

fn numStr(a: Allocator, n: anytype) !std.json.Value {
    return .{ .number_string = try std.fmt.allocPrint(a, "{d}", .{n}) };
}

fn buildTurn(
    a: Allocator,
    in: TurnInput,
    session_id: []const u8,
    index: usize,
    parent_receipt: ?[]const u8,
    signer: ?Ed25519.KeyPair,
) !std.json.Value {
    var tokens_arr = std.json.Array.init(a);
    for (in.tokens) |tok| try tokens_arr.append(try numStr(a, tok));
    const tokens_sha = try canon.tokenSha256(a, tokens_arr.items);

    var request: std.json.ObjectMap = .empty;
    try request.put(a, "prompt_sha256", .{ .string = try hex32(a, in.prompt_sha256) });
    try request.put(a, "tokens_in", try numStr(a, in.tokens_in));
    try request.put(a, "seed", if (in.seed) |s| try numStr(a, s) else .null);
    try request.put(a, "temperature", if (in.temperature) |t| .{ .float = t } else .null);

    var response: std.json.ObjectMap = .empty;
    try response.put(a, "tokens_sha256", .{ .string = tokens_sha });
    try response.put(a, "tokens", .{ .array = tokens_arr });
    try response.put(a, "finish_reason", .{ .string = in.finish_reason });
    try response.put(a, "tool_calls", .{ .array = std.json.Array.init(a) });

    var state: std.json.ObjectMap = .empty;
    try state.put(a, "state_sha256", .{ .string = try hex32(a, in.state) });
    try state.put(a, "parent_state_sha256", if (in.parent_state) |ps| .{ .string = try hex32(a, ps) } else .null);
    try state.put(a, "tfsnap_sha256", .{ .string = try hex32(a, in.tfsnap) });
    try state.put(a, "kv_fork_id", if (in.kv_fork_id) |kv| .{ .string = kv } else .null);
    try state.put(a, "descriptor", .null);

    var engine: std.json.ObjectMap = .empty;
    try engine.put(a, "version", .{ .string = in.engine_version });
    try engine.put(a, "backend", .{ .string = in.engine_backend });
    try engine.put(a, "tp_ranks", try numStr(a, @as(u32, 1)));
    try engine.put(a, "model", .{ .string = in.engine_model });
    try engine.put(a, "adapter_sha256", .null);

    var turn: std.json.ObjectMap = .empty;
    try turn.put(a, "version", .{ .string = turn_version });
    try turn.put(a, "session_id", .{ .string = session_id });
    try turn.put(a, "turn_index", try numStr(a, index));
    try turn.put(a, "parent_receipt_sha256", if (parent_receipt) |p| .{ .string = p } else .null);
    try turn.put(a, "request", .{ .object = request });
    try turn.put(a, "response", .{ .object = response });
    try turn.put(a, "state", .{ .object = state });
    try turn.put(a, "engine", .{ .object = engine });
    try turn.put(a, "signature", .null);
    try turn.put(a, "notes", .null);

    var turn_val: std.json.Value = .{ .object = turn };
    const receipt = try canon.receiptSha256(a, turn_val);
    if (signer) |kp| {
        var msg: std.ArrayList(u8) = .empty;
        try msg.appendSlice(a, chain.sign_prefix);
        try msg.appendSlice(a, receipt);
        const sig = try kp.sign(msg.items, null);
        const pk_hex = std.fmt.bytesToHex(kp.public_key.toBytes(), .lower);
        const sig_hex = std.fmt.bytesToHex(sig.toBytes(), .lower);
        var sig_obj: std.json.ObjectMap = .empty;
        try sig_obj.put(a, "alg", .{ .string = "ed25519" });
        try sig_obj.put(a, "domain", .{ .string = canon.domain });
        try sig_obj.put(a, "public_key", .{ .string = try a.dupe(u8, &pk_hex) });
        try sig_obj.put(a, "signature", .{ .string = try a.dupe(u8, &sig_hex) });
        try turn_val.object.put(a, "signature", .{ .object = sig_obj });
    }
    return turn_val;
}

fn buildChainDoc(a: Allocator, session_id: []const u8, turns: std.json.Array) !std.json.Value {
    if (turns.items.len == 0) return error.InvalidChain;
    const head = try canon.receiptSha256(a, turns.items[turns.items.len - 1]);
    var doc: std.json.ObjectMap = .empty;
    try doc.put(a, "chain_version", .{ .string = chain_version });
    try doc.put(a, "session_id", .{ .string = session_id });
    try doc.put(a, "head", .{ .string = head });
    try doc.put(a, "turns", .{ .array = turns });
    return .{ .object = doc };
}

fn selfVerify(gpa: Allocator, bytes: []const u8, signer: ?Ed25519.KeyPair) !void {
    const expected: ?[32]u8 = if (signer) |kp| kp.public_key.toBytes() else null;
    var res = try chain.verifyChain(gpa, bytes, .{ .expected_pubkey = expected });
    defer res.deinit();
    if (!res.passed()) return error.VerifyFailed;
}

/// Builds a single-turn chain (turn 0) and self-verifies it before returning canonical bytes.
pub fn newChain(gpa: Allocator, in: TurnInput, signer: ?Ed25519.KeyPair) ![]u8 {
    if (in.parent_state != null) return error.UnexpectedParentState;
    if (!validSessionId(in.session_id)) return error.InvalidSessionId;
    try validateCommon(in);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const turn = try buildTurn(a, in, in.session_id, 0, null, signer);
    var turns = std.json.Array.init(a);
    try turns.append(turn);
    const doc = try buildChainDoc(a, in.session_id, turns);
    const out = try canon.canonicalJson(a, doc);
    try selfVerify(gpa, out, signer);
    return gpa.dupe(u8, out);
}

/// Verifies `chain_bytes`, checks session and parent-state linkage, appends turn, and self-verifies.
pub fn appendTurn(gpa: Allocator, chain_bytes: []const u8, in: TurnInput, signer: ?Ed25519.KeyPair) ![]u8 {
    if (in.session_id.len > 0 and !validSessionId(in.session_id)) return error.InvalidSessionId;
    try validateCommon(in);
    const parent = in.parent_state orelse return error.ParentStateMismatch;

    var ver = try chain.verifyChain(gpa, chain_bytes, .{});
    defer ver.deinit();
    if (!ver.passed()) return error.InvalidChain;

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var parsed = canon.parseDocument(a, chain_bytes) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidChain,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidChain;
    const doc = &parsed.value.object;
    const session_val = doc.get("session_id") orelse return error.InvalidChain;
    if (session_val != .string) return error.InvalidChain;
    const session_id = session_val.string;
    if (in.session_id.len > 0 and !std.mem.eql(u8, in.session_id, session_id)) return error.SessionIdMismatch;

    const turns_val = doc.get("turns") orelse return error.InvalidChain;
    if (turns_val != .array or turns_val.array.items.len == 0) return error.InvalidChain;
    for (turns_val.array.items) |t| {
        if (t != .object) return error.InvalidChain;
        const sig = t.object.get("signature") orelse return error.InvalidChain;
        if ((sig != .null) != (signer != null)) return error.MixedSigning;
    }
    const last = turns_val.array.items[turns_val.array.items.len - 1];
    if (last != .object) return error.InvalidChain;
    const last_state = last.object.get("state") orelse return error.InvalidChain;
    if (last_state != .object) return error.InvalidChain;
    const last_state_sha = last_state.object.get("state_sha256") orelse return error.InvalidChain;
    if (last_state_sha != .string) return error.InvalidChain;
    const want_parent = try hex32(a, parent);
    if (!std.mem.eql(u8, last_state_sha.string, want_parent)) return error.ParentStateMismatch;

    const last_receipt = try canon.receiptSha256(a, last);
    const new_turn = try buildTurn(a, in, session_id, turns_val.array.items.len, last_receipt, signer);
    var turns = turns_val.array;
    try turns.append(new_turn);
    try doc.put(a, "turns", .{ .array = turns });
    const head = try canon.receiptSha256(a, new_turn);
    try doc.put(a, "head", .{ .string = head });

    const out = try canon.canonicalJson(a, .{ .object = doc.* });
    try selfVerify(gpa, out, signer);
    return gpa.dupe(u8, out);
}

/// Verifies the chain and returns its head receipt hex (caller owns the copy).
pub fn chainHead(gpa: Allocator, chain_bytes: []const u8) ![]u8 {
    var res = try chain.verifyChain(gpa, chain_bytes, .{});
    defer res.deinit();
    if (!res.passed()) return error.InvalidChain;
    const h = res.head orelse return error.InvalidChain;
    return gpa.dupe(u8, h);
}

/// Verifies the chain and returns its turn count.
pub fn chainTurnCount(gpa: Allocator, chain_bytes: []const u8) !usize {
    var res = try chain.verifyChain(gpa, chain_bytes, .{});
    defer res.deinit();
    if (!res.passed()) return error.InvalidChain;
    return res.turns;
}
