//! Host verifier for v0 turn-chained session receipts (docs/session-receipts.md).
const std = @import("std");
const Allocator = std.mem.Allocator;
const canon = @import("session_chain_canon.zig");

pub const Ed25519 = std.crypto.sign.Ed25519;
pub const domain = canon.domain;
pub const sign_prefix = canon.sign_prefix;
pub const ParseError = canon.ParseError;
pub const max_nesting_depth = canon.max_nesting_depth;
pub const CanonError = canon.CanonError;
pub const canonicalJson = canon.canonicalJson;
pub const receiptSha256 = canon.receiptSha256;
pub const parseDocument = canon.parseDocument;

const isIntLexeme = canon.isIntLexeme;
const isIntValue = canon.isIntValue;
const isNumberValue = canon.isNumberValue;
const sha256Canonical = canon.sha256Canonical;
const tokenSha256 = canon.tokenSha256;
const appendPythonFloatRepr = canon.appendPythonFloatRepr;

pub const Failure = struct {
    where: []const u8,
    name: []const u8,
    detail: []const u8,
};

pub const TurnRow = struct {
    index: usize,
    parent: []const u8,
    receipt: []const u8,
    state: []const u8,
    finish: []const u8,
};

pub const VerifyOptions = struct {
    expected_pubkey: ?[32]u8 = null,
};

pub const VerifyResult = struct {
    arena: std.heap.ArenaAllocator,
    failures: []Failure,
    checks: usize,
    session: []const u8,
    turns: usize,
    signatures_present: usize,
    rows: []TurnRow,
    head: ?[]const u8,

    pub fn deinit(self: *VerifyResult) void {
        self.arena.deinit();
    }

    pub fn passed(self: *const VerifyResult) bool {
        return self.failures.len == 0;
    }
};

const CHAIN_KEYS = [_][]const u8{ "chain_version", "head", "session_id", "turns" };
const TURN_KEYS = [_][]const u8{
    "engine",     "notes",     "parent_receipt_sha256", "request",    "response",
    "session_id", "signature", "state",                 "turn_index", "version",
};
const REQUEST_KEYS = [_][]const u8{ "prompt_sha256", "seed", "temperature", "tokens_in" };
const RESPONSE_KEYS = [_][]const u8{ "finish_reason", "tokens", "tokens_sha256", "tool_calls" };
const TOOL_CALL_KEYS = [_][]const u8{ "args", "args_sha256", "name" };
const STATE_KEYS = [_][]const u8{
    "descriptor", "kv_fork_id", "parent_state_sha256", "state_sha256", "tfsnap_sha256",
};
const ENGINE_KEYS = [_][]const u8{ "adapter_sha256", "backend", "model", "tp_ranks", "version" };
const SIGNATURE_KEYS = [_][]const u8{ "alg", "domain", "public_key", "signature" };

fn strLessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.order(u8, lhs, rhs) == .lt;
}

const Report = struct {
    a: Allocator,
    failures: std.ArrayList(Failure) = .empty,
    checks: usize = 0,
    oom: bool = false,

    fn check(self: *Report, ok: bool, where: []const u8, name: []const u8, detail: []const u8) bool {
        self.checks += 1;
        if (!ok) {
            self.failures.append(self.a, .{ .where = where, .name = name, .detail = detail }) catch {
                self.oom = true;
            };
        }
        return ok;
    }
};

const Info = struct {
    session: []const u8 = "-",
    turns: usize = 0,
    signatures_present: usize = 0,
    rows: std.ArrayList(TurnRow) = .empty,
    head: ?[]const u8 = null,
};

fn cat(gpa: Allocator, base: []const u8, suffix: []const u8) Allocator.Error![]const u8 {
    return std.fmt.allocPrint(gpa, "{s}{s}", .{ base, suffix });
}

fn intGe(v: std.json.Value, n: i128) bool {
    if (!isIntValue(v)) return false;
    if (std.fmt.parseInt(i128, v.number_string, 10)) |x| {
        return x >= n;
    } else |_| {
        return v.number_string.len > 0 and v.number_string[0] != '-';
    }
}

fn intEq(v: std.json.Value, n: i128) bool {
    if (!isIntValue(v)) return false;
    const x = std.fmt.parseInt(i128, v.number_string, 10) catch return false;
    return x == n;
}

fn numberGeZero(v: std.json.Value) bool {
    if (isIntValue(v)) return intGe(v, 0);
    if (v != .number_string) return false;
    const f = std.fmt.parseFloat(f64, v.number_string) catch return false;
    return std.math.isFinite(f) and f >= 0.0;
}

fn isStringEq(v: std.json.Value, s: []const u8) bool {
    return v == .string and std.mem.eql(u8, v.string, s);
}

fn eqStringScalar(s: []const u8, v: std.json.Value) bool {
    return v == .string and std.mem.eql(u8, s, v.string);
}

fn isLowerHexN(s: []const u8, comptime n: usize) bool {
    if (s.len != n) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

fn validSessionId(s: []const u8) bool {
    if (s.len < 8 or s.len > 128) return false;
    for (s) |c| {
        const ok = (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or
            (c >= '0' and c <= '9') or c == '.' or c == '_' or c == ':' or c == '-';
        if (!ok) return false;
    }
    return true;
}

fn validKvForkId(s: []const u8) bool {
    if (s.len != 36) return false;
    if (!std.mem.startsWith(u8, s, "kvf_")) return false;
    return isLowerHexN(s[4..], 32);
}

fn validFinishReason(s: []const u8) bool {
    if (s.len < 1 or s.len > 32) return false;
    for (s) |c| {
        if (c < 0x21 or c > 0x7e) return false;
    }
    return true;
}

fn displayHex(v: std.json.Value) []const u8 {
    if (v == .string and isLowerHexN(v.string, 64)) return v.string;
    return "<invalid>";
}

fn valueDetail(gpa: Allocator, v: std.json.Value) CanonError![]const u8 {
    return switch (v) {
        .null => "None",
        .bool => |b| if (b) "True" else "False",
        .string => |s| s,
        .number_string => |s| if (isIntLexeme(s))
            (if (std.mem.eql(u8, s, "-0")) "0" else s)
        else blk: {
            const f = std.fmt.parseFloat(f64, s) catch break :blk s;
            var out: std.ArrayList(u8) = .empty;
            try appendPythonFloatRepr(gpa, &out, f);
            break :blk try out.toOwnedSlice(gpa);
        },
        .integer => |i| try std.fmt.allocPrint(gpa, "{d}", .{i}),
        .float => |f| blk: {
            var out: std.ArrayList(u8) = .empty;
            try appendPythonFloatRepr(gpa, &out, f);
            break :blk try out.toOwnedSlice(gpa);
        },
        .array => "[...]",
        .object => "{...}",
    };
}

fn jsonValuesEqual(gpa: Allocator, a: std.json.Value, b: std.json.Value) bool {
    if (a == .null or b == .null) return a == .null and b == .null;
    if (a == .string and b == .string) return std.mem.eql(u8, a.string, b.string);
    if (a == .bool and b == .bool) return a.bool == b.bool;
    if (a == .number_string and b == .number_string) {
        if (isIntValue(a) and isIntValue(b)) {
            return std.mem.eql(u8, if (std.mem.eql(u8, a.number_string, "-0")) "0" else a.number_string, if (std.mem.eql(u8, b.number_string, "-0")) "0" else b.number_string);
        }
        const fa = std.fmt.parseFloat(f64, a.number_string) catch return false;
        const fb = std.fmt.parseFloat(f64, b.number_string) catch return false;
        return fa == fb;
    }
    if ((a == .array or a == .object) and (b == .array or b == .object)) {
        const ca = sha256Canonical(gpa, a) catch return false;
        const cb = sha256Canonical(gpa, b) catch return false;
        return std.mem.eql(u8, ca, cb);
    }
    return false;
}

fn keyIn(keys: []const []const u8, k: []const u8) bool {
    for (keys) |key| {
        if (std.mem.eql(u8, key, k)) return true;
    }
    return false;
}

fn checkKeys(rep: *Report, a: Allocator, value: std.json.Value, keys: []const []const u8, where: []const u8) !bool {
    if (value != .object) {
        _ = rep.check(false, where, "schema", "expected a JSON object");
        return false;
    }
    const obj = value.object;
    var unknown: std.ArrayList([]const u8) = .empty;
    defer unknown.deinit(a);
    var it = obj.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        if (!keyIn(keys, k)) try unknown.append(a, k);
    }
    std.mem.sort([]const u8, unknown.items, {}, strLessThan);
    for (unknown.items) |k| {
        const detail = try std.fmt.allocPrint(a, "unknown key {s}", .{k});
        _ = rep.check(false, where, "keys", detail);
    }
    for (keys) |k| {
        if (obj.get(k) == null) {
            const detail = try std.fmt.allocPrint(a, "missing key {s}", .{k});
            _ = rep.check(false, where, "keys", detail);
        }
    }
    return true;
}

fn checkHex(rep: *Report, value: std.json.Value, where: []const u8, comptime length: usize, optional: bool) bool {
    if (optional and value == .null) return rep.check(true, where, "hex", "null accepted");
    const ok = value == .string and isLowerHexN(value.string, length);
    const detail: []const u8 = if (length == 64) "expected 64 lowercase hex characters" else "expected 128 lowercase hex characters";
    return rep.check(ok, where, "hex", detail);
}

fn checkRequest(rep: *Report, a: Allocator, value: std.json.Value, where: []const u8) !void {
    if (!try checkKeys(rep, a, value, &REQUEST_KEYS, where)) return;
    const obj = value.object;
    _ = checkHex(rep, obj.get("prompt_sha256") orelse .null, try cat(a, where, ".prompt_sha256"), 64, false);
    const tokens_in = obj.get("tokens_in") orelse .null;
    _ = rep.check(isIntValue(tokens_in) and intGe(tokens_in, 0), try cat(a, where, ".tokens_in"), "field", "expected a non-negative integer");
    const seed = obj.get("seed") orelse .null;
    _ = rep.check(seed == .null or isIntValue(seed), try cat(a, where, ".seed"), "field", "expected null or an integer");
    const temperature = obj.get("temperature") orelse .null;
    _ = rep.check(temperature == .null or (isNumberValue(temperature) and numberGeZero(temperature)), try cat(a, where, ".temperature"), "field", "expected null or a number >= 0");
}

fn checkResponse(rep: *Report, a: Allocator, value: std.json.Value, where: []const u8) !void {
    if (!try checkKeys(rep, a, value, &RESPONSE_KEYS, where)) return;
    const obj = value.object;
    const declared_tokens = obj.get("tokens_sha256") orelse .null;
    _ = checkHex(rep, declared_tokens, try cat(a, where, ".tokens_sha256"), 64, false);
    const tokens = obj.get("tokens") orelse .null;
    if (tokens != .null) {
        var ok_tokens = tokens == .array;
        if (ok_tokens) {
            for (tokens.array.items) |tok| {
                if (!isIntValue(tok)) {
                    ok_tokens = false;
                    break;
                }
            }
        }
        _ = rep.check(ok_tokens, try cat(a, where, ".tokens"), "field", "expected null or a list of integers");
        if (ok_tokens) {
            const computed = try tokenSha256(a, tokens.array.items);
            const detail = try std.fmt.allocPrint(a, "recomputed {s} does not match declared {s}", .{ computed, try valueDetail(a, declared_tokens) });
            _ = rep.check(eqStringScalar(computed, declared_tokens), where, "tokens_sha256", detail);
        }
    }
    const finish = obj.get("finish_reason") orelse .null;
    const ok_finish = finish == .string and validFinishReason(finish.string);
    _ = rep.check(ok_finish, try cat(a, where, ".finish_reason"), "finish_reason", "expected 1-32 printable ASCII characters without whitespace");
    const tool_calls = obj.get("tool_calls") orelse .null;
    if (!rep.check(tool_calls == .array, try cat(a, where, ".tool_calls"), "schema", "expected a list")) return;
    for (tool_calls.array.items, 0..) |call, index| {
        const call_where = try std.fmt.allocPrint(a, "{s}.tool_calls[{d}]", .{ where, index });
        if (!try checkKeys(rep, a, call, &TOOL_CALL_KEYS, call_where)) continue;
        const call_obj = call.object;
        const name = call_obj.get("name") orelse .null;
        _ = rep.check(name == .string and name.string.len > 0, try cat(a, call_where, ".name"), "field", "expected a non-empty string");
        const declared_args = call_obj.get("args_sha256") orelse .null;
        _ = checkHex(rep, declared_args, try cat(a, call_where, ".args_sha256"), 64, false);
        const args = call_obj.get("args") orelse .null;
        if (args != .null) {
            const ok_args = args == .object or args == .array;
            _ = rep.check(ok_args, try cat(a, call_where, ".args"), "field", "expected null, an object or a list");
            if (ok_args) {
                const computed = try sha256Canonical(a, args);
                const detail = try std.fmt.allocPrint(a, "recomputed {s} does not match declared {s}", .{ computed, try valueDetail(a, declared_args) });
                _ = rep.check(eqStringScalar(computed, declared_args), call_where, "args_sha256", detail);
            }
        }
    }
}

fn checkState(rep: *Report, a: Allocator, value: std.json.Value, where: []const u8) !bool {
    if (!try checkKeys(rep, a, value, &STATE_KEYS, where)) return false;
    const obj = value.object;
    const declared_state = obj.get("state_sha256") orelse .null;
    _ = checkHex(rep, declared_state, try cat(a, where, ".state_sha256"), 64, false);
    _ = checkHex(rep, obj.get("parent_state_sha256") orelse .null, try cat(a, where, ".parent_state_sha256"), 64, true);
    _ = checkHex(rep, obj.get("tfsnap_sha256") orelse .null, try cat(a, where, ".tfsnap_sha256"), 64, true);
    const kv_fork_id = obj.get("kv_fork_id") orelse .null;
    const ok_kv = kv_fork_id == .null or (kv_fork_id == .string and validKvForkId(kv_fork_id.string));
    _ = rep.check(ok_kv, try cat(a, where, ".kv_fork_id"), "kv_fork_id", "expected null or kvf_ with 32 lowercase hex chars");
    const descriptor = obj.get("descriptor") orelse .null;
    if (descriptor != .null) {
        const ok_descriptor = descriptor == .object;
        _ = rep.check(ok_descriptor, try cat(a, where, ".descriptor"), "field", "expected null or an object");
        if (ok_descriptor) {
            const computed = try sha256Canonical(a, descriptor);
            const detail = try std.fmt.allocPrint(a, "recomputed {s} does not match declared {s}", .{ computed, try valueDetail(a, declared_state) });
            _ = rep.check(eqStringScalar(computed, declared_state), where, "state_sha256", detail);
        }
    }
    return true;
}

fn checkEngine(rep: *Report, a: Allocator, value: std.json.Value, where: []const u8) !void {
    if (!try checkKeys(rep, a, value, &ENGINE_KEYS, where)) return;
    const obj = value.object;
    for ([_][]const u8{ "version", "backend", "model" }) |key| {
        const v = obj.get(key) orelse .null;
        const suffix: []const u8 = if (std.mem.eql(u8, key, "version")) ".version" else if (std.mem.eql(u8, key, "backend")) ".backend" else ".model";
        _ = rep.check(v == .string and v.string.len > 0, try cat(a, where, suffix), "field", "expected a non-empty string");
    }
    const tp_ranks = obj.get("tp_ranks") orelse .null;
    _ = rep.check(isIntValue(tp_ranks) and intGe(tp_ranks, 1), try cat(a, where, ".tp_ranks"), "field", "expected an integer >= 1");
    _ = checkHex(rep, obj.get("adapter_sha256") orelse .null, try cat(a, where, ".adapter_sha256"), 64, true);
}

/// Shape-checks a signature field; returns whether it is an object.
fn checkSignature(rep: *Report, a: Allocator, value: std.json.Value, where: []const u8) !bool {
    if (value == .null) return false;
    if (value != .object) {
        _ = rep.check(false, where, "signature.format", "expected null or an object");
        return false;
    }
    _ = try checkKeys(rep, a, value, &SIGNATURE_KEYS, where);
    const obj = value.object;
    _ = rep.check(isStringEq(obj.get("alg") orelse .null, "ed25519"), where, "signature.format", "alg must be \"ed25519\"");
    _ = rep.check(isStringEq(obj.get("domain") orelse .null, domain), where, "signature.format", "domain must be " ++ domain);
    const public_key = obj.get("public_key") orelse .null;
    _ = rep.check(public_key == .string and isLowerHexN(public_key.string, 64), try cat(a, where, ".public_key"), "signature.format", "expected 64 lowercase hex characters");
    const sig = obj.get("signature") orelse .null;
    _ = rep.check(sig == .string and isLowerHexN(sig.string, 128), try cat(a, where, ".signature"), "signature.format", "expected 128 lowercase hex characters");
    return true;
}

fn verifyEd25519(rep: *Report, a: Allocator, signature: std.json.Value, receipt: ?[]const u8, where: []const u8, expected: [32]u8) !void {
    if (signature == .null or signature != .object) return;
    const obj = signature.object;
    const pub_v = obj.get("public_key") orelse .null;
    const sig_v = obj.get("signature") orelse .null;
    var ok = false;
    var detail: []const u8 = "signature does not verify";
    if (pub_v == .string and isLowerHexN(pub_v.string, 64) and sig_v == .string and isLowerHexN(sig_v.string, 128)) {
        var pk_bytes: [32]u8 = undefined;
        _ = std.fmt.hexToBytes(&pk_bytes, pub_v.string) catch unreachable;
        var sig_bytes: [64]u8 = undefined;
        _ = std.fmt.hexToBytes(&sig_bytes, sig_v.string) catch unreachable;
        if (!std.mem.eql(u8, &pk_bytes, &expected)) {
            detail = "public_key does not match expected key";
        } else if (receipt) |rhex| {
            var msg: std.ArrayList(u8) = .empty;
            defer msg.deinit(a);
            try msg.appendSlice(a, sign_prefix);
            try msg.appendSlice(a, rhex);
            if (Ed25519.PublicKey.fromBytes(pk_bytes)) |pk| {
                const sig = Ed25519.Signature.fromBytes(sig_bytes);
                if (sig.verifyStrict(msg.items, pk)) |_| {
                    ok = true;
                } else |_| {}
            } else |_| {
                detail = "public key is not a valid Ed25519 point";
            }
        }
    } else {
        detail = "signature field is malformed";
    }
    _ = rep.check(ok, where, "signature.value", detail);
}

const TurnOut = struct {
    receipt: ?[]const u8,
    state_sha: std.json.Value,
};

fn checkTurn(
    rep: *Report,
    a: Allocator,
    turn: std.json.Value,
    index: usize,
    chain_session: std.json.Value,
    previous_receipt: ?[]const u8,
    previous_state: std.json.Value,
    row: *TurnRow,
    opts: VerifyOptions,
    is_head: bool,
) !TurnOut {
    const where = try std.fmt.allocPrint(a, "turn[{d}]", .{index});
    if (turn != .object) {
        _ = rep.check(false, where, "schema", "expected a JSON object");
        return .{ .receipt = null, .state_sha = .null };
    }
    const obj = turn.object;
    const receipt = try receiptSha256(a, turn);
    row.receipt = receipt;

    _ = try checkKeys(rep, a, turn, &TURN_KEYS, where);
    _ = rep.check(isStringEq(obj.get("version") orelse .null, "0"), try cat(a, where, ".version"), "version", "turn version must be \"0\"");
    const turn_session = obj.get("session_id") orelse .null;
    const ok_turn_session = turn_session == .string and chain_session == .string and std.mem.eql(u8, turn_session.string, chain_session.string);
    _ = rep.check(ok_turn_session, try cat(a, where, ".session_id"), "session_id", "must equal the chain session_id");
    const turn_index = obj.get("turn_index") orelse .null;
    _ = rep.check(isIntValue(turn_index) and intEq(turn_index, @intCast(index)), try cat(a, where, ".turn_index"), "turn_index", try std.fmt.allocPrint(a, "expected {d}", .{index}));

    const parent = obj.get("parent_receipt_sha256") orelse .null;
    const parent_where = try cat(a, where, ".parent_receipt_sha256");
    const parent_ok = checkHex(rep, parent, parent_where, 64, true);
    if (parent_ok and parent == .string) row.parent = parent.string[0..12];
    if (index == 0) {
        _ = rep.check(parent == .null, parent_where, "parent_receipt_sha256", "turn 0 parent must be null");
    } else if (parent == .null) {
        _ = rep.check(false, parent_where, "parent_receipt_sha256", "parent is required after turn 0");
    } else {
        const ok = previous_receipt != null and parent == .string and std.mem.eql(u8, parent.string, previous_receipt.?);
        const detail = try std.fmt.allocPrint(a, "declared {s} does not match turn[{d}] receipt {s}", .{ displayHex(parent), index - 1, previous_receipt orelse "None" });
        _ = rep.check(ok, parent_where, "parent_receipt_sha256", detail);
    }

    try checkRequest(rep, a, obj.get("request") orelse .null, try cat(a, where, ".request"));
    try checkResponse(rep, a, obj.get("response") orelse .null, try cat(a, where, ".response"));
    const state_val = obj.get("state") orelse .null;
    const state_where = try cat(a, where, ".state");
    const state_is_obj = try checkState(rep, a, state_val, state_where);
    const state_sha: std.json.Value = if (state_is_obj) (state_val.object.get("state_sha256") orelse .null) else .null;
    if (state_sha == .string and isLowerHexN(state_sha.string, 64)) row.state = state_sha.string[0..12];
    if (state_is_obj) {
        const parent_state = state_val.object.get("parent_state_sha256") orelse .null;
        const ps_where = try cat(a, state_where, ".parent_state_sha256");
        if (index == 0) {
            _ = rep.check(parent_state == .null, ps_where, "parent_state_sha256", "turn 0 parent state must be null");
        } else if (parent_state == .null) {
            _ = rep.check(false, ps_where, "parent_state_sha256", "parent state is required after turn 0");
        } else {
            const ok = previous_state != .null and jsonValuesEqual(a, parent_state, previous_state);
            const detail = try std.fmt.allocPrint(a, "declared {s} does not match turn[{d}] state {s}", .{ displayHex(parent_state), index - 1, try valueDetail(a, previous_state) });
            _ = rep.check(ok, ps_where, "parent_state_sha256", detail);
        }
    }
    try checkEngine(rep, a, obj.get("engine") orelse .null, try cat(a, where, ".engine"));
    const signature = obj.get("signature") orelse .null;
    const sig_where = try cat(a, where, ".signature");
    _ = try checkSignature(rep, a, signature, sig_where);
    if (opts.expected_pubkey) |expected| {
        if (signature == .null) {
            // Fail closed: with --pubkey the head turn must carry a signature.
            if (is_head) _ = rep.check(false, sig_where, "signature.value", "signed head turn is required when a public key is given");
        } else try verifyEd25519(rep, a, signature, receipt, sig_where, expected);
    }
    const notes = obj.get("notes") orelse .null;
    _ = rep.check(notes == .null or notes == .object, try cat(a, where, ".notes"), "field", "expected null or an object");
    const response = obj.get("response") orelse .null;
    const finish: std.json.Value = if (response == .object) (response.object.get("finish_reason") orelse .null) else .null;
    if (finish == .string and validFinishReason(finish.string)) row.finish = finish.string;

    return .{ .receipt = receipt, .state_sha = state_sha };
}

fn checkChain(rep: *Report, a: Allocator, data: std.json.Value, info: *Info, opts: VerifyOptions) !void {
    if (data != .object) {
        _ = rep.check(false, "chain", "schema", "expected a JSON object");
        return;
    }
    const obj = data.object;
    _ = try checkKeys(rep, a, data, &CHAIN_KEYS, "chain");
    _ = rep.check(isStringEq(obj.get("chain_version") orelse .null, "0"), "chain", "version", "chain_version must be \"0\"");
    const session_val = obj.get("session_id") orelse .null;
    const ok_session = session_val == .string and validSessionId(session_val.string);
    _ = rep.check(ok_session, "chain.session_id", "session_id", "expected 8-128 of [A-Za-z0-9._:-]");
    if (ok_session) info.session = session_val.string;
    _ = checkHex(rep, obj.get("head") orelse .null, "chain.head", 64, false);
    const turns_val = obj.get("turns") orelse .null;
    if (!rep.check(turns_val == .array, "chain.turns", "schema", "expected a list")) return;
    const turns = turns_val.array.items;
    if (!rep.check(turns.len >= 1, "chain.turns", "schema", "expected at least one turn")) return;
    info.turns = turns.len;

    var previous_receipt: ?[]const u8 = null;
    var previous_state: std.json.Value = .null;
    var last_receipt: ?[]const u8 = null;
    for (turns, 0..) |turn, index| {
        try info.rows.append(a, .{
            .index = index,
            .parent = "-",
            .receipt = "-",
            .state = "-",
            .finish = "-",
        });
        const row = &info.rows.items[info.rows.items.len - 1];
        if (turn == .object and (turn.object.get("signature") orelse .null) != .null) info.signatures_present += 1;
        const out = try checkTurn(rep, a, turn, index, session_val, previous_receipt, previous_state, row, opts, index == turns.len - 1);
        previous_receipt = out.receipt;
        previous_state = out.state_sha;
        last_receipt = out.receipt;
    }
    const computed = last_receipt;
    const declared_head = obj.get("head") orelse .null;
    const head_ok = computed != null and eqStringScalar(computed.?, declared_head);
    const detail = try std.fmt.allocPrint(a, "declared {s} does not match computed {s}", .{ try valueDetail(a, declared_head), computed orelse "None" });
    _ = rep.check(head_ok, "chain", "head", detail);
    info.head = computed;
}

fn makeResult(arena: std.heap.ArenaAllocator, rep: *Report, info: *Info) VerifyResult {
    return .{
        .arena = arena,
        .failures = rep.failures.items,
        .checks = rep.checks,
        .session = info.session,
        .turns = info.turns,
        .signatures_present = info.signatures_present,
        .rows = info.rows.items,
        .head = info.head,
    };
}

/// Verifies a v0 session chain document against rules R1-R10; returns the computed head and failures.
pub fn verifyChain(gpa: Allocator, bytes: []const u8, opts: VerifyOptions) !VerifyResult {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    var rep = Report{ .a = a };
    var info = Info{};

    const outcome = try canon.parseForVerify(a, bytes);
    switch (outcome) {
        .fail => |detail| {
            _ = rep.check(false, "document", "json", detail);
            if (rep.oom) return error.OutOfMemory;
            return makeResult(arena, &rep, &info);
        },
        .ok => |parsed_value| {
            var parsed = parsed_value;
            defer parsed.deinit();
            try checkChain(&rep, a, parsed.value, &info, opts);
        },
    }
    if (rep.oom) return error.OutOfMemory;
    return makeResult(arena, &rep, &info);
}
