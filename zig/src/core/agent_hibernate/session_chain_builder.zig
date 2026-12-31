//! Native Zig builder, Ed25519 signer, and strict verifier for v0 turn-chained session receipts (Refs #11752).
const std = @import("std");
const Allocator = std.mem.Allocator;
const sc = @import("session_chain.zig");
const canon = @import("session_chain_canon.zig");

pub const Ed25519 = sc.Ed25519;

pub const Error = error{
    InvalidSessionId,
    EmptyChain,
    InvalidHex,
    InvalidFinishReason,
    InvalidTpRanks,
    InvalidTemperature,
    InvalidKvForkId,
    InvalidJsonFragment,
    TokensHashMismatch,
    ArgsHashMismatch,
    StateHashMismatch,
    MissingTokensDigest,
    MissingArgsDigest,
    InvalidToolName,
    InvalidEngineField,
    SignatureInvalid,
    VerificationFailed,
};

pub const EngineSpec = struct {
    version: []const u8,
    backend: []const u8,
    tp_ranks: u32 = 1,
    model: []const u8,
    adapter_sha256: ?[]const u8 = null,
};

pub const ToolCallSpec = struct {
    name: []const u8,
    args_json: ?[]const u8 = null,
    args_sha256: ?[]const u8 = null,
};

pub const StateSpec = struct {
    state_sha256: []const u8,
    tfsnap_sha256: ?[]const u8 = null,
    kv_fork_id: ?[]const u8 = null,
    descriptor_json: ?[]const u8 = null,
};

pub const TurnInput = struct {
    prompt_sha256: []const u8,
    tokens_in: u64,
    seed: ?i64 = null,
    temperature: f64 = 0.0,
    response_tokens: ?[]const i64 = null,
    response_tokens_sha256: ?[]const u8 = null,
    finish_reason: []const u8 = "stop",
    tool_calls: []const ToolCallSpec = &.{},
    state: StateSpec,
    engine: EngineSpec,
    notes_json: ?[]const u8 = null,
};

pub const StrictSummary = struct {
    head: [64]u8,
    turns: usize,
    signatures_present: usize,
};

/// Compute lowercase hex SHA-256 over arbitrary prompt or config bytes.
pub fn hashBytes(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

/// Compute lowercase hex SHA-256 over compact JSON token array `[t0,t1,...]` matching session_chain_canon.
pub fn hashTokenIds(gpa: Allocator, tokens: []const i64) Allocator.Error![64]u8 {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.append(gpa, '[');
    for (tokens, 0..) |tok, idx| {
        if (idx > 0) try out.append(gpa, ',');
        var buf: [32]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, "{d}", .{tok}) catch unreachable;
        try out.appendSlice(gpa, s);
    }
    try out.append(gpa, ']');
    return hashBytes(out.items);
}

fn isLowerHexN(s: []const u8, n: usize) bool {
    if (s.len != n) return false;
    for (s) |ch| {
        const ok = (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f');
        if (!ok) return false;
    }
    return true;
}

fn validSessionId(s: []const u8) bool {
    if (s.len < 8 or s.len > 64) return false;
    for (s) |ch| {
        const ok = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or
            (ch >= '0' and ch <= '9') or ch == '.' or ch == '_' or ch == '-';
        if (!ok) return false;
    }
    return true;
}

fn validFinishReason(s: []const u8) bool {
    const allowed = [_][]const u8{ "stop", "length", "tool_calls", "cancelled", "error" };
    for (allowed) |k| if (std.mem.eql(u8, s, k)) return true;
    return false;
}

fn validKvForkId(s: []const u8) bool {
    if (!std.mem.startsWith(u8, s, "kvf_")) return false;
    const tail = s[4..];
    if (tail.len != 32) return false;
    for (tail) |ch| {
        const ok = (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f');
        if (!ok) return false;
    }
    return true;
}

fn parseObjectFragment(a: Allocator, raw: []const u8) (Allocator.Error || Error)!std.json.Value {
    const parsed = sc.parseDocument(a, raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJsonFragment,
    };
    if (parsed.value != .object) return error.InvalidJsonFragment;
    return parsed.value;
}

fn intVal(a: Allocator, n: i64) Allocator.Error!std.json.Value {
    return .{ .number_string = try std.fmt.allocPrint(a, "{d}", .{n}) };
}

fn u64Val(a: Allocator, n: u64) Allocator.Error!std.json.Value {
    return .{ .number_string = try std.fmt.allocPrint(a, "{d}", .{n}) };
}

fn f64Val(a: Allocator, v: f64) (Allocator.Error || Error)!std.json.Value {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    canon.appendPythonFloatRepr(a, &buf, v) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidTemperature,
    };
    return .{ .number_string = try buf.toOwnedSlice(a) };
}

fn validateTurnInput(input: TurnInput) Error!void {
    if (!isLowerHexN(input.prompt_sha256, 64)) return error.InvalidHex;
    if (!isLowerHexN(input.state.state_sha256, 64)) return error.InvalidHex;
    if (input.state.tfsnap_sha256) |h| if (!isLowerHexN(h, 64)) return error.InvalidHex;
    if (input.state.kv_fork_id) |k| if (!validKvForkId(k)) return error.InvalidKvForkId;
    if (!validFinishReason(input.finish_reason)) return error.InvalidFinishReason;
    if (input.engine.tp_ranks == 0) return error.InvalidTpRanks;
    if (input.engine.version.len == 0 or input.engine.backend.len == 0 or input.engine.model.len == 0) return error.InvalidEngineField;
    if (input.engine.adapter_sha256) |h| if (!isLowerHexN(h, 64)) return error.InvalidHex;
    if (!std.math.isFinite(input.temperature) or input.temperature < 0.0) return error.InvalidTemperature;
    if (input.response_tokens == null and input.response_tokens_sha256 == null) return error.MissingTokensDigest;
    if (input.response_tokens_sha256) |h| if (!isLowerHexN(h, 64)) return error.InvalidHex;
    for (input.tool_calls) |tc| {
        if (tc.name.len == 0) return error.InvalidToolName;
        if (tc.args_json == null and tc.args_sha256 == null) return error.MissingArgsDigest;
        if (tc.args_sha256) |h| if (!isLowerHexN(h, 64)) return error.InvalidHex;
    }
}

/// Incremental turn-chained session receipt builder producing canonical v0 documents.
pub const ChainBuilder = struct {
    gpa: Allocator,
    session_id: []u8,
    turns: std.ArrayList([]u8) = .empty,
    head: ?[64]u8 = null,
    last_state: ?[64]u8 = null,

    pub fn init(gpa: Allocator, session_id: []const u8) (Allocator.Error || Error)!ChainBuilder {
        if (!validSessionId(session_id)) return error.InvalidSessionId;
        return .{
            .gpa = gpa,
            .session_id = try gpa.dupe(u8, session_id),
        };
    }

    /// Resume a builder from an existing JSON chain after strict R1-R10 (and optional Ed25519) verification.
    pub fn fromExisting(gpa: Allocator, chain_json: []const u8, expected_pubkey: ?[32]u8) (Allocator.Error || Error)!ChainBuilder {
        var ver = sc.verifyChain(gpa, chain_json, .{ .expected_pubkey = expected_pubkey }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.VerificationFailed,
        };
        defer ver.deinit();
        if (!ver.passed() or ver.turns == 0 or ver.head == null) return error.VerificationFailed;

        var parsed = sc.parseDocument(gpa, chain_json) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.VerificationFailed,
        };
        defer parsed.deinit();
        const root = parsed.value.object;
        const sid = root.get("session_id").?.string;
        const turns_arr = root.get("turns").?.array.items;

        var b = try ChainBuilder.init(gpa, sid);
        errdefer b.deinit();
        try b.turns.ensureTotalCapacity(gpa, turns_arr.len);
        for (turns_arr) |tv| {
            const turn_bytes = canon.canonicalJson(gpa, tv) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.VerificationFailed,
            };
            b.turns.appendAssumeCapacity(turn_bytes);
        }
        const head_str = ver.head.?;
        if (head_str.len != 64) return error.VerificationFailed;
        var head_buf: [64]u8 = undefined;
        @memcpy(&head_buf, head_str);
        b.head = head_buf;

        const last_state_val = turns_arr[turns_arr.len - 1].object.get("state").?.object.get("state_sha256").?;
        if (last_state_val != .string or !isLowerHexN(last_state_val.string, 64)) return error.VerificationFailed;
        var st_buf: [64]u8 = undefined;
        @memcpy(&st_buf, last_state_val.string);
        b.last_state = st_buf;
        return b;
    }

    pub fn deinit(self: *ChainBuilder) void {
        for (self.turns.items) |tb| self.gpa.free(tb);
        self.turns.deinit(self.gpa);
        self.gpa.free(self.session_id);
        self.* = undefined;
    }

    pub fn turnCount(self: *const ChainBuilder) usize {
        return self.turns.items.len;
    }

    pub fn headHex(self: *const ChainBuilder) ?[]const u8 {
        return if (self.head) |*h| h[0..] else null;
    }

    pub fn lastStateHex(self: *const ChainBuilder) ?[]const u8 {
        return if (self.last_state) |*s| s[0..] else null;
    }

    /// Append one turn bound to the prior turn receipt and prior state hash, optionally signed with Ed25519.
    pub fn appendTurn(self: *ChainBuilder, input: TurnInput, signer: ?Ed25519.KeyPair) (Allocator.Error || Error)![]const u8 {
        try validateTurnInput(input);
        var arena = std.heap.ArenaAllocator.init(self.gpa);
        defer arena.deinit();
        const a = arena.allocator();

        var req: std.json.ObjectMap = .empty;
        try req.put(a, "prompt_sha256", .{ .string = input.prompt_sha256 });
        try req.put(a, "tokens_in", try u64Val(a, input.tokens_in));
        try req.put(a, "seed", if (input.seed) |sd| try intVal(a, sd) else .null);
        try req.put(a, "temperature", try f64Val(a, input.temperature));

        const tok_hash_buf: [64]u8 = blk: {
            if (input.response_tokens) |toks| {
                const computed = try hashTokenIds(a, toks);
                if (input.response_tokens_sha256) |decl| {
                    if (!std.mem.eql(u8, decl, &computed)) return error.TokensHashMismatch;
                }
                break :blk computed;
            }
            var h: [64]u8 = undefined;
            @memcpy(&h, input.response_tokens_sha256.?);
            break :blk h;
        };

        var resp: std.json.ObjectMap = .empty;
        try resp.put(a, "tokens_sha256", .{ .string = try a.dupe(u8, &tok_hash_buf) });
        if (input.response_tokens) |toks| {
            var arr = std.json.Array.init(a);
            try arr.ensureTotalCapacity(toks.len);
            for (toks) |tok| arr.appendAssumeCapacity(try intVal(a, tok));
            try resp.put(a, "tokens", .{ .array = arr });
        } else {
            try resp.put(a, "tokens", .null);
        }
        try resp.put(a, "finish_reason", .{ .string = input.finish_reason });

        var tc_arr = std.json.Array.init(a);
        try tc_arr.ensureTotalCapacity(input.tool_calls.len);
        for (input.tool_calls) |tc| {
            var tc_obj: std.json.ObjectMap = .empty;
            try tc_obj.put(a, "name", .{ .string = tc.name });
            if (tc.args_json) |raw_args| {
                const args_val = try parseObjectFragment(a, raw_args);
                const computed_args = canon.sha256Canonical(a, args_val) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidJsonFragment,
                };
                if (tc.args_sha256) |decl| {
                    if (!std.mem.eql(u8, decl, computed_args)) return error.ArgsHashMismatch;
                }
                try tc_obj.put(a, "args_sha256", .{ .string = computed_args });
                try tc_obj.put(a, "args", args_val);
            } else {
                try tc_obj.put(a, "args_sha256", .{ .string = tc.args_sha256.? });
                try tc_obj.put(a, "args", .null);
            }
            tc_arr.appendAssumeCapacity(.{ .object = tc_obj });
        }
        try resp.put(a, "tool_calls", .{ .array = tc_arr });

        var st: std.json.ObjectMap = .empty;
        try st.put(a, "state_sha256", .{ .string = input.state.state_sha256 });
        try st.put(a, "parent_state_sha256", if (self.last_state) |*ps| .{ .string = ps[0..] } else .null);
        try st.put(a, "tfsnap_sha256", if (input.state.tfsnap_sha256) |h| .{ .string = h } else .null);
        try st.put(a, "kv_fork_id", if (input.state.kv_fork_id) |k| .{ .string = k } else .null);
        if (input.state.descriptor_json) |raw_desc| {
            const desc_val = try parseObjectFragment(a, raw_desc);
            const computed_state = canon.sha256Canonical(a, desc_val) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidJsonFragment,
            };
            if (!std.mem.eql(u8, computed_state, input.state.state_sha256)) return error.StateHashMismatch;
            try st.put(a, "descriptor", desc_val);
        } else {
            try st.put(a, "descriptor", .null);
        }

        var eng: std.json.ObjectMap = .empty;
        try eng.put(a, "version", .{ .string = input.engine.version });
        try eng.put(a, "backend", .{ .string = input.engine.backend });
        try eng.put(a, "tp_ranks", try u64Val(a, input.engine.tp_ranks));
        try eng.put(a, "model", .{ .string = input.engine.model });
        try eng.put(a, "adapter_sha256", if (input.engine.adapter_sha256) |h| .{ .string = h } else .null);

        var turn: std.json.ObjectMap = .empty;
        try turn.put(a, "version", .{ .string = "0" });
        try turn.put(a, "session_id", .{ .string = self.session_id });
        try turn.put(a, "turn_index", try u64Val(a, self.turns.items.len));
        try turn.put(a, "parent_receipt_sha256", if (self.head) |*p| .{ .string = p[0..] } else .null);
        try turn.put(a, "request", .{ .object = req });
        try turn.put(a, "response", .{ .object = resp });
        try turn.put(a, "state", .{ .object = st });
        try turn.put(a, "engine", .{ .object = eng });
        try turn.put(a, "signature", .null);
        if (input.notes_json) |raw_notes| {
            try turn.put(a, "notes", try parseObjectFragment(a, raw_notes));
        } else {
            try turn.put(a, "notes", .null);
        }

        const receipt_hex = canon.receiptSha256(a, .{ .object = turn }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidJsonFragment,
        };
        if (receipt_hex.len != 64) return error.VerificationFailed;

        if (signer) |kp| {
            var msg: [canon.sign_prefix.len + 64]u8 = undefined;
            @memcpy(msg[0..canon.sign_prefix.len], canon.sign_prefix);
            @memcpy(msg[canon.sign_prefix.len..], receipt_hex);
            const sig = kp.sign(&msg, null) catch return error.SignatureInvalid;
            const pk_hex = std.fmt.bytesToHex(kp.public_key.bytes, .lower);
            const sig_hex = std.fmt.bytesToHex(sig.toBytes(), .lower);
            var sig_obj: std.json.ObjectMap = .empty;
            try sig_obj.put(a, "alg", .{ .string = "ed25519" });
            try sig_obj.put(a, "domain", .{ .string = canon.domain });
            try sig_obj.put(a, "public_key", .{ .string = try a.dupe(u8, &pk_hex) });
            try sig_obj.put(a, "signature", .{ .string = try a.dupe(u8, &sig_hex) });
            try turn.put(a, "signature", .{ .object = sig_obj });
        }

        const turn_bytes = canon.canonicalJson(self.gpa, .{ .object = turn }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidJsonFragment,
        };
        errdefer self.gpa.free(turn_bytes);
        try self.turns.append(self.gpa, turn_bytes);

        var next_head: [64]u8 = undefined;
        @memcpy(&next_head, receipt_hex);
        var next_state: [64]u8 = undefined;
        @memcpy(&next_state, input.state.state_sha256);
        self.head = next_head;
        self.last_state = next_state;
        return self.head.?[0..];
    }

    /// Serialize the full chain in canonical v0 JSON and self-verify before returning.
    pub fn toJson(self: *const ChainBuilder, gpa: Allocator) (Allocator.Error || Error)![]u8 {
        if (self.turns.items.len == 0 or self.head == null) return error.EmptyChain;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.appendSlice(gpa, "{\"chain_version\":\"0\",\"head\":\"");
        try out.appendSlice(gpa, self.head.?[0..]);
        try out.appendSlice(gpa, "\",\"session_id\":\"");
        try out.appendSlice(gpa, self.session_id);
        try out.appendSlice(gpa, "\",\"turns\":[");
        for (self.turns.items, 0..) |tb, i| {
            if (i > 0) try out.append(gpa, ',');
            try out.appendSlice(gpa, tb);
        }
        try out.appendSlice(gpa, "]}");
        const bytes = try out.toOwnedSlice(gpa);
        errdefer gpa.free(bytes);

        var ver = sc.verifyChain(gpa, bytes, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.VerificationFailed,
        };
        defer ver.deinit();
        if (!ver.passed()) return error.VerificationFailed;
        return bytes;
    }
};

/// Verify a v0 turn-chained receipt document fail-closed and return its verified head and turn counts.
pub fn verifyStrict(gpa: Allocator, chain_json: []const u8, expected_pubkey: ?[32]u8) (Allocator.Error || Error)!StrictSummary {
    var ver = sc.verifyChain(gpa, chain_json, .{ .expected_pubkey = expected_pubkey }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.VerificationFailed,
    };
    defer ver.deinit();
    if (!ver.passed() or ver.head == null or ver.head.?.len != 64) return error.VerificationFailed;
    var head: [64]u8 = undefined;
    @memcpy(&head, ver.head.?);
    return .{
        .head = head,
        .turns = ver.turns,
        .signatures_present = ver.signatures_present,
    };
}
