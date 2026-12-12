//! Opt-in Provenance-Gated Majority Decoding (PGMD, default-off TF_INK2_PGMD=0) for Inkling-2-Mini.
const std = @import("std");
const builtin = @import("builtin");
const env = @import("sys").environment;

pub const none: u32 = 0xFFFF_FFFF;
pub const max_k: usize = 8;
pub const max_scan: usize = 262_144;
pub const default_min_k: usize = 4;

/// Default PGMD state when TF_INK2_PGMD is unset (strictly default-off for bit-exact baseline serving).
pub const default_enabled: bool = false;

pub const Kind = enum(u8) {
    self,
    xscribe,
    novel,
};

pub const Lock = union(enum) {
    none,
    lock_any,
    lock_if_token: u32,
};

pub const Provenance = struct {
    kind: Kind,
    copy_tok: u32 = none,
    hit_e: ?usize = null,
    match_k: usize = 0,
};

pub const RoleTokens = struct {
    model: u32 = none,
    user: u32 = none,
    system: u32 = none,
    tool: u32 = none,
    thinking: u32 = none, // content markers: the first after a role header or end of message opens a block
    text: u32 = none,
    tool_text: u32 = none,
    tool_error: u32 = none,
    tool_json: u32 = none,
    end: u32 = none,
};

/// Native Inkling-2-Mini chat role and content marker token IDs (release tokenizer).
pub const inkling2_roles: RoleTokens = .{
    .user = 200000,
    .model = 200001,
    .system = 200002,
    .tool = 200003,
    .text = 200004,
    .thinking = 200008,
    .end = 200010,
    .tool_error = 200022,
    .tool_json = 200049,
    .tool_text = 200057,
};

/// Read `TF_INK2_PGMD` through `platform.environment` (default false).
pub fn readEnabled() !bool {
    return env.read(bool, "TF_INK2_PGMD", default_enabled);
}

/// Process-cached PGMD toggle in serving builds; uncached in unit tests so env changes take effect immediately.
pub fn enabled() bool {
    if (builtin.is_test) return readEnabled() catch default_enabled;
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = readEnabled() catch default_enabled;
    return S.v.?;
}

/// Map provenance and thinking state to a majority lock (SELF unlocked; XSCRIBE copy_tok; NOVEL answer only).
pub fn lockFor(prov: Provenance, think_open: bool) Lock {
    return switch (prov.kind) {
        .self => .none,
        .xscribe => if (prov.copy_tok != none) .{ .lock_if_token = prov.copy_tok } else .none,
        .novel => if (!think_open) .lock_any else .none,
    };
}

inline fn at(head: []const u32, tail: []const u32, idx: usize) u32 {
    return if (idx < head.len) head[idx] else tail[idx - head.len];
}

fn isShortSelfRun(head: []const u32, tail: []const u32, n: usize, prompt_len: usize) bool {
    if (n <= prompt_len) return false;
    const em_len = n - prompt_len;
    if (em_len < 3) return false;
    // Period-1 run (>= 3 identical tail tokens in reply).
    const t0 = at(head, tail, n - 1);
    if (at(head, tail, n - 2) == t0 and at(head, tail, n - 3) == t0) return true;
    // Period-2..4 short self-repetition in current reply (>= p + 2 matching tail tokens).
    inline for (2..5) |p| {
        if (em_len >= 2 * p + 2) {
            var ok = true;
            for (0..p + 2) |k| {
                if (at(head, tail, n - 1 - k) != at(head, tail, n - 1 - p - k)) {
                    ok = false;
                    break;
                }
            }
            if (ok) return true;
        }
    }
    return false;
}

fn isAssistantOrigin(head: []const u32, tail: []const u32, hit_e: usize, prompt_len: usize, assistant_spans: []const [2]u32, roles: RoleTokens) bool {
    if (hit_e >= prompt_len) return true;
    for (assistant_spans) |span| {
        if (hit_e >= span[0] and hit_e < span[1]) return true;
    }
    if (roles.model != none) {
        var i: usize = hit_e;
        while (true) {
            const tok = at(head, tail, i);
            if (tok == roles.model) return true;
            if (tok == roles.user or tok == roles.system or tok == roles.tool) return false;
            if (i == 0) break;
            i -= 1;
        }
    }
    return false;
}

/// Classify the next position after `head ++ tail` via backwards suffix lookup and prompt role spans.
pub fn classifySplit(
    head: []const u32,
    tail: []const u32,
    prompt_len: usize,
    assistant_spans: []const [2]u32,
    roles: RoleTokens,
    min_k_in: usize,
    vocab: usize,
) Provenance {
    const n = head.len + tail.len;
    if (isShortSelfRun(head, tail, n, prompt_len)) {
        return .{ .kind = .self };
    }
    const min_k = std.math.clamp(min_k_in, 2, max_k);
    if (n < min_k + 2) return .{ .kind = .novel };
    const t0 = at(head, tail, n - 1);
    const t1 = at(head, tail, n - 2);
    const lo: usize = @max(min_k - 1, n -| max_scan);
    var best_e: ?usize = null;
    var best_k: usize = 0;
    var e: usize = n - 3;
    while (true) {
        if (at(head, tail, e) == t0 and at(head, tail, e - 1) == t1) {
            const k_lim = @min(max_k, e + 1);
            var k: usize = 2;
            while (k < k_lim and at(head, tail, e - k) == at(head, tail, n - 1 - k)) : (k += 1) {}
            if (k >= min_k and k > best_k) {
                best_k = k;
                best_e = e;
                if (best_k == max_k) break;
            }
        }
        if (e == lo) break;
        e -= 1;
    }
    const hit_e = best_e orelse return .{ .kind = .novel };
    const copy_tok = at(head, tail, hit_e + 1);
    if (copy_tok >= vocab) return .{ .kind = .novel };
    if (isAssistantOrigin(head, tail, hit_e, prompt_len, assistant_spans, roles)) {
        return .{ .kind = .self, .hit_e = hit_e, .match_k = best_k };
    }
    return .{ .kind = .xscribe, .copy_tok = copy_tok, .hit_e = hit_e, .match_k = best_k };
}

fn isRole(roles: RoleTokens, tok: u32) bool {
    return tok == roles.model or tok == roles.user or tok == roles.system or tok == roles.tool;
}

fn opensBlock(roles: RoleTokens, tok: u32) bool {
    return tok == roles.thinking or tok == roles.text or tok == roles.tool_text or tok == roles.tool_error or tok == roles.tool_json;
}

/// Whether the reply (`head ++ tail` from `start`) ends in a model thinking block, as `inkling2_reply.zig` reads it.
pub fn thinkingOpen(head: []const u32, tail: []const u32, start: usize, roles: RoleTokens) bool {
    if (roles.thinking == none) return false;
    // Back to the newest role header or end of message: the earliest block marker after it is the open block.
    var first: u32 = none;
    var i = head.len + tail.len;
    while (i > start) {
        i -= 1;
        const tok = at(head, tail, i);
        if (isRole(roles, tok)) return first == roles.thinking and tok == roles.model;
        if (tok == roles.end) break;
        if (opensBlock(roles, tok)) first = tok;
    }
    if (first != roles.thinking) return false;
    // An end of message keeps the turn's role: thinking only in the model's turn (a headerless reply is not foreign).
    while (i > start) {
        i -= 1;
        const tok = at(head, tail, i);
        if (isRole(roles, tok)) return tok == roles.model;
    }
    return true;
}

/// The Inkling-2 lock for the position after `head ++ tail`, the phase read from the same tokens.
pub fn lockAt(head: []const u32, tail: []const u32, prompt_len: usize, assistant_spans: []const [2]u32, vocab: usize) Lock {
    const prov = classifySplit(head, tail, prompt_len, assistant_spans, inkling2_roles, default_min_k, vocab);
    return lockFor(prov, thinkingOpen(head, tail, prompt_len, inkling2_roles));
}

fn classify(tokens: []const u32, prompt_len: usize, assistant_spans: []const [2]u32, roles: RoleTokens, min_k: usize, vocab: usize) Provenance {
    return classifySplit(tokens, &.{}, prompt_len, assistant_spans, roles, min_k, vocab);
}

test "pgmd: TF_INK2_PGMD defaults strictly off and refuses malformed values" {
    const sys = @import("sys");
    const name = "TF_INK2_PGMD";
    const prev = if (sys.getenv(name)) |raw| try std.testing.allocator.dupeSentinel(u8, raw, 0) else null;
    defer {
        if (prev) |saved| {
            _ = sys.env.setenv(name, saved.ptr, 1);
            std.testing.allocator.free(saved);
        } else {
            _ = sys.env.unsetenv(name);
        }
    }
    _ = sys.env.unsetenv(name);
    try std.testing.expect(!try readEnabled());
    try std.testing.expect(!enabled());
    _ = sys.env.setenv(name, "0", 1);
    try std.testing.expect(!try readEnabled());
    try std.testing.expect(!enabled());
    _ = sys.env.setenv(name, "1", 1);
    try std.testing.expect(try readEnabled());
    try std.testing.expect(enabled());
    _ = sys.env.setenv(name, "bad", 1);
    try std.testing.expectError(error.InvalidEnvironment, readEnabled());
}

test "pgmd: classifies SELF (current reply, assistant span, inkling2 role, period-1), XSCRIBE, and NOVEL" {
    const t = std.testing;
    // User prompt tokens [user, 10, 11, 12, 13, 99, ...] copied in reply -> XSCRIBE with copy_tok = 99.
    const seq_xscribe = [_]u32{ 200000, 10, 11, 12, 13, 99, 77, 200010, 1, 2, 10, 11, 12, 13 };
    const p1 = classify(&seq_xscribe, 8, &.{}, inkling2_roles, 4, 250000);
    try t.expectEqual(Kind.xscribe, p1.kind);
    try t.expectEqual(@as(u32, 99), p1.copy_tok);
    try t.expectEqual(@as(?usize, 4), p1.hit_e);
    try t.expectEqual(Lock{ .lock_if_token = 99 }, lockFor(p1, true));
    try t.expectEqual(Lock{ .lock_if_token = 99 }, lockFor(p1, false));

    // Hit inside earlier assistant turn via model role token -> SELF (both phases unlocked).
    const seq_asst_role = [_]u32{ 200000, 5, 200010, 200001, 10, 11, 12, 13, 99, 200006, 200000, 6, 200010, 10, 11, 12, 13 };
    const p2 = classify(&seq_asst_role, 13, &.{}, inkling2_roles, 4, 250000);
    try t.expectEqual(Kind.self, p2.kind);
    try t.expectEqual(Lock.none, lockFor(p2, true));
    try t.expectEqual(Lock.none, lockFor(p2, false));

    // Hit inside explicit decode_spans -> SELF even without Inkling-2 role tokens.
    const seq_span = [_]u32{ 1, 2, 10, 11, 12, 13, 99, 3, 4, 10, 11, 12, 13 };
    const p3 = classify(&seq_span, 9, &.{.{ 2, 7 }}, .{}, 4, 250000);
    try t.expectEqual(Kind.self, p3.kind);

    // Hit inside current reply (>= prompt_len) -> SELF.
    const seq_reply = [_]u32{ 1, 2, 3, 4, 10, 11, 12, 13, 50, 51, 10, 11, 12, 13 };
    const p4 = classify(&seq_reply, 4, &.{}, .{}, 4, 250000);
    try t.expectEqual(Kind.self, p4.kind);
    try t.expectEqual(Lock.none, lockFor(p4, false));

    // Period-1 self-repeat -> SELF.
    const seq_p1 = [_]u32{ 1, 2, 3, 4, 77, 77, 77 };
    const p5 = classify(&seq_p1, 4, &.{}, .{}, 4, 250000);
    try t.expectEqual(Kind.self, p5.kind);

    // NOVEL: no suffix match -> unlocked in thinking, lock_any in answer phase.
    const seq_novel = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const p6 = classify(&seq_novel, 5, &.{}, .{}, 4, 250000);
    try t.expectEqual(Kind.novel, p6.kind);
    try t.expectEqual(Lock.none, lockFor(p6, true));
    try t.expectEqual(Lock.lock_any, lockFor(p6, false));

    // Split classification matches contiguous classification identically.
    const ps = classifySplit(seq_xscribe[0..11], seq_xscribe[11..], 8, &.{}, inkling2_roles, 4, 250000);
    try t.expectEqual(p1.kind, ps.kind);
    try t.expectEqual(p1.copy_tok, ps.copy_tok);
    try t.expectEqual(p1.hit_e, ps.hit_e);
}

test "pgmd: thinking follows the reply parser: the first block marker after a header or end of message" {
    const t = std.testing;
    const r = inkling2_roles;
    try t.expect(!thinkingOpen(&.{ 1, 2, 3 }, &.{}, 0, r));
    try t.expect(thinkingOpen(&.{ r.model, r.thinking, 5, 6 }, &.{}, 0, r));
    try t.expect(thinkingOpen(&.{ r.model, r.thinking }, &.{ 5, 6 }, 0, r));
    // a text marker inside an open thought is not payload and closes nothing
    try t.expect(thinkingOpen(&.{ r.model, r.thinking, 5, r.text, 6 }, &.{}, 0, r));
    try t.expect(!thinkingOpen(&.{ r.model, r.text, 5, r.thinking, 6 }, &.{}, 0, r));
    try t.expect(!thinkingOpen(&.{ r.model, r.thinking, 5 }, &.{ r.end, r.model, r.text, 7 }, 0, r));
    try t.expect(!thinkingOpen(&.{ r.model, r.thinking, 5 }, &.{r.end}, 0, r));
    // after an end of message the turn's role still decides; a non-model turn is foreign
    try t.expect(thinkingOpen(&.{ r.model, r.thinking, 5, r.end, r.thinking, 6 }, &.{}, 0, r));
    try t.expect(!thinkingOpen(&.{ r.user, r.thinking, 5 }, &.{}, 0, r));
    try t.expect(!thinkingOpen(&.{ r.user, 4, r.end, r.thinking, 5 }, &.{}, 0, r));
    try t.expect(thinkingOpen(&.{ r.thinking, 5 }, &.{}, 0, r));
    try t.expect(!thinkingOpen(&.{ r.thinking, 5 }, &.{}, 0, .{}));
    // a thought longer than the suffix scan stays open
    const long = try t.allocator.alloc(u32, max_scan + 1000);
    defer t.allocator.free(long);
    @memset(long, 5);
    long[0] = r.model;
    long[1] = r.thinking;
    try t.expect(thinkingOpen(long, &.{6}, 0, r));
    long[1] = r.text;
    try t.expect(!thinkingOpen(long, &.{6}, 0, r));
    // only the reply counts: a headerless thought after a user prompt is the model's, and novel there stays unlocked
    const prompt = [_]u32{ r.user, r.text, 64, r.end };
    try t.expect(thinkingOpen(&prompt, &.{r.thinking}, prompt.len, r));
    try t.expectEqual(Lock.none, lockAt(&prompt, &.{r.thinking}, prompt.len, &.{}, 250000));
    try t.expect(!thinkingOpen(&.{ r.model, r.thinking }, &.{5}, 2, r));
}
