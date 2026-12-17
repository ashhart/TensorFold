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

/// Bit encoding for optional device-side sampling rule flags (0 = PGMD off / bit-exact baseline).
pub const pad_lock_any: u32 = 0x8000_0000;
pub const pad_lock_tok_flag: u32 = 0x4000_0000;
pub const pad_tok_mask: u32 = 0x00FF_FFFF;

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
};

/// Native Inkling-2-Mini chat role marker token IDs used when `decode_spans` is empty.
pub const inkling2_roles: RoleTokens = .{
    .user = 200000,
    .model = 200001,
    .system = 200002,
    .tool = 200003,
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

pub fn encodePad(lock: Lock) u32 {
    return switch (lock) {
        .none => 0,
        .lock_any => pad_lock_any,
        .lock_if_token => |tok| if (tok <= pad_tok_mask) (pad_lock_tok_flag | tok) else 0,
    };
}

pub fn decodePad(pad: u32) Lock {
    if (pad == 0) return .none;
    if ((pad & pad_lock_any) != 0) return .lock_any;
    if ((pad & pad_lock_tok_flag) != 0) return .{ .lock_if_token = pad & pad_tok_mask };
    return .none;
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

pub fn classify(
    tokens: []const u32,
    prompt_len: usize,
    assistant_spans: []const [2]u32,
    roles: RoleTokens,
    min_k_in: usize,
    vocab: usize,
) Provenance {
    return classifySplit(tokens, &.{}, prompt_len, assistant_spans, roles, min_k_in, vocab);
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

    // Rule pad encode/decode round-trip.
    try t.expectEqual(@as(u32, 0), encodePad(.none));
    try t.expectEqual(Lock.none, decodePad(0));
    try t.expectEqual(Lock.lock_any, decodePad(encodePad(.lock_any)));
    try t.expectEqual(Lock{ .lock_if_token = 123456 }, decodePad(encodePad(.{ .lock_if_token = 123456 })));
}
