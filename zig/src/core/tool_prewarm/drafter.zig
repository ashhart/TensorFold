//! Stateful multi-session tool-call boilerplate pre-warm drafter with LRU isolation and exact target verification.
const std = @import("std");
const sk = @import("schema_skeleton.zig");

pub const Error = sk.Error;

pub const DrafterConfig = struct {
    max_sessions: usize = 64,
    max_draft_k: usize = 32,
    max_stream_bytes: usize = 65_536,

    pub fn validate(self: DrafterConfig) Error!void {
        if (self.max_sessions == 0 or self.max_draft_k == 0 or self.max_stream_bytes == 0) {
            return error.InvalidConfig;
        }
    }
};

/// Result of one target-verified speculative round (emits `accepted + 1` exact target tokens).
pub const VerifyOutcome = struct {
    accepted: usize,
    mismatch_index: ?usize,
    emitted_count: usize,
};

/// Pure-integer telemetry accumulated across verified speculative rounds.
pub const VerifyStats = struct {
    rounds: u64 = 0,
    proposed_tokens: u64 = 0,
    accepted_tokens: u64 = 0,
    rejected_tokens: u64 = 0,
    bonus_tokens: u64 = 0,

    pub fn acceptanceBps(self: VerifyStats) u32 {
        if (self.proposed_tokens == 0) return 0;
        return @intCast((self.accepted_tokens * 10_000) / self.proposed_tokens);
    }
};

/// Target-exact speculative verifier: accepts matching prefix, rejects at exact mismatch `j`, zero drift.
pub fn verifyExact(
    draft: []const u32,
    target: []const u32,
    emitted_out: []u32,
    stats: ?*VerifyStats,
) Error!VerifyOutcome {
    if (target.len != draft.len + 1) return error.BufferSizeMismatch;
    if (emitted_out.len < target.len) return error.BufferSizeMismatch;

    var j: usize = 0;
    while (j < draft.len and draft[j] == target[j]) : (j += 1) {
        emitted_out[j] = draft[j];
    }
    emitted_out[j] = target[j];
    const all_accepted = (j == draft.len);

    if (stats) |st| {
        st.rounds += 1;
        st.proposed_tokens += draft.len;
        st.accepted_tokens += j;
        st.rejected_tokens += draft.len - j;
        if (all_accepted) st.bonus_tokens += 1;
    }
    return .{
        .accepted = j,
        .mismatch_index = if (all_accepted) null else j,
        .emitted_count = j + 1,
    };
}

const SessionState = struct {
    session_id: u64,
    last_touch: u64,
    committed_bytes: usize = 0,
    active_tool: ?usize = null,
    header_pos: usize = 0,
    candidate_mask: u64 = 0,
    seg_idx: usize = 0,
    byte_in_seg: usize = 0,
    in_slot: bool = false,
    slot_kind: sk.ValueKind = .string,
    string_escaped: bool = false,
    nest_depth: usize = 0,
    in_nested_string: bool = false,
    prim_pos: usize = 0,
    prim_target: u8 = 0,
    diverged: bool = false,
    completed: bool = false,

    fn reset(self: *SessionState, tool_count: usize, tick: u64) void {
        self.last_touch = tick;
        self.committed_bytes = 0;
        self.active_tool = null;
        self.header_pos = 0;
        self.candidate_mask = if (tool_count >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(tool_count)) - 1;
        self.seg_idx = 0;
        self.byte_in_seg = 0;
        self.in_slot = false;
        self.slot_kind = .string;
        self.string_escaped = false;
        self.nest_depth = 0;
        self.in_nested_string = false;
        self.prim_pos = 0;
        self.prim_target = 0;
        self.diverged = (tool_count == 0);
        self.completed = false;
        if (tool_count == 1) {
            self.active_tool = 0;
        }
    }
};

/// Multi-session speculative tool-call boilerplate drafter bound to a compiled `ToolRegistry`.
pub const ToolPrewarmDrafter = struct {
    registry: *const sk.ToolRegistry,
    cfg: DrafterConfig,
    sessions: std.ArrayList(SessionState) = .empty,
    tick: u64 = 0,
    evictions: u64 = 0,

    pub fn init(registry: *const sk.ToolRegistry, cfg: DrafterConfig) Error!ToolPrewarmDrafter {
        try cfg.validate();
        if (registry.tools.items.len > 64) return error.TooManyTools;
        return .{ .registry = registry, .cfg = cfg };
    }

    pub fn deinit(self: *ToolPrewarmDrafter, allocator: std.mem.Allocator) void {
        self.sessions.deinit(allocator);
        self.* = undefined;
    }

    pub fn sessionCount(self: *const ToolPrewarmDrafter) usize {
        return self.sessions.items.len;
    }

    pub fn hasSession(self: *const ToolPrewarmDrafter, session_id: u64) bool {
        return self.findSessionConst(session_id) != null;
    }

    fn findSession(self: *ToolPrewarmDrafter, session_id: u64) ?*SessionState {
        for (self.sessions.items) |*s| {
            if (s.session_id == session_id) return s;
        }
        return null;
    }

    fn findSessionConst(self: *const ToolPrewarmDrafter, session_id: u64) ?*const SessionState {
        for (self.sessions.items) |*s| {
            if (s.session_id == session_id) return s;
        }
        return null;
    }

    fn nextTick(self: *ToolPrewarmDrafter) u64 {
        self.tick += 1;
        return self.tick;
    }

    fn ensureSession(self: *ToolPrewarmDrafter, allocator: std.mem.Allocator, session_id: u64) Error!*SessionState {
        const n_tools = self.registry.tools.items.len;
        if (n_tools > 64) return error.TooManyTools;
        const now = self.nextTick();
        if (self.findSession(session_id)) |s| {
            s.last_touch = now;
            return s;
        }
        if (self.sessions.items.len < self.cfg.max_sessions) {
            try self.sessions.append(allocator, .{ .session_id = session_id, .last_touch = now });
            const slot = &self.sessions.items[self.sessions.items.len - 1];
            slot.reset(n_tools, now);
            return slot;
        }
        // Deterministic LRU eviction: reuse the unique minimum-tick slot in-place (zero allocation).
        var victim: usize = 0;
        for (self.sessions.items, 0..) |s, i| {
            if (s.last_touch < self.sessions.items[victim].last_touch) victim = i;
        }
        self.evictions += 1;
        const slot = &self.sessions.items[victim];
        slot.session_id = session_id;
        slot.reset(n_tools, now);
        return slot;
    }

    pub fn resetSession(self: *ToolPrewarmDrafter, allocator: std.mem.Allocator, session_id: u64) Error!void {
        const s = try self.ensureSession(allocator, session_id);
        s.reset(self.registry.tools.items.len, s.last_touch);
    }

    pub fn removeSession(self: *ToolPrewarmDrafter, session_id: u64) bool {
        for (self.sessions.items, 0..) |s, i| {
            if (s.session_id == session_id) {
                _ = self.sessions.swapRemove(i);
                return true;
            }
        }
        return false;
    }

    fn enterSegment(self: *const ToolPrewarmDrafter, s: *SessionState, idx: usize) void {
        const tool = &self.registry.tools.items[s.active_tool.?];
        if (idx >= tool.segments.len) {
            s.completed = true;
            s.in_slot = false;
            return;
        }
        s.seg_idx = idx;
        s.byte_in_seg = 0;
        const seg = tool.segments[idx];
        if (seg.tag == .value_slot) {
            s.in_slot = true;
            s.slot_kind = seg.slot_kind;
            s.string_escaped = false;
            s.nest_depth = if (seg.slot_kind == .array or seg.slot_kind == .object) 1 else 0;
            s.in_nested_string = false;
            s.prim_pos = 0;
            s.prim_target = 0;
        } else {
            s.in_slot = false;
        }
    }

    fn advanceBoilerplateByte(self: *const ToolPrewarmDrafter, s: *SessionState, byte: u8) void {
        const tool = &self.registry.tools.items[s.active_tool.?];
        if (s.seg_idx >= tool.segments.len) {
            s.diverged = true;
            return;
        }
        const span = tool.segmentBytes(s.seg_idx);
        if (s.byte_in_seg >= span.len or span[s.byte_in_seg] != byte) {
            s.diverged = true;
            return;
        }
        s.byte_in_seg += 1;
        if (s.byte_in_seg == span.len) {
            self.enterSegment(s, s.seg_idx + 1);
        }
    }

    fn advanceSlotByte(self: *const ToolPrewarmDrafter, s: *SessionState, byte: u8) void {
        switch (s.slot_kind) {
            .string => {
                if (s.string_escaped) {
                    s.string_escaped = false;
                } else if (byte == '\\') {
                    s.string_escaped = true;
                } else if (byte == '"') {
                    self.enterSegment(s, s.seg_idx + 1);
                }
            },
            .array, .object => {
                if (s.in_nested_string) {
                    if (s.string_escaped) {
                        s.string_escaped = false;
                    } else if (byte == '\\') {
                        s.string_escaped = true;
                    } else if (byte == '"') {
                        s.in_nested_string = false;
                    }
                    return;
                }
                const open_ch: u8 = if (s.slot_kind == .array) '[' else '{';
                const close_ch: u8 = if (s.slot_kind == .array) ']' else '}';
                if (byte == '"') {
                    s.in_nested_string = true;
                    s.string_escaped = false;
                } else if (byte == open_ch) {
                    s.nest_depth += 1;
                } else if (byte == close_ch) {
                    s.nest_depth -= 1;
                    if (s.nest_depth == 0) self.enterSegment(s, s.seg_idx + 1);
                }
            },
            .integer => {
                const is_digit = byte >= '0' and byte <= '9';
                const ok_num = is_digit or (s.prim_pos == 0 and byte == '-');
                if (ok_num) {
                    if (is_digit) s.prim_target = 1;
                    s.prim_pos += 1;
                } else if (s.prim_target != 0) {
                    // Numeric value ended on delimiter: transition and consume delimiter in next boilerplate.
                    self.enterSegment(s, s.seg_idx + 1);
                    if (!s.completed and !s.in_slot) self.advanceBoilerplateByte(s, byte);
                } else {
                    s.diverged = true;
                }
            },
            .number => {
                const is_digit = byte >= '0' and byte <= '9';
                const ok_num = is_digit or byte == '-' or byte == '+' or
                    byte == '.' or byte == 'e' or byte == 'E';
                if (ok_num) {
                    if (is_digit) s.prim_target = 1;
                    s.prim_pos += 1;
                } else if (s.prim_target != 0) {
                    self.enterSegment(s, s.seg_idx + 1);
                    if (!s.completed and !s.in_slot) self.advanceBoilerplateByte(s, byte);
                } else {
                    s.diverged = true;
                }
            },
            .boolean => {
                if (s.prim_pos == 0) {
                    if (byte == 't' or byte == 'f') {
                        s.prim_target = byte;
                        s.prim_pos = 1;
                    } else {
                        s.diverged = true;
                    }
                    return;
                }
                const word: []const u8 = if (s.prim_target == 't') "true" else "false";
                if (s.prim_pos < word.len and word[s.prim_pos] == byte) {
                    s.prim_pos += 1;
                    if (s.prim_pos == word.len) self.enterSegment(s, s.seg_idx + 1);
                } else {
                    s.diverged = true;
                }
            },
            .null_val => {
                const word = "null";
                if (s.prim_pos < word.len and word[s.prim_pos] == byte) {
                    s.prim_pos += 1;
                    if (s.prim_pos == word.len) self.enterSegment(s, s.seg_idx + 1);
                } else {
                    s.diverged = true;
                }
            },
            .literal => s.diverged = true,
        }
    }

    fn advanceHeaderByte(self: *const ToolPrewarmDrafter, s: *SessionState, byte: u8) void {
        var next_mask: u64 = 0;
        var matched_count: usize = 0;
        var last_idx: usize = 0;
        for (self.registry.tools.items, 0..) |*tool, i| {
            const bit = @as(u64, 1) << @intCast(i);
            if ((s.candidate_mask & bit) == 0) continue;
            if (tool.segments.len == 0 or tool.segments[0].tag != .boilerplate) continue;
            const span = tool.segmentBytes(0);
            if (s.header_pos < span.len and span[s.header_pos] == byte) {
                next_mask |= bit;
                matched_count += 1;
                last_idx = i;
            }
        }
        if (matched_count == 0) {
            s.diverged = true;
            return;
        }
        s.candidate_mask = next_mask;
        s.header_pos += 1;
        if (matched_count == 1) {
            s.active_tool = last_idx;
            s.seg_idx = 0;
            s.byte_in_seg = s.header_pos;
            const span = self.registry.tools.items[last_idx].segmentBytes(0);
            if (s.byte_in_seg == span.len) {
                self.enterSegment(s, 1);
            }
        }
    }

    /// Commits verified stream bytes into `session_id` (enforcing `max_stream_bytes` before mutating LRU).
    pub fn commitBytes(
        self: *ToolPrewarmDrafter,
        allocator: std.mem.Allocator,
        session_id: u64,
        bytes: []const u8,
    ) Error!void {
        if (bytes.len > self.cfg.max_stream_bytes) return error.StreamLimitExceeded;
        if (self.findSessionConst(session_id)) |existing| {
            const next_len = std.math.add(usize, existing.committed_bytes, bytes.len) catch {
                return error.StreamLimitExceeded;
            };
            if (next_len > self.cfg.max_stream_bytes) return error.StreamLimitExceeded;
        }
        const s = try self.ensureSession(allocator, session_id);
        for (bytes) |byte| {
            s.committed_bytes += 1;
            if (s.diverged or s.completed) continue;
            if (s.active_tool == null) {
                self.advanceHeaderByte(s, byte);
            } else if (s.in_slot) {
                self.advanceSlotByte(s, byte);
            } else {
                self.advanceBoilerplateByte(s, byte);
            }
        }
    }

    /// Read-only speculative proposal of up to `k` unambiguous boilerplate bytes for `session_id`.
    pub fn proposeDraftBytes(self: *const ToolPrewarmDrafter, session_id: u64, k: usize, out: []u8) usize {
        const cap = @min(k, @min(self.cfg.max_draft_k, out.len));
        if (cap == 0) return 0;
        const s = self.findSessionConst(session_id) orelse return 0;
        if (s.diverged or s.completed) return 0;

        if (s.active_tool) |ti| {
            if (s.in_slot) {
                // Inside boolean or null primitive, once leading char matches, remaining literal is exact.
                if (s.slot_kind == .boolean and s.prim_pos > 0) {
                    const word: []const u8 = if (s.prim_target == 't') "true" else "false";
                    const rem = word[s.prim_pos..];
                    const n = @min(cap, rem.len);
                    @memcpy(out[0..n], rem[0..n]);
                    return n;
                }
                if (s.slot_kind == .null_val and s.prim_pos > 0) {
                    const rem = "null"[s.prim_pos..];
                    const n = @min(cap, rem.len);
                    @memcpy(out[0..n], rem[0..n]);
                    return n;
                }
                return 0;
            }
            const tool = &self.registry.tools.items[ti];
            if (s.seg_idx >= tool.segments.len or tool.segments[s.seg_idx].tag != .boilerplate) return 0;
            const rem = tool.segmentBytes(s.seg_idx)[s.byte_in_seg..];
            const n = @min(cap, rem.len);
            @memcpy(out[0..n], rem[0..n]);
            return n;
        }

        // Before disambiguation: emit the longest common prefix (LCP) across all matching candidate tools.
        var first_span: ?[]const u8 = null;
        var lcp_len: usize = cap;
        for (self.registry.tools.items, 0..) |*tool, i| {
            const bit = @as(u64, 1) << @intCast(i);
            if ((s.candidate_mask & bit) == 0) continue;
            if (tool.segments.len == 0 or tool.segments[0].tag != .boilerplate) return 0;
            const span = tool.segmentBytes(0);
            if (s.header_pos >= span.len) return 0;
            const rem = span[s.header_pos..];
            if (first_span) |ref| {
                const bound = @min(lcp_len, rem.len);
                var m: usize = 0;
                while (m < bound and ref[m] == rem[m]) : (m += 1) {}
                lcp_len = m;
                if (lcp_len == 0) return 0;
            } else {
                first_span = rem;
                lcp_len = @min(lcp_len, rem.len);
            }
        }
        const ref = first_span orelse return 0;
        @memcpy(out[0..lcp_len], ref[0..lcp_len]);
        return lcp_len;
    }

    /// Read-only speculative proposal of up to `k` candidate boilerplate token IDs (byte-level or pre-encoded).
    pub fn proposeDraftTokens(self: *const ToolPrewarmDrafter, session_id: u64, k: usize, out: []u32) usize {
        const cap = @min(k, @min(self.cfg.max_draft_k, out.len));
        if (cap == 0) return 0;
        const s = self.findSessionConst(session_id) orelse return 0;
        if (s.diverged or s.completed) return 0;

        // At segment boundary of a locked tool, emit pre-compiled token IDs directly if available.
        if (s.active_tool) |ti| {
            if (!s.in_slot and s.byte_in_seg == 0) {
                const tool = &self.registry.tools.items[ti];
                if (s.seg_idx < tool.segments.len and tool.segments[s.seg_idx].tag == .boilerplate) {
                    const toks = tool.segmentTokens(s.seg_idx);
                    if (toks.len > 0) {
                        const n = @min(cap, toks.len);
                        @memcpy(out[0..n], toks[0..n]);
                        return n;
                    }
                }
            }
        }
        for (self.registry.tools.items) |tool| {
            if (!tool.is_byte_level) return 0;
        }
        var byte_buf: [256]u8 = undefined;
        const n = self.proposeDraftBytes(session_id, @min(cap, byte_buf.len), &byte_buf);
        for (0..n) |i| out[i] = byte_buf[i];
        return n;
    }

    pub fn isDiverged(self: *const ToolPrewarmDrafter, session_id: u64) bool {
        const s = self.findSessionConst(session_id) orelse return false;
        return s.diverged;
    }

    pub fn isCompleted(self: *const ToolPrewarmDrafter, session_id: u64) bool {
        const s = self.findSessionConst(session_id) orelse return false;
        return s.completed;
    }
};
