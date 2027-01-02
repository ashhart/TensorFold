//! The head consumes (target hidden, following token) pairs. Lookahead overwrites only the uncommitted KV tail.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const host = @import("host.zig");
const c = host.config;
const width = @import("forward.zig").hidden_bytes;
const Engine = @import("engine.zig").Engine;
const Slot = @import("lanes.zig").Slot;

pub const max_depth = 3;

pub const Head = struct {
    held: [max_depth]u32 = undefined,
    count: u32 = 0,
    paired: ?u32 = null,

    pub fn copy(h: *const Head, out: []u32) !void {
        if (out.len > h.count) return error.TooFewDrafts;
        @memcpy(out, h.held[0..out.len]);
    }

    /// The prompt's last row is usually paired by the first draft. Plain steps and restored prefixes can lag.
    pub fn pair(h: *Head, e: *Engine, slot: *const Slot, token: u32) !void {
        if (e.depth == 0) return;
        const st = &e.cache.streams[slot.id];
        if (st.pos == 0 or st.mtp_pos > st.pos or st.pos - st.mtp_pos > 1) return error.NemochonkPosition;
        if (st.mtp_pos == st.pos and h.paired == token) return;
        try e.predict(slot.id, st.pos - 1, &.{token}, try e.uploadHidden(&slot.last), false);
        st.mtp_pos = st.pos;
        h.paired = token;
    }

    /// A target-only request on an engine with a prompt cache can also retain its reply's prefix.
    pub fn retain(h: *Head, e: *Engine, slot: *const Slot, path: []const u32) !void {
        if (path.len <= 1) return;
        var ids: [host.abi.log_rows]u32 = undefined;
        for (path[1..], 0..) |row, i| ids[i] = slot.verify.ids[row];
        const n: u32 = @intCast(path.len - 1);
        try e.predict(slot.id, slot.verify.start, ids[0..n], try selected(e, slot, path[0..n]), false);
        e.cache.streams[slot.id].mtp_pos = slot.verify.start + n;
        h.paired = null;
    }

    fn selected(e: *Engine, slot: *const Slot, path: []const u32) !u64 {
        var packed_rows: [host.abi.log_rows][width]u8 = undefined;
        for (path, 0..) |row, i| packed_rows[i] = slot.hidden[row];
        return e.uploadHidden(std.mem.sliceAsBytes(packed_rows[0..path.len]));
    }

    /// The scheduler drafts before keep for shared forwards and after keep for a lone stream.
    pub fn draft(h: *Head, e: *Engine, slot: *Slot, request: be.DraftRequest, ids: []const u32, logits: []f32) !void {
        const r = request;
        if (r.depth > e.depth or r.depth > max_depth or r.lanes != null or r.early or r.ranks or r.plan != null)
            return error.NemochonkDraftArgs;
        if (ids.len == 0 or ids.len > host.abi.log_rows or r.start > e.context()) return error.NemochonkDraftArgs;
        try Engine.tokens(ids);
        const st = &e.cache.streams[slot.id];
        const start: u32 = @intCast(r.start);
        var base = start;
        if (r.rows) |path| {
            const v = &slot.verify;
            if (start != v.start or path.len != ids.len or v.drafted or st.mtp_pos != start)
                return error.NemochonkDraftArgs;
            try v.checkPath(path);
            if (!v.pending and !v.samePath(path)) return error.InvalidPath;
        } else {
            if (start == 0 or ids.len != 1 or st.pos != start or slot.verify.pending) return error.NemochonkDraftArgs;
            base -= 1;
            if (st.mtp_pos < base or st.mtp_pos > start) return error.NemochonkPosition;
        }
        const n: u32 = @intCast(ids.len);
        const end = base + n;
        if (r.position != end + 1 or end + (r.depth -| 1) > e.context()) return error.NemochonkPosition;
        const input = if (r.rows) |path| try selected(e, slot, path) else try e.uploadHidden(&slot.last);
        try e.predict(slot.id, base, ids, input, r.depth > 0);
        const out = try e.work.mtpRef(.h_out);
        var previous = out + (n - 1) * width;
        h.count = 0;
        for (0..r.depth) |i| {
            if (i != 0) {
                try e.predict(slot.id, end + @as(u32, @intCast(i - 1)), h.held[i - 1 .. i], previous, true);
                previous = out;
            }
            const pick = lanes.gpu_full.greedy(try e.readDraft(logits));
            h.held[i] = if (e.draft_ids) |map| map[pick] else pick;
        }
        // Every later prediction was speculative. The next sync starts at end, regardless of acceptance.
        st.mtp_pos = end;
        h.paired = ids[ids.len - 1];
        h.count = r.depth;
        if (r.rows) |path| {
            slot.verify.remember(path);
            slot.verify.drafted = true;
        }
    }
};
