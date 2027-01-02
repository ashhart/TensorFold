//! The head consumes (target hidden, following token) pairs. Lookahead overwrites only the uncommitted KV tail.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const host = @import("host.zig");
const shortlist = @import("shortlist.zig");
const width = @import("forward.zig").hidden_bytes;
const Engine = @import("engine.zig").Engine;
const Slot = @import("lanes.zig").Slot;

pub const max_depth = 3;
const nodes = host.abi.log_rows - 1;
const ranks = 4;
const Candidate = struct { id: u32, parent: i32, chance: f32 };

/// Score four children against all draft logits. Ties prefer earlier parents, then lower token ids.
const Frontier = struct {
    queue: [nodes * ranks]Candidate = undefined,
    len: usize = 0,

    fn expand(f: *Frontier, logits: []const f32, map: ?*const shortlist.Ids, parent: i32, chance: f32) void {
        var top: [ranks]f32 = @splat(-std.math.inf(f32));
        var ids: [ranks]u32 = @splat(0);
        for (logits, 0..) |v, i| {
            if (!(v > top[ranks - 1])) continue;
            var at: usize = ranks - 1;
            while (at > 0 and v > top[at - 1]) : (at -= 1) {
                top[at] = top[at - 1];
                ids[at] = ids[at - 1];
            }
            top[at] = v;
            ids[at] = @intCast(i);
        }
        var mass: f32 = 0;
        for (logits) |v| mass += @exp(v - top[0]);
        for (top, ids, 0..) |v, pick, i| {
            // With no finite distribution, offer only the ordinary greedy pick for full verification.
            const p = if (std.math.isFinite(mass) and mass > 0) chance * (@exp(v - top[0]) / mass) else 0;
            if (i != 0 and p == 0) break;
            f.queue[f.len] = .{ .id = if (map) |lut| lut[pick] else pick, .parent = parent, .chance = p };
            f.len += 1;
        }
    }

    fn take(f: *Frontier) Candidate {
        var best: usize = 0;
        for (1..f.len) |i| if (f.queue[i].chance > f.queue[best].chance) {
            best = i;
        };
        const result = f.queue[best];
        f.len -= 1;
        std.mem.copyForwards(Candidate, f.queue[best..f.len], f.queue[best + 1 .. f.len + 1]);
        return result;
    }
};

pub const Head = struct {
    held: [nodes]u32 = undefined,
    parents: [nodes]i32 = undefined,
    dynamic: bool = false,
    count: u32 = 0,
    paired: ?u32 = null,

    pub fn copy(h: *const Head, out: []u32) !void {
        if (out.len > h.count) return error.TooFewDrafts;
        @memcpy(out, h.held[0..out.len]);
    }

    pub fn tree(h: *const Head, gpa: std.mem.Allocator) !?lanes.stream.Held {
        if (!h.dynamic or h.count == 0) return null;
        const tokens = try gpa.dupe(u32, h.held[0..h.count]);
        errdefer gpa.free(tokens);
        return .{ .count = h.count, .tokens = tokens, .parents = try gpa.dupe(i32, h.parents[0..h.count]) };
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

    /// Blend the next verify step with the slope across its row band to dampen isolated cost jumps.
    fn extraRowMs(e: *const Engine, rows: usize) f64 {
        const first: usize = if (rows < 4) 1 else if (rows < 8) 4 else 8;
        const last = @min(e.costs.windows, @as(usize, if (rows < 4) 4 else if (rows < 8) 8 else 16));
        const w = &e.costs.window;
        const slope = (w[last - 1].ms - w[first - 1].ms) / @as(f64, @floatFromInt(last - first));
        const next = @max(0, w[rows].ms - w[rows - 1].ms);
        return @max(0, (slope + next) * 0.5);
    }

    /// Rank by path probability. Keep the parent-closed prefix with the highest expected tokens per measured ms.
    fn grow(h: *Head, e: *Engine, slot: u32, end: u32, last: u32, limit: u32, logits: []f32) !void {
        const out = try e.work.mtpRef(.h_out);
        const root = out + last * width;
        var masks: [nodes]u32 = undefined;
        var hidden: [nodes]u64 = undefined;
        var f: Frontier = .{};
        f.expand(try e.readDraft(logits), e.draft_ids, -1, 1);
        var best: f64 = 0;
        var expected: f64 = 1; // The target always contributes its own token.
        var spent = e.costs.step_ms;
        var expanded: u32 = 0;
        h.dynamic = true;
        for (0..limit) |i| {
            if (f.len == 0) break;
            const item = f.take();
            h.held[i] = item.id;
            h.parents[i] = item.parent;
            expected += item.chance;
            const ms = e.costs.window[i + 1].ms;
            const rate = expected / (ms + spent);
            if (rate > best or i == 0) {
                best = rate;
                h.count = @intCast(i + 1);
            }
            if (i + 1 == limit) break;
            // Charge a new head call against 3/8 of parent mass on gfx1151. Scored siblings need no call.
            const child: f64 = 0.375 * @as(f64, item.chance);
            if (child <= (extraRowMs(e, i + 2) + e.costs.step_ms) * best) continue;
            const parent: ?usize = if (item.parent < 0) null else @intCast(item.parent);
            const input = if (parent) |p| hidden[p] else root;
            masks[i] = (if (parent) |p| masks[p] else 0) | (@as(u32, 1) << @intCast(expanded));
            // Reuse dead sync rows but never overwrite the root or another live parent's hidden row.
            const dst = if (expanded < last) expanded else expanded + 1;
            hidden[i] = out + dst * width;
            try e.branch(.{
                .slot = slot,
                .pos = end + expanded,
                .base_pos = end,
                .anc_mask = masks[i],
            }, item.id, input, dst);
            expanded += 1;
            spent += e.costs.step_ms;
            f.expand(try e.readDraft(logits), e.draft_ids, @intCast(i), item.chance);
        }
    }

    /// The scheduler drafts before keep for shared forwards and after keep for a lone stream.
    pub fn draft(h: *Head, e: *Engine, slot: *Slot, request: be.DraftRequest, ids: []const u32, logits: []f32, lone: bool) !void {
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
        h.count = 0;
        h.dynamic = false;
        // The next window has a pending root, up to 15 speculative rows and room to emit the bonus.
        const finish = @as(i64, @intCast(r.stream.context.items.len)) + r.stream.draftRoom();
        const room: u32 = @intCast(@max(0, finish - end - 2));
        const limit = @min(room, nodes, e.context() -| end -| 1, e.rows() -| 1);
        if (lone and e.depth == max_depth and r.depth > 0 and limit > 0 and e.costs.windows > limit) {
            try h.grow(e, slot.id, end, n - 1, limit, logits);
        } else {
            const out = try e.work.mtpRef(.h_out);
            var previous = out + (n - 1) * width;
            for (0..r.depth) |i| {
                if (i != 0) {
                    try e.predict(slot.id, end + @as(u32, @intCast(i - 1)), h.held[i - 1 .. i], previous, true);
                    previous = out;
                }
                const pick = lanes.gpu_full.greedy(try e.readDraft(logits));
                h.held[i] = if (e.draft_ids) |map| map[pick] else pick;
            }
            h.count = r.depth;
        }
        // Every later prediction was speculative. The next sync starts at end, regardless of acceptance.
        st.mtp_pos = end;
        h.paired = ids[ids.len - 1];
        if (r.rows) |path| {
            slot.verify.remember(path);
            slot.verify.drafted = true;
        }
    }
};
