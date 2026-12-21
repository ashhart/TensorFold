//! Muse-Glimmer-1.5-30B CUDA `lanes.backend.Backend` adapter (W4A16 MMA, DFlash-2, GPU Top-K, host KV cache).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const fwd = @import("cuda_forward.zig");
const snap = @import("cuda_snapshot.zig");
const topk_mod = @import("cuda_topk.zig");
const tree_mod = @import("cuda_tree.zig");
const vis_mod = @import("cuda_vision.zig");
const prefill_mod = @import("cuda_prefill.zig");

const be = lanes.backend;
const Stream = lanes.Stream;

pub const max_window: usize = 128;
pub const max_draft_held: usize = 16;
pub const prompt_rows: usize = 1024;
pub const round_rows: usize = 128;
pub const max_streams_cap: usize = 64;
const handle_ring: usize = 2048;
const snap_stage_bytes: usize = 16 << 20;

const Lane = struct {
    slot: usize,
    len: u64 = 0,
    base: u64 = 0,
    fill: ?usize = null,
    rows: std.ArrayList(u32) = .empty,
    held: [max_draft_held]u32 = @splat(0),
    held_parents: [max_draft_held]i32 = @splat(-1),
    held_count: usize = 0,
    held_is_tree: bool = false,
    last_was_tree: bool = false,
    last_row_off: u32 = 0,
    last_wrote_taps: bool = false,
    kept_applied: bool = true,
    last_logits: u64,
    last_pick: fwd.Pick = .{ .token = 0, .nonfinite = false },
    has_last_logits: bool = false,
    vis: vis_mod.SlotVision = .{},
};

pub const MuseGlimmer = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    engine: *fwd.Engine,
    vision: ?*vis_mod.Vision = null,
    lanes_map: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    free_slots: []bool,
    slot_logits: []cuda.DeviceBuffer,
    slot_snap_id: []u64,
    slot_snap_at: []u32,
    next_snap_id: u64 = 1,
    snap_stage: ?cuda.HostBuffer = null,
    topk: ?topk_mod.TopkSampler = null,
    host_logits: []f32,
    drawn: [handle_ring]u32 = @splat(0),
    next_handle: u64 = 0,

    pub fn openBytes(vocab: usize, streams: usize) u64 {
        return @as(u64, streams) * @as(u64, vocab) * @sizeOf(f32);
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, engine: *fwd.Engine) !MuseGlimmer {
        const streams = engine.kv.streams;
        const vocab = engine.w.config.vocab;
        const free_slots = try gpa.alloc(bool, streams);
        errdefer gpa.free(free_slots);
        @memset(free_slots, true);
        const slot_snap_id = try gpa.alloc(u64, streams);
        errdefer gpa.free(slot_snap_id);
        @memset(slot_snap_id, 0);
        const slot_snap_at = try gpa.alloc(u32, streams);
        errdefer gpa.free(slot_snap_at);
        @memset(slot_snap_at, 0);
        const slot_logits = try gpa.alloc(cuda.DeviceBuffer, streams);
        errdefer gpa.free(slot_logits);
        var built: usize = 0;
        errdefer for (slot_logits[0..built]) |*b| b.free();
        for (slot_logits) |*b| {
            b.* = try cuda.DeviceBuffer.alloc(d, vocab * @sizeOf(f32));
            built += 1;
        }
        const host_logits = try gpa.alloc(f32, vocab);
        errdefer gpa.free(host_logits);
        var topk: ?topk_mod.TopkSampler = if (engine.q4_ops != null) topk_mod.TopkSampler.init(gpa, d, engine.ops, @min(max_window, engine.max_logit_rows), vocab) catch null else null;
        errdefer if (topk) |*t| t.deinit();
        const snap_stage = if (engine.q4_ops != null) cuda.HostBuffer.alloc(d, snap_stage_bytes) catch null else null;
        return .{ .gpa = gpa, .d = d, .engine = engine, .free_slots = free_slots, .slot_logits = slot_logits, .slot_snap_id = slot_snap_id, .slot_snap_at = slot_snap_at, .snap_stage = snap_stage, .topk = topk, .host_logits = host_logits };
    }

    pub fn deinit(x: *MuseGlimmer) void {
        var it = x.lanes_map.valueIterator();
        while (it.next()) |l| {
            l.vis.deinit(x.gpa);
            l.rows.deinit(x.gpa);
        }
        x.lanes_map.deinit(x.gpa);
        if (x.snap_stage) |*b| b.free();
        if (x.topk) |*t| t.deinit();
        for (x.slot_logits) |*b| b.free();
        x.gpa.free(x.slot_logits);
        x.gpa.free(x.slot_snap_at);
        x.gpa.free(x.slot_snap_id);
        x.gpa.free(x.free_slots);
        x.gpa.free(x.host_logits);
        x.* = undefined;
    }

    pub fn backend(x: *MuseGlimmer) be.Backend {
        return .{
            .ptr = x,
            .vtable = &vtable,
            .chunk_invariant = true,
            .keep_full_lone = x.engine.drafter != null,
        };
    }

    pub fn windowCap(x: *const MuseGlimmer) usize {
        if (x.engine.w.exl3 != null and x.engine.drafter != null) return @min(max_draft_held, x.engine.max_logit_rows);
        return @min(max_window, x.engine.max_logit_rows);
    }

    pub fn facts(x: *const MuseGlimmer) lanes.Model {
        const win_cap = x.windowCap();
        const batch_cap = @min(round_rows, x.engine.max_logit_rows);
        const streams_cap = @min(x.engine.kv.streams, max_streams_cap);
        const first_copy: u32 = @intCast(@min(@as(usize, 64), win_cap));
        var m: lanes.Model = .{
            .copy_drafts = true,
            .root_copies = true,
            .context_copies = false,
            .copy_match = 6,
            .first_copy_rows = first_copy,
            .shared_copy_ramp = true,
            .shared_trees = false,
            .exact_width = @intCast(win_cap),
            .gpu_tokens = false,
            .hidden_rows = true,
            .batch_rows = @intCast(batch_cap),
            .max_streams = @intCast(streams_cap),
        };
        if (x.engine.drafter) |dr| {
            const B = dr.c.block_size;
            m.mtp = true;
            m.speculate = true;
            m.speculate_early = false;
            m.plain_guard = false;
            m.copy_first = true;
            m.draft_streams = true;
            m.drafts = B - 1;
            m.mtp_step_ms = 0.02;
            m.window_costs = if (win_cap > B) &tree_mod.df_window_costs else tree_mod.df_window_costs[0..@min(B, win_cap)];
            m.draft_prior = tree_mod.df_prior[0..@min(B - 1, tree_mod.df_prior.len)];
        }
        return m;
    }
    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .prefill_step = prefillStep,
        .cancel_prefill = cancelPrefill,
        .first = first,
        .first_masked = firstMasked,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .tree = treeFn,
        .held = heldFn,
        .release = release,
        .reports_fill = true,
    };

    fn self(ptr: *anyopaque) *MuseGlimmer {
        return @ptrCast(@alignCast(ptr));
    }

    fn invalidateSlot(x: *MuseGlimmer, slot: usize) void {
        x.slot_snap_id[slot] = 0;
        x.slot_snap_at[slot] = 0;
    }

    fn takeSlot(x: *MuseGlimmer) !usize {
        for (x.free_slots, 0..) |*avail, i| if (avail.*) {
            avail.* = false;
            return i;
        };
        return error.NoFreeSlot;
    }

    fn openLane(x: *MuseGlimmer, s: *Stream) !*Lane {
        const p = s.prompt();
        if (p.len == 0) return error.EmptyPrompt;
        if (s.images.len > 0 and x.vision == null) return error.VisionNotEnabled;
        const total_need = std.math.add(u64, @intCast(p.len), @intCast(s.max_new)) catch return error.PastContext;
        const with_win = std.math.add(u64, total_need, x.windowCap()) catch return error.PastContext;
        if (with_win > @as(u64, x.engine.kv.plan.context)) return error.PastContext;
        const gop = try x.lanes_map.getOrPut(x.gpa, s);
        const created = !gop.found_existing;
        if (created) {
            const slot = x.takeSlot() catch |err| {
                x.lanes_map.removeByPtr(gop.key_ptr);
                return err;
            };
            gop.value_ptr.* = .{ .slot = slot, .last_logits = x.slot_logits[slot].ptr };
        }
        const l = gop.value_ptr;
        errdefer if (created) x.dropLane(s) else l.vis.deinit(x.gpa);
        l.vis.deinit(x.gpa);
        l.fill = 0;
        l.len = 0;
        l.held_count = 0;
        l.has_last_logits = false;
        s.cached = 0;
        const stage = if (x.snap_stage) |b| b.slice(u8) else null;
        if (s.reuse.saved) |saved| {
            const k: *const snap.Snap = @ptrCast(@alignCast(saved));
            const exact_end = (k.at == p.len);
            const can_resume = k.at == s.reuse.at and k.at > 0 and k.at <= p.len and
                (x.engine.drafter == null or k.has_drafter) and (!exact_end or k.last_logits != null);
            if (can_resume) {
                const resident = (k.id != 0 and x.slot_snap_id[l.slot] == k.id and x.slot_snap_at[l.slot] == k.at);
                const ok = if (resident) blk: {
                    if (exact_end) snap.restoreLogitsOnly(x.d, x.engine.s, k, l.last_logits, stage) catch break :blk false;
                    break :blk true;
                } else blk: {
                    x.invalidateSlot(l.slot);
                    const dst_logits: u64 = if (exact_end) l.last_logits else 0;
                    snap.restore(x.engine.kv, x.engine.drafter, x.engine.s, l.slot, k, dst_logits, stage) catch break :blk false;
                    x.slot_snap_id[l.slot] = k.id;
                    x.slot_snap_at[l.slot] = k.at;
                    break :blk true;
                };
                if (ok) {
                    l.len = k.at;
                    l.fill = if (exact_end) null else k.at;
                    l.last_pick = k.last_pick;
                    l.has_last_logits = exact_end;
                    s.cached = k.at;
                } else {
                    s.reuse_failed = true;
                }
            } else {
                x.invalidateSlot(l.slot);
                s.reuse_failed = true;
            }
        } else {
            x.invalidateSlot(l.slot);
        }
        s.fill_at.store(@intCast(s.cached), .monotonic);
        if (s.images.len > 0) {
            try l.vis.encodeForStream(x.gpa, x.vision.?, x.engine.s, x.engine.lin, s.images, p.len, @intCast(s.cached));
        }
        return l;
    }

    fn runChunk(x: *MuseGlimmer, s: *Stream, l: *Lane, cap: u32) !bool {
        const p = s.prompt();
        const at = l.fill orelse return true;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(@intCast(at));
            return error.Cancelled;
        }
        const max_rows = if (x.engine.drafter) |dr| @min(x.engine.max_batch_rows, dr.max_ctx_rows) else x.engine.max_batch_rows;
        const limit = if (cap > 0) @min(@as(usize, cap), max_rows) else max_rows;
        var end = @min(p.len, at + limit);
        for (s.chunks) |cut| if (cut > at and cut < end) {
            end = cut;
        };
        for (s.reuse.marks) |mk| if (mk > at and mk < end) {
            end = mk;
        };
        const done = end == p.len;
        x.invalidateSlot(l.slot);
        x.engine.prompt_pass = true;
        defer x.engine.prompt_pass = false;
        x.engine.active_vis = l.vis.override();
        defer x.engine.active_vis = null;
        try prefill_mod.runChunk(x.engine, l.slot, @intCast(at), p[at..end], .{
            .total_len = @intCast(p.len),
            .done = done,
            // The same hook also saves interrupted prefixes between arbitrary chunks.
            .snapshots = s.reuse.hook != null,
            .final_output_needed = s.promptOnly(),
        });
        if (done) {
            const bytes = x.engine.w.config.vocab * @sizeOf(f32);
            try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(l.last_logits, x.engine.sc.logits, bytes, x.engine.s.handle), "cuMemcpyDtoDAsync");
            var pick: [1]fwd.Pick = undefined;
            try x.engine.readPicks(&pick);
            l.vis.deinit(x.gpa);
            l.last_pick = pick[0];
            l.len = @intCast(p.len);
            l.fill = null;
            l.has_last_logits = true;
        } else {
            l.fill = end;
        }
        s.fill_at.store(@intCast(end), .monotonic);
        if (s.reuse.hook) |hk| if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) {
            hk.at(hk.ptr, s, @intCast(end));
        };
        return done;
    }

    fn cancelPrefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const l = self(ptr).lanes_map.getPtr(s) orelse return;
        if (l.fill) |at| s.keepInterruptedPrefill(@intCast(at));
    }

    pub fn saveState(x: *MuseGlimmer, owner: ?*anyopaque, at: u32) !*snap.Snap {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if ((l.fill orelse l.len) != at) return error.NotAtMark;
        const stage = if (x.snap_stage) |b| b.slice(u8) else null;
        const k = try snap.save(x.gpa, x.engine.kv, x.engine.drafter, x.engine.s, l.slot, at, l.last_logits, l.last_pick, l.has_last_logits and l.fill == null, stage);
        k.id = x.next_snap_id;
        x.next_snap_id += 1;
        x.slot_snap_id[l.slot] = k.id;
        x.slot_snap_at[l.slot] = at;
        return k;
    }

    pub fn restoreState(x: *MuseGlimmer, owner: ?*anyopaque, k: *const snap.Snap) !void {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        const resident = (k.id != 0 and x.slot_snap_id[l.slot] == k.id and x.slot_snap_at[l.slot] == k.at);
        const stage = if (x.snap_stage) |b| b.slice(u8) else null;
        if (resident) {
            if (k.last_logits != null) try snap.restoreLogitsOnly(x.d, x.engine.s, k, l.last_logits, stage);
        } else {
            x.invalidateSlot(l.slot);
            try snap.restore(x.engine.kv, x.engine.drafter, x.engine.s, l.slot, k, if (k.last_logits != null) l.last_logits else 0, stage);
            x.slot_snap_id[l.slot] = k.id;
            x.slot_snap_at[l.slot] = k.at;
        }
        l.len = k.at;
        l.fill = k.at;
        l.last_pick = k.last_pick;
        l.has_last_logits = k.last_logits != null;
    }

    pub fn dropState(x: *MuseGlimmer, k: *snap.Snap) void {
        k.deinit(x.gpa);
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.openLane(s);
        errdefer x.dropLane(s);
        while (!try x.runChunk(s, l, 0)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes_map.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes_map.getPtr(s).? else try x.openLane(s);
        errdefer x.dropLane(s);
        return x.runChunk(s, l, max_rows);
    }

    fn drawToken(x: *MuseGlimmer, s: *const Stream, logits_ptr: u64, pick: fwd.Pick, position: u64, mask: []const u32) !u32 {
        if (pick.nonfinite) return error.NonFiniteLogits;
        if (mask.len == 0) {
            const smp = s.sampling orelse return pick.token;
            if (smp.temperature <= 0.0) return pick.token;
            if (x.topk) |*tk| if (tk.canUse(smp, 1)) {
                try tk.launch(x.engine.s, logits_ptr, 1, smp);
                var out_tok: [1]u32 = undefined;
                try tk.finishBatch(x.engine.s, smp, 1, &.{pick}, &.{position}, &out_tok, true);
                return out_tok[0];
            };
        }
        try x.engine.s.synchronize();
        try cuda.memory.download(x.d, logits_ptr, std.mem.sliceAsBytes(x.host_logits));
        if (mask.len > 0) {
            for (x.host_logits, 0..) |*v, i| if (!lanes.grammar.allows(mask, i)) {
                v.* = -std.math.inf(f32);
            };
        }
        if (s.sampling) |smp| if (smp.temperature > 0.0) return lanes.gpu_full.draw(x.gpa, x.host_logits, smp, @intCast(position - 1), null);
        var best: f32 = -std.math.inf(f32);
        var id: u32 = 0;
        for (x.host_logits, 0..) |v, i| if (v > best) {
            best = v;
            id = @intCast(i);
        };
        return id;
    }

    fn storeHandle(x: *MuseGlimmer, tok: u32) u64 {
        const h = x.next_handle;
        x.next_handle += 1;
        x.drawn[@intCast(h % handle_ring)] = tok;
        return h;
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        return firstMasked(ptr, s, position, &.{});
    }

    fn firstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const tok = try x.drawToken(s, l.last_logits, l.last_pick, position, mask);
        return x.storeHandle(tok);
    }

    fn feedValue(x: *MuseGlimmer, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| read(x, h),
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        const tok_in = try x.feedValue(feed);
        if (position != l.len + 1) return error.PositionMismatch;
        x.invalidateSlot(l.slot);
        const pick = try x.engine.decodeStep(l.slot, l.len, tok_in);
        if (x.engine.drafter) |dr| try dr.encodeContextUpdate(x.engine.s, @intCast(l.slot), 1, x.engine.sc.positions);
        l.len += 1;
        l.has_last_logits = false;
        return x.storeHandle(try x.drawToken(s, x.engine.sc.logits, pick, position, &.{}));
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next_handle or x.next_handle - h > handle_ring) return error.NoSuchToken;
        return x.drawn[@intCast(h % handle_ring)];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        const chains = try x.gpa.alloc(fwd.Chain, windows.len);
        defer x.gpa.free(chains);
        var total: usize = 0;
        if (windows.len != out.len) return error.BadWindow;
        const is_tree = (windows.len == 1 and windows[0].parents != null);
        for (windows, chains, out) |w, *c, o| {
            if (w.held != 0 and x.engine.drafter == null) return error.NoHeldDrafts;
            if (w.parents != null and !is_tree) return error.ChainsOnly;
            const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.held > l.held_count) return error.BadWindow;
            if (w.rows() > x.windowCap()) return error.WindowTooWide;
            x.invalidateSlot(l.slot);
            l.base = l.len;
            l.has_last_logits = false;
            l.last_was_tree = is_tree;
            l.last_row_off = @intCast(total);
            l.kept_applied = false;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            if (w.held > 0) try l.rows.appendSlice(x.gpa, l.held[0..w.held]);
            if (w.tokens.len > 0) try l.rows.appendSlice(x.gpa, w.tokens);
            const n = l.rows.items.len;
            if (w.positions.len != n or o.sampled.len < n or o.drafts.len < n - 1) return error.BadWindow;
            if (!is_tree) {
                for (w.positions, 0..) |pos, r| if (pos != l.base + @as(u64, r) + 1) return error.PositionMismatch;
            }
            c.* = .{ .slot = l.slot, .p0 = l.base, .tokens = l.rows.items };
            total += n;
        }
        if (total > round_rows) return error.RoundTooWide;
        if (is_tree) {
            try x.engine.forwardTree(chains[0].slot, chains[0].p0, chains[0].tokens, windows[0].parents.?);
        } else {
            try x.engine.forwardChains(chains, 0, total);
        }

        var prelaunched_w0 = false;
        if (windows.len == 1 and windows[0].masks.len == 0) {
            if (x.topk) |*tk| if (windows[0].stream.sampling) |smp| if (tk.canUse(smp, total)) {
                try tk.launch(x.engine.s, x.engine.sc.logits, total, smp);
                prelaunched_w0 = true;
            };
        }

        var picks: [round_rows]fwd.Pick = undefined;
        try x.engine.readPicks(picks[0..total]);
        const wrote_taps = x.engine.drafter != null and total <= x.engine.drafter.?.max_ctx_rows;
        const vocab = x.engine.w.config.vocab;
        const row_bytes: u64 = @as(u64, vocab) * @sizeOf(f32);
        const mask_words: usize = (vocab + 31) / 32;
        var at: usize = 0;
        for (windows, out, 0..) |w, o, wi| {
            const l = x.lanes_map.getPtr(w.stream).?;
            l.last_wrote_taps = wrote_taps;
            const n = l.rows.items.len;
            const win_logits = x.engine.sc.logits + @as(u64, at) * row_bytes;
            if (w.masks.len == 0) if (x.topk) |*tk| if (w.stream.sampling) |smp| if (tk.canUse(smp, n)) {
                const pre = prelaunched_w0 and wi == 0;
                if (!pre) try tk.launch(x.engine.s, win_logits, n, smp);
                try tk.finishBatch(x.engine.s, smp, n, picks[at..][0..n], w.positions, o.sampled[0..n], !pre);
                @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
                l.len = l.base + @as(u64, n);
                at += n;
                continue;
            };
            for (0..n) |r| {
                const lp = win_logits + @as(u64, r) * row_bytes;
                const mask = if (w.masks.len >= (r + 1) * mask_words) w.masks[r * mask_words ..][0..mask_words] else &.{};
                o.sampled[r] = try x.drawToken(w.stream, lp, picks[at + r], w.positions[r], mask);
            }
            @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + @as(u64, n);
            at += n;
        }
    }

    fn applyKept(x: *MuseGlimmer, l: *Lane, path: []const u32) !void {
        if (l.kept_applied) return;
        if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
        if (l.last_was_tree) {
            try x.engine.compactTreePath(l.slot, l.base, l.rows.items.len, path);
        } else {
            for (path, 0..) |r, i| if (r != i) return error.ChainsOnly;
        }
        l.len = l.base + @as(u64, path.len);
        if (x.engine.drafter) |dr| if (l.last_wrote_taps) {
            const off: u32 = if (l.last_was_tree) 0 else l.last_row_off;
            try dr.encodeContextUpdateAt(x.engine.s, @intCast(l.slot), off, @intCast(path.len), x.engine.sc.positions);
        };
        l.kept_applied = true;
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
            try x.applyKept(l, path);
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        const dr = x.engine.drafter orelse {
            for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
            return;
        };
        const max_d: usize = dr.c.block_size - 1;
        for (requests) |req| {
            if (req.lanes != null) return error.ChainsOnly;
            const l = x.lanes_map.getPtr(req.stream) orelse return error.UnknownStream;
            l.held_count = 0;
            if (req.rows) |rows| try x.applyKept(l, rows);
            if (req.depth == 0) continue;
            const d: usize = @min(@as(usize, req.depth), max_d);
            const anchor_tok: u32 = if (req.follow.len > 0)
                req.follow[req.follow.len - 1]
            else switch (req.first orelse return error.NoSuchToken) {
                .value => |id| id,
                .handle => |h| try read(ptr, h),
            };
            x.invalidateSlot(l.slot);
            l.held_is_tree = false;
            const pos0: u64 = req.position - 1;
            if (x.lanes_map.count() == 1 and requests.len == 1 and x.engine.tree_ops != null and (x.engine.w.q4 != null or x.engine.w.exl3 != null)) {
                const pr = tree_mod.makeParams(pos0, req.stream.sampling, d);
                try dr.runDraftTree(x.engine.s, x.engine.w, @intCast(l.slot), anchor_tok, pos0, pr, x.engine.use_graphs);
                const got = try dr.readDraftTree(x.engine.s, l.held[0..d], l.held_parents[0..d]);
                l.held_count = got;
                l.held_is_tree = got > 0 and !tree_mod.isChainDraftParents(l.held_parents[0..got]);
            } else {
                try dr.runDraft(x.engine.s, x.engine.w, @intCast(l.slot), anchor_tok, pos0, 0, 0, x.engine.use_graphs);
                try dr.readDrafts(x.engine.s, l.held[0..d]);
                l.held_count = d;
            }
        }
    }

    fn treeFn(ptr: *anyopaque, s: *Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const l = self(ptr).lanes_map.getPtr(s) orelse return null;
        return tree_mod.dupeHeldTree(gpa, l.held_is_tree, l.held[0..l.held_count], l.held_parents[0..l.held_count]);
    }
    fn heldFn(ptr: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        const x = self(ptr);
        if (out.len == 0) return;
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if (out.len > l.held_count) return error.NoHeldDrafts;
        @memcpy(out, l.held[0..out.len]);
    }

    fn dropLane(x: *MuseGlimmer, s: *const Stream) void {
        if (x.lanes_map.fetchRemove(s)) |entry| {
            var l = entry.value;
            x.free_slots[l.slot] = true;
            l.vis.deinit(x.gpa);
            l.rows.deinit(x.gpa);
        }
    }
    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }
};
