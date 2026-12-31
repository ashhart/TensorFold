//! Prefill chunking, sampling draw, and speculative window helpers for NemoChonk Metal backend.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const State = @import("state.zig").State;
const round = @import("round.zig");
const forward = @import("forward.zig");
const layer = @import("layer.zig");
const kernels = @import("kernels.zig");
const backend = @import("backend.zig");
const vision = @import("vision.zig");
const draw32 = @import("draw32.zig");
const idle = @import("idle_prefix.zig");
const snapshot = @import("snapshot.zig");

const Metal = backend.Metal;
const Slot = backend.Slot;
const gpu_rows = backend.gpu_rows;

pub fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
    while (!try step(ptr, s, 0)) {}
}

pub fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
    const m = Metal.fromPtr(ptr);
    const slot = m.find(s) catch try m.acquire(s);
    const pos = m.state.streams[slot].pos;
    if (s.isCancelled()) {
        s.keepInterruptedPrefill(pos);
        return error.Cancelled;
    }
    if (s.yields()) {
        s.keepInterruptedPrefill(pos);
        return error.Yielded;
    }
    if (pos == s.prompt_len) {
        remember(m, slot, s);
        return true;
    }
    const base_cap = backend.prefillRowsEx(&m.graph.c, m.graph.model.has_exl3);
    // Keep EXL3 background warm-turn passes <=256 rows so arriving foreground requests yield quickly.
    const chunk_cap = if (m.graph.model.has_fitq2) @min(base_cap, @as(u32, 2048)) else if (m.graph.model.has_exl3 and s.yield_check != null) @min(base_cap, @as(u32, 256)) else base_cap;
    var end = @min(s.prompt_len, pos + @min(chunk_cap, if (max_rows == 0) chunk_cap else max_rows));
    for (s.chunks) |cut| if (cut > pos) {
        end = @min(end, cut);
        break;
    };
    for (s.reuse.marks) |cut| if (cut > pos) {
        end = @min(end, cut);
        break;
    };
    const rows: u32 = @intCast(end - pos);
    const is_final = (end == s.prompt_len);
    const prompt = s.prompt();
    for (prompt[pos..end]) |id| if (id >= m.graph.c.vocab) return error.NemochonkTokenOutOfRange;

    if (s.images.len > 0 and !m.slots[slot].vis.encoded) {
        const vw = &(m.graph.model.vision orelse return error.NemochonkTextOnly);
        const vs = &(m.vis_scratch orelse return error.NemochonkTextOnly);
        const vemb = m.slots[slot].vis.emb orelse return error.NemochonkTextOnly;
        try m.finishPendingDraft();
        try vision.encodeSlotImages(
            m.a,
            m.queue,
            m.k,
            &m.graph.c,
            vw,
            vs,
            vemb,
            &m.slots[slot].vis.spans,
            m.vis_image_tokens,
            &m.healthy,
            s.images,
            s.prompt_len,
            pos,
        );
        m.slots[slot].vis.encoded = true;
    }

    // If resuming from a prompt-cache snapshot at `pos`, bridge MTP row `pos - 1` using saved h_last +.
    const need_bridge = m.use_mtp and pos > 0 and m.slots[slot].mtp_pos < pos;
    const H: usize = m.graph.c.hidden;
    if (need_bridge) {
        m.scratch.mtp_sync_ids.slice(u32, 1)[0] = prompt[pos];
        @memcpy(m.scratch.h_final.slice(u8, H * 2), m.hLastBytes(slot));
        m.scratch.mtp_mrows.slice(kernels.DsaRow, 1)[0] = .{ .slot = slot, .pos = pos - 1 };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        try m.finishPendingDraft();
        const bcb = m.queue.commandBufferUnretained();
        const benc = bcb.compute(.concurrent);
        forward.encodeMtpEx(&m.graph.model, m.k, &m.state, &m.scratch, benc, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, 1, pos - 1);
        benc.end();
        bcb.commit();
        bcb.wait();
        if (bcb.failure() != null) {
            m.healthy.store(false, .release);
            return error.NemochonkGpuFailed;
        }
        m.slots[slot].mtp_pos = pos;
    }

    m.slots[slot].high = @max(m.slots[slot].high, @as(u32, @intCast(end)));
    try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = rows, .commit = true }}, prompt[pos..end]);

    // Fuse Target prefill chunk + MTP prompt absorption into ONE concurrent command buffer!
    const mtp_rows: u32 = if (!m.use_mtp) 0 else if (!is_final) rows else if (rows > 1) rows - 1 else 0;
    if (mtp_rows > 0) {
        @memcpy(m.scratch.mtp_sync_ids.slice(u32, mtp_rows), prompt[pos + 1 .. pos + 1 + mtp_rows]);
        const pmr = m.scratch.mtp_mrows.slice(kernels.DsaRow, mtp_rows);
        for (0..mtp_rows) |i| pmr[i] = .{ .slot = slot, .pos = pos + @as(u32, @intCast(i)) };
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try m.finishPendingDraft();
    const cb = m.queue.commandBufferUnretained();
    const enc = cb.compute(.concurrent);
    forward.encodeTarget(&m.graph.model, m.k, &m.state, &m.scratch, enc, .{
        .logits_rows = if (is_final) 1 else 0,
        .taps = m.tapCtx(),
        .vis = m.slots[slot].vis.scatterOpts(pos),
    });
    if (mtp_rows > 0) {
        layer.sync(enc);
        forward.encodeMtpEx(
            &m.graph.model,
            m.k,
            &m.state,
            &m.scratch,
            enc,
            m.scratch.ref("mtp_sync_ids"),
            m.scratch.ref("h_final"),
            m.scratch.ref("mtp_mrows"),
            m.scratch.ref("mtp_h_out"),
            null,
            mtp_rows,
            pos + mtp_rows - 1,
        );
    }
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.NemochonkGpuFailed;
    }

    lanes.prefill_widths.completed(m.a, s, rows);
    if (is_final) m.storeLast(slot, 0);
    if (m.taps) |*ts| try ts.recordChunk(s, slot, pos, rows, is_final);
    if (m.use_mtp) {
        m.slots[slot].mtp_pos = pos + mtp_rows;
        const src_h = m.scratch.h_final.slice(u8, @as(usize, rows) * H * 2)[@as(usize, rows - 1) * H * 2 ..][0 .. H * 2];
        @memcpy(m.hLastBytes(slot), src_h);
    }
    m.state.advance(slot, rows, true, rows);
    s.fill_at.store(@intCast(end), .release);
    if (is_final) remember(m, slot, s);
    if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null)
        if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
    return is_final;
}

pub fn acquire(m: *Metal, s: *lanes.Stream) !u32 {
    return acquireSlot(m, s, true);
}

pub fn acquireCold(m: *Metal, s: *lanes.Stream) !u32 {
    return acquireSlot(m, s, false);
}

fn acquireSlot(m: *Metal, s: *lanes.Stream, allow_idle: bool) !u32 {
    if (!m.healthy.load(.acquire)) return error.NemochonkEngineFailed;
    if (s.prompt_len > m.state.limits.max_ctx) return error.ContextFull;
    if (s.isCancelled()) return error.Cancelled;
    const identity = idle.Identity.from(s);
    const caching = if (m.idle_room) |room| room.bytes(room.ctx) != null else false;
    const allow = allow_idle and caching and idle.eligible(s) and !s.yields();
    const copied_at = if (s.reuse.saved != null) s.reuse.at else 0;
    const idx: u32 = @intCast(idle.choose(m.slots, identity, s.prompt(), copied_at, allow) orelse return error.NoFreeNemochonkSlot);
    const slot = &m.slots[idx];
    const kept = slot.prefix;
    slot.prefix = null;
    defer if (kept) |b| b.deinit(m.a);
    resetSlot(slot, s);
    if (m.taps) |*ts| ts.clearSlot(idx);
    if (kept != null and allow and kept.?.key.ids.len >= copied_at and kept.?.key.matches(identity, s.prompt())) {
        const b = kept.?;
        const at: u32 = @intCast(b.key.ids.len);
        snapshot.restoreBoundary(&m.state, idx, b, slot.high, if (m.use_mtp) m.hLastBytes(idx) else &.{}, m.logits(idx));
        slot.high = at;
        slot.mtp_pos = at -| 1;
        slot.last_argmax = b.argmax;
    } else {
        if (slot.high != 0) {
            snapshot.clearTail(&m.state, idx, 0, slot.high);
            slot.high = 0;
        }
        m.state.reset(idx);
        if (s.reuse.saved) |ptr| restoreCopied(m, s, idx, @ptrCast(@alignCast(ptr)));
    }
    s.cached = m.state.streams[idx].pos;
    s.fill_at.store(s.cached, .release);
    return idx;
}

fn restoreCopied(m: *Metal, s: *lanes.Stream, slot: u32, snap: *const snapshot.Snap) void {
    if (m.on_restore) |cb| cb.func(cb.ctx, s, snap) catch {
        s.reuse_failed = true;
        return;
    };
    snapshot.restore(&m.state, slot, snap, m.hLastBytes(slot), m.logits(slot)) catch {
        if (m.on_release) |cb| cb.func(cb.ctx, s);
        m.state.reset(slot);
        s.reuse_failed = true;
        return;
    };
    m.slots[slot].high = @max(m.slots[slot].high, snap.at);
    m.slots[slot].last_argmax = snap.last_argmax;
    m.slots[slot].mtp_pos = snap.at -| 1;
}

fn remember(m: *Metal, slot: u32, s: *const lanes.Stream) void {
    const room = m.idle_room orelse return;
    const rec = &m.slots[slot];
    if (rec.prefix != null or s.isCancelled() or s.yields() or !idle.eligible(s)) return;
    const space = room.bytes(room.ctx) orelse return;
    if (snapshot.boundaryBytes(&m.state.c, s.prompt_len, m.use_mtp) > space) return;
    rec.prefix = snapshot.saveBoundary(m.a, &m.state, slot, .{ .ids = s.prompt(), .identity = idle.Identity.from(s) }, if (m.use_mtp) m.hLastBytes(slot) else &.{}, m.logits(slot), rec.last_argmax) catch null;
}

fn dropPrefix(m: *Metal, rec: *Slot) void {
    if (rec.prefix) |p| p.deinit(m.a);
    rec.prefix = null;
}

pub fn idleBytes(m: *const Metal) u64 {
    var bytes: u64 = 0;
    for (m.slots) |slot| if (slot.prefix) |p| {
        bytes += p.charge();
    };
    return bytes;
}

pub fn trimIdle(m: *Metal, room: u64) void {
    var bytes = idleBytes(m);
    for (m.slots) |*slot| {
        if (bytes <= room) break;
        if (slot.prefix) |p| {
            bytes -= p.charge();
            dropPrefix(m, slot);
        }
    }
}

pub fn cancelPrefill(ptr: *anyopaque, s: *lanes.Stream) !void {
    const m = Metal.fromPtr(ptr);
    const slot = try m.find(s);
    s.keepInterruptedPrefill(m.state.streams[slot].pos);
}

pub fn first(ptr: *anyopaque, s: *lanes.Stream, pos: u64) !u64 {
    return firstMasked(ptr, s, pos, &.{});
}

pub fn firstMasked(ptr: *anyopaque, s: *lanes.Stream, pos: u64, mask: []const u32) !u64 {
    const m = Metal.fromPtr(ptr);
    const slot = try m.find(s);
    if (pos != m.state.streams[slot].pos) return error.NemochonkPosition;
    const is_greedy = draw32.isGreedy(s.sampling);
    if (is_greedy and mask.len == 0) return m.answer(m.slots[slot].last_argmax);
    if (is_greedy or pos <= std.math.maxInt(u32)) {
        try m.finishPendingDraft();
        try m.flushPendingCommit();
        const tok = draw32.drawSlotLast(m.queue, m.k, &m.scratch, m.last, slot, s.sampling, pos, mask, m.graph.c.vocab) catch |err| {
            if (err == error.NemochonkGpuFailed) m.healthy.store(false, .release);
            return err;
        };
        return m.answer(tok);
    }
    return m.answer(try draw(m, s, m.logits(slot), m.slots[slot].last_argmax, pos, mask));
}

pub fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
    const m = Metal.fromPtr(ptr);
    const slot = try m.find(s);
    if (pos != @as(u64, m.state.streams[slot].pos) + 1) return error.NemochonkPosition;
    const token = switch (feed) {
        .value => |id| id,
        .handle => |h| try m.readHandle(h),
    };
    const prev_pos = m.state.streams[slot].pos;
    m.slots[slot].high = @max(m.slots[slot].high, prev_pos + 1);
    const is_greedy = draw32.isGreedy(s.sampling);
    const gpu_gumbel = !is_greedy and m.graph.model.head.lm_head.lbf11 != null and draw32.canFusedGumbel(s.sampling.?);
    const argmax_only = is_greedy or gpu_gumbel;
    const gpu_full = !argmax_only and pos <= std.math.maxInt(u32);
    const sa = if (gpu_gumbel) draw32.fusedGumbelArgs(s.sampling.?, &.{pos}) else kernels.Lbf11SampleArgs{};
    const plan: ?draw32.Plan = if (gpu_full) draw32.Plan.initOne(s.sampling, pos, &.{}, m.graph.c.vocab, &.{}) else null;
    try m.runTargetDraw(&.{.{ .slot = slot, .rows = 1, .commit = true }}, &.{token}, 1, argmax_only, sa, if (plan) |*p| p else null);
    if (m.taps) |*ts| ts.recordOne(slot, prev_pos);
    if (m.use_mtp) {
        const H: usize = m.graph.c.hidden;
        @memcpy(m.hLastBytes(slot), m.scratch.h_final.slice(u8, H * 2));
    }
    m.state.advance(slot, 1, true, 1);
    if (argmax_only or gpu_full) {
        const picked = m.scratch.tokens.slice(u32, 1)[0];
        m.slots[slot].last_argmax = picked;
        return m.answer(picked);
    }
    m.storeLast(slot, 0);
    return m.answer(try draw(m, s, m.logits(slot), m.slots[slot].last_argmax, pos, &.{}));
}

pub fn draw(m: *Metal, s: *lanes.Stream, logits_f32: []const f32, gpu_argmax: ?u32, pos: u64, mask: []const u32) !u32 {
    const is_greedy = (s.sampling == null or s.sampling.?.temperature <= 0);
    if (is_greedy and mask.len == 0) {
        if (gpu_argmax) |tok| return tok;
        return greedy(logits_f32);
    }
    @memcpy(m.values, logits_f32);
    if (mask.len > 0) {
        for (m.values, 0..) |*out, i| {
            if (!lanes.grammar.allows(mask, i)) out.* = -std.math.inf(f32);
        }
    }
    if (s.sampling) |sample| if (sample.temperature > 0)
        return lanes.gpu_full.sample(m.a, m.values, sample, @intCast(pos), null);
    return greedy(m.values);
}

pub fn greedy(values: []const f32) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| if (v > best) {
        best = v;
        id = @intCast(i);
    };
    return id;
}

pub fn windowPosition(state: *State, slot: u32, record: Slot, kept: u32) void {
    state.streams[slot].pos = record.start;
    state.advance(slot, @intCast(record.verified), false, kept);
}

/// Commit any deferred linear-verify GDP replay on `slot` before tree verification or snapshot save.
pub fn flushKept(m: *Metal, slot: u32) !void {
    const kept = m.state.streams[slot].kept;
    if (kept == 0) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBufferUnretained();
    const enc = cb.compute(.concurrent);
    @import("layer_tree.zig").encodeLinearCommit(&m.graph.model, m.k, &m.state, &m.scratch, enc, slot, kept);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.NemochonkGpuFailed;
    }
    m.state.streams[slot].kept = 0;
}

pub fn initVisionSlots(
    device: mtl.Device,
    c: *const @import("config.zig").Config,
    has_vision: bool,
    vis_image_tokens: u32,
    slots: []Slot,
) !?vision.VisScratch {
    if (!has_vision or c.vision == null or vis_image_tokens == 0) return null;
    var vs = try vision.VisScratch.init(device, &c.vision.?, c.hidden, vision.max_vis_patches);
    errdefer vs.deinit();
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const emb_bytes = @as(usize, vis_image_tokens) * c.hidden * 2;
    var ready: usize = 0;
    errdefer for (slots[0..ready]) |*sl| if (sl.vis.emb) |b| {
        b.deinit();
        sl.vis.emb = null;
    };
    for (slots) |*sl| {
        sl.vis.emb = try device.buffer(emb_bytes, opts);
        ready += 1;
    }
    return vs;
}

pub fn deinitVisionSlots(a: std.mem.Allocator, vis_scratch: *?vision.VisScratch, slots: []Slot) void {
    for (slots) |*sl| sl.vis.deinit(a);
    if (vis_scratch.*) |*vs| vs.deinit();
}

pub fn appendVisionBuffers(a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer), vis_scratch: ?*const vision.VisScratch, slots: []const Slot) !void {
    if (vis_scratch) |vs| try vs.buffers(out, a);
    for (slots) |sl| if (sl.vis.emb) |b| try out.append(a, b);
}

pub fn resetSlot(slot: *Slot, stream: ?*lanes.Stream) void {
    var vis = slot.vis;
    vis.reset();
    slot.* = .{ .stream = stream, .vis = vis, .high = slot.high };
}

/// O(0) Speculative Tree Commit: copies winning GDP leaf state + winning DSA path KV/ix.
pub fn isTreeParents(parents: []const i32) bool {
    for (parents, 0..) |p, i| if (p != @as(i32, @intCast(i)) - 1) return true;
    return false;
}

pub fn findTreeWindow(windows: []const be.Window) !?usize {
    var tree_idx: ?usize = null;
    for (windows, 0..) |w, i| if (w.parents) |parents| {
        if (parents.len != w.rows()) return error.NemochonkWindow;
        if (isTreeParents(parents)) {
            if (tree_idx != null) return error.NemochonkTreeUnsupported;
            tree_idx = i;
        }
    };
    return tree_idx;
}

pub fn read(ptr: *anyopaque, handle: u64) !u32 {
    return Metal.fromPtr(ptr).readHandle(handle);
}

pub fn keepTree(m: *Metal, slot: u32, path: []const u32) !void {
    const rec = &m.slots[slot];
    if (path.len == 0 or path.len > rec.verified) return error.NemochonkWindow;
    try m.flushPendingCommit();
    const n_accept: u32 = @intCast(path.len);
    const accepted_node: i32 = @intCast(path[path.len - 1]);
    @memcpy(m.scratch.tree_accept_ids.slice(u32, n_accept), path);
    m.pending_commit = .{ .slot = slot, .prefix_len = rec.start, .accepted_node = accepted_node, .n_accept = n_accept };
    m.state.streams[slot].pos = rec.start + n_accept;
    m.state.streams[slot].kept = 0;
    rec.verified = 0;
    rec.tree_verified = false;
}

pub fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
    const m = Metal.fromPtr(ptr);
    if (windows.len != paths.len) return error.NemochonkWindow;
    for (windows, paths) |w, path| {
        const slot = try m.find(w.stream);
        if (path.len == 0 or path.len > w.rows() or m.slots[slot].verified != w.rows()) return error.NemochonkWindow;
        if (!m.slots[slot].tree_verified) for (path, 0..) |p, i| if (p != i) return error.NemochonkTreeUnsupported;
    }
    for (windows, paths) |w, path| {
        const slot = try m.find(w.stream);
        if (m.slots[slot].tree_verified) {
            try keepTree(m, slot, path);
        } else {
            windowPosition(&m.state, slot, m.slots[slot], @intCast(path.len));
            m.slots[slot].verified = 0;
        }
    }
}

pub fn held(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
    const m = Metal.fromPtr(ptr);
    try m.finishPendingDraft();
    const slot = try m.find(s);
    if (out.len > m.slots[slot].held_count) return error.TooFewDrafts;
    @memcpy(out, m.slots[slot].held[0..out.len]);
}

pub fn release(ptr: *anyopaque, s: *lanes.Stream) void {
    const m = Metal.fromPtr(ptr);
    defer if (m.on_release) |cb| cb.func(cb.ctx, s);
    const drafts_ok = if (m.finishPendingDraft()) |_| true else |_| false;
    const commit_ok = if (m.flushPendingCommit()) |_| true else |_| false;
    const slot = m.find(s) catch return;
    const rec = &m.slots[slot];
    if (m.taps) |*ts| ts.clearSlot(slot);
    const clean = drafts_ok and commit_ok and m.healthy.load(.acquire);
    if (rec.prefix != null and idle.cleanRelease(s, clean, rec.verified != 0)) {
        rec.stream = null;
    } else {
        dropPrefix(m, rec);
        m.state.reset(slot);
        resetSlot(rec, null);
    }
}

test "Metal.facts enables root_copies and validates lanes.Config for MTP and non-MTP modes" {
    const t = std.testing;
    var g: @import("graph.zig").Graph = undefined;
    g.c = .{};
    var slots: [2]Slot = @splat(.{});
    for ([_]bool{ true, false }) |use_mtp| {
        var m: Metal = undefined;
        m.graph = &g;
        m.slots = &slots;
        m.use_mtp = use_mtp;
        const f = m.facts();
        try t.expect(f.copy_drafts and f.root_copies);
        try t.expectEqual(use_mtp, f.mtp);
        var cfg = try lanes.Config.init(t.allocator, f, backend.window, if (use_mtp) backend.window - 1 else 0);
        defer cfg.deinit(t.allocator);
        try t.expect(cfg.root_copies);
        try cfg.checkSharedPrices();
    }
}
