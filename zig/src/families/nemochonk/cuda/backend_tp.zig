// Rank 0 -> Rank 1 step relay, idle sleep/wake, snapshot sync, and follower loop for NemoChonk CUDA TP=2.
const std = @import("std");
const cuda = @import("cuda");
const kernels = @import("kernels.zig");
const round = @import("round.zig");
const forward = @import("forward.zig");
const tree_draft = @import("tree_draft.zig");
const snapshot = @import("snapshot.zig");
const tp_mod = @import("tp.zig");
const helpers = @import("backend_helpers.zig");

const window = helpers.window;
const windowPosition = helpers.windowPosition;

/// Rank 0 prefill relay specification separating target rows from shifted MTP rows and relay word count.
pub const PrefillPlan = struct {
    slot: u32,
    pos: u32,
    target_rows: u32,
    is_final: bool,
    mtp_rows: u32,

    pub fn init(slot: u32, pos: u32, target_rows: u32, is_final: bool, use_mtp: bool) PrefillPlan {
        const mtp_rows: u32 = if (!use_mtp) 0 else if (!is_final) target_rows else if (target_rows > 1) target_rows - 1 else 0;
        return .{ .slot = slot, .pos = pos, .target_rows = target_rows, .is_final = is_final, .mtp_rows = mtp_rows };
    }

    pub fn relayWords(p: PrefillPlan) u32 {
        return if (p.mtp_rows > 0) @max(p.target_rows, p.mtp_rows + 1) else p.target_rows;
    }

    pub fn header(p: PrefillPlan) tp_mod.StepHeader {
        return .{
            .kind = @backingInt(tp_mod.StepKind.prefill),
            .slot = p.slot,
            .p0 = p.target_rows,
            .p1 = @intFromBool(p.is_final),
            .p2 = p.mtp_rows,
            .p3 = p.pos,
        };
    }
};

/// Validated follower-side prefill payload slices, rejecting truncated or inconsistent headers before slicing.
pub const PrefillStep = struct {
    slot: u32,
    pos: u32,
    target_rows: u32,
    is_final: bool,
    mtp_rows: u32,
    target_ids: []const u32,
    mtp_ids: []const u32,

    pub fn decode(h: tp_mod.StepHeader, words: []const u32, max_slots: usize, max_chunk_rows: u32, use_mtp: bool) !PrefillStep {
        if (h.slot >= max_slots) return error.BadStepPayload;
        const target_rows = h.p0;
        const is_final = (h.p1 & 1) != 0;
        const mtp_rows = h.p2;
        if (target_rows == 0 or target_rows > max_chunk_rows) return error.BadStepPayload;
        if (!use_mtp) {
            if (mtp_rows != 0) return error.BadStepPayload;
        } else if (is_final) {
            if (mtp_rows > target_rows - 1) return error.BadStepPayload;
        } else {
            if (mtp_rows > target_rows) return error.BadStepPayload;
        }
        const need: usize = if (mtp_rows > 0) @max(@as(usize, target_rows), @as(usize, mtp_rows) + 1) else @as(usize, target_rows);
        if (words.len != need) return error.BadStepPayload;
        return .{
            .slot = h.slot,
            .pos = h.p3,
            .target_rows = target_rows,
            .is_final = is_final,
            .mtp_rows = mtp_rows,
            .target_ids = words[0..target_rows],
            .mtp_ids = if (mtp_rows > 0) words[1 .. 1 + mtp_rows] else &.{},
        };
    }
};

pub fn decodeKind(raw: u32) !tp_mod.StepKind {
    return std.enums.fromInt(tp_mod.StepKind, raw) orelse error.BadStepKind;
}

pub const Sync = struct {
    tp: tp_mod.TpGroup = .{},
    link: ?*tp_mod.Link = null,
    peer_snaps: std.AutoHashMapUnmanaged(u64, *snapshot.Snap) = .empty,
    pending_drops: std.ArrayListUnmanaged(u64) = .empty,
    drop_mu: std.atomic.Mutex = .unlocked,

    pub fn deinit(sy: *Sync, a: std.mem.Allocator) void {
        var it = sy.peer_snaps.valueIterator();
        while (it.next()) |vp| vp.*.deinit(a);
        sy.peer_snaps.deinit(a);
        sy.pending_drops.deinit(a);
    }

    /// Transfer `saved` into `peer_snaps`, freeing any overwritten entry; caller retains `errdefer` on OOM.
    pub fn storePeerSnap(sy: *Sync, a: std.mem.Allocator, id: u64, saved: *snapshot.Snap) !void {
        if (try sy.peer_snaps.fetchPut(a, id, saved)) |prev| prev.value.deinit(a);
    }

    pub fn flushPendingDrops(sy: *Sync, k: *const kernels.Kernels) !void {
        const l = sy.link orelse return;
        while (true) {
            var ids: [32]u64 = undefined;
            var n: usize = 0;
            while (!sy.drop_mu.tryLock()) {}
            while (n < ids.len and sy.pending_drops.items.len > 0) : (n += 1) {
                ids[n] = sy.pending_drops.pop().?;
            }
            sy.drop_mu.unlock();
            if (n == 0) return;
            var wbuf: [64]u32 = undefined;
            for (0..n) |i| {
                wbuf[i * 2] = @truncate(ids[i]);
                wbuf[i * 2 + 1] = @truncate(ids[i] >> 32);
            }
            try l.send(k.tp.put_words, .{ .kind = @backingInt(tp_mod.StepKind.snap_drop) }, wbuf[0 .. n * 2]);
        }
    }

    pub fn sendStep(sy: *Sync, k: *const kernels.Kernels, h: tp_mod.StepHeader, payload: []const u32) !void {
        const l = sy.link orelse return;
        try sy.flushPendingDrops(k);
        try l.send(k.tp.put_words, h, payload);
    }

    pub fn sendIdle(sy: *Sync, k: *const kernels.Kernels, stream: cuda.Stream) void {
        const l = sy.link orelse return;
        if (l.asleep) return;
        sy.sendStep(k, .{ .kind = @backingInt(tp_mod.StepKind.idle) }, &.{}) catch return;
        stream.synchronize() catch {};
        l.asleep = true;
    }

    pub fn sendEnd(sy: *Sync, k: *const kernels.Kernels, stream: cuda.Stream) void {
        const l = sy.link orelse return;
        l.send(k.tp.put_words, .{ .kind = @backingInt(tp_mod.StepKind.end) }, &.{}) catch {};
        stream.synchronize() catch {};
    }

    pub fn notifySnapSave(sy: *Sync, k: *const kernels.Kernels, slot: u32, at: u32, snap: *const snapshot.Snap) !void {
        try sy.sendStep(k, .{ .kind = @backingInt(tp_mod.StepKind.snap_save), .slot = slot, .p0 = at, .a64 = @intFromPtr(snap) }, &.{});
    }

    pub fn notifySnapRestore(sy: *Sync, k: *const kernels.Kernels, slot: u32, snap: *const snapshot.Snap) !void {
        try sy.sendStep(k, .{ .kind = @backingInt(tp_mod.StepKind.snap_restore), .slot = slot, .a64 = @intFromPtr(snap) }, &.{});
    }

    pub fn notifySnapDrop(sy: *Sync, a: std.mem.Allocator, snap: *const snapshot.Snap) void {
        if (sy.link == null) return;
        while (!sy.drop_mu.tryLock()) {}
        defer sy.drop_mu.unlock();
        sy.pending_drops.append(a, @intFromPtr(snap)) catch {};
    }

    pub fn relayVerify(sy: *Sync, k: *const kernels.Kernels, segments: []const round.Segment, ids: []const u32, any_needs_logits: bool, parents: ?[]const i32) !void {
        if (sy.link == null) return;
        var pbuf: [64]u32 = undefined;
        var pn: usize = 0;
        for (segments) |seg| {
            pbuf[pn] = seg.slot;
            pbuf[pn + 1] = seg.rows;
            pn += 2;
        }
        @memcpy(pbuf[pn..][0..ids.len], ids);
        pn += ids.len;
        const is_tree = (parents != null);
        if (parents) |pars| {
            for (pars) |p| {
                pbuf[pn] = @bitCast(p);
                pn += 1;
            }
        }
        try sy.sendStep(k, .{
            .kind = @backingInt(tp_mod.StepKind.verify),
            .p0 = @intCast(ids.len),
            .p1 = @as(u32, @intFromBool(any_needs_logits)) | (@as(u32, @intFromBool(is_tree)) << 1),
            .p2 = @intCast(segments.len),
        }, pbuf[0..pn]);
    }

    pub fn relayKeep(sy: *Sync, k: *const kernels.Kernels, slots: []const u32, paths: []const []const u32) !void {
        if (sy.link == null) return;
        var pbuf: [256]u32 = undefined;
        var pn: usize = 0;
        for (paths, 0..) |path, i| {
            pbuf[pn] = slots[i];
            pbuf[pn + 1] = @intCast(path.len);
            pn += 2;
            @memcpy(pbuf[pn..][0..path.len], path);
            pn += path.len;
        }
        try sy.sendStep(k, .{ .kind = @backingInt(tp_mod.StepKind.keep), .p0 = @intCast(paths.len) }, pbuf[0..pn]);
    }

    pub fn relayDraft(sy: *Sync, k: *const kernels.Kernels, slot: u32, depth: u32, do_tree: bool, from_h_last: bool, mtp_start: u32, sync_ids: []const u32, rows_opt: ?[]const u32) !void {
        if (sy.link == null) return;
        var pbuf: [32]u32 = undefined;
        @memcpy(pbuf[0..sync_ids.len], sync_ids);
        var pn: usize = sync_ids.len;
        if (rows_opt) |rows| {
            @memcpy(pbuf[pn..][0..rows.len], rows);
            pn += rows.len;
        }
        try sy.sendStep(k, .{
            .kind = @backingInt(tp_mod.StepKind.draft_chain),
            .slot = slot,
            .p0 = depth,
            .p1 = @as(u32, @intFromBool(do_tree)) | (@as(u32, @intFromBool(from_h_last)) << 1),
            .p2 = mtp_start,
            .p3 = @intCast(sync_ids.len),
        }, pbuf[0..pn]);
    }

    /// Rank 1 follower loop: executes every collective step broadcast by Rank 0 until `.end`.
    pub fn follow(m: anytype, io: std.Io, link: *tp_mod.Link) !void {
        try m.ensureCtx();
        const H: usize = m.model.c.hidden;
        cuda.tp_watch.sleep(io);
        while (true) {
            const msg = try link.receive();
            const h = msg.h;
            const kind = try decodeKind(h.kind);
            switch (kind) {
                .reset => {
                    if (h.slot >= m.slots.len) return error.BadStepPayload;
                    try m.state.reset(h.slot, m.stream.handle);
                    try m.stream.synchronize();
                    m.slots[h.slot] = .{};
                },
                .mtp_bridge => {
                    if (h.slot >= m.slots.len or h.p0 == 0 or msg.words.len < 1) return error.BadStepPayload;
                    const bmr = [_]kernels.DsaRow{.{ .slot = h.slot, .pos = h.p0 - 1 }};
                    try m.scratch.uploadMtpMeta(msg.words[0..1], &bmr, m.stream);
                    try m.scratch.h_final.upload(0, m.hLastBytes(h.slot));
                    try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, 1, h.p0 - 1, m.sync.tp);
                    try m.stream.synchronize();
                    try m.sync.tp.check();
                    m.slots[h.slot].mtp_pos = h.p0;
                },
                .prefill => {
                    const step = try PrefillStep.decode(h, msg.words, m.slots.len, m.scratch.rows_max, m.use_mtp);
                    try m.scratch.load(&m.state, &.{.{ .slot = step.slot, .rows = step.target_rows, .commit = true }}, step.target_ids, m.stream);
                    if (step.mtp_rows > 0) {
                        const pmr = m.scratch.h_mtp_mrows.slice(kernels.DsaRow)[0..step.mtp_rows];
                        for (0..step.mtp_rows) |i| pmr[i] = .{ .slot = step.slot, .pos = step.pos + @as(u32, @intCast(i)) };
                        try m.scratch.uploadMtpMeta(step.mtp_ids, pmr, m.stream);
                    }
                    try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{
                        .logits_rows = if (step.is_final) 1 else 0,
                        .adaptive_topk = m.adaptive_topk,
                        .tp = m.sync.tp,
                    });
                    if (step.mtp_rows > 0) {
                        try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, step.mtp_rows, step.pos + step.mtp_rows - 1, m.sync.tp);
                    }
                    try m.stream.synchronize();
                    try m.sync.tp.check();
                    if (m.use_mtp) {
                        m.slots[step.slot].mtp_pos = step.pos + step.mtp_rows;
                        try m.scratch.h_final.download(@as(usize, step.target_rows - 1) * H * 2, m.hLastBytes(step.slot));
                    }
                    m.state.advance(step.slot, step.target_rows, true, step.target_rows);
                },
                .decode1 => {
                    if (h.slot >= m.slots.len) return error.BadStepPayload;
                    try m.scratch.load(&m.state, &.{.{ .slot = h.slot, .rows = 1, .commit = true }}, &.{h.p0}, m.stream);
                    try m.graphs.runTargetDecode1(m.model, m.k, &m.state, &m.scratch, m.stream, h.p1 != 0, null, m.sync.tp);
                    try m.stream.synchronize();
                    try m.sync.tp.check();
                    if (m.use_mtp) try m.scratch.h_final.download(0, m.hLastBytes(h.slot));
                    m.state.advance(h.slot, 1, true, 1);
                },
                .verify => {
                    const total = h.p0;
                    const any_needs_logits = (h.p1 & 1) != 0;
                    const is_tree = (h.p1 & 2) != 0;
                    const nw = h.p2;
                    if (nw == 0 or nw > 8 or total == 0 or total > m.scratch.logits_rows_max) return error.BadStepPayload;
                    const seg_words: usize = @as(usize, nw) * 2;
                    const tree_words: usize = if (is_tree) total else 0;
                    if (is_tree and (nw != 1 or total > 16)) return error.BadStepPayload;
                    if (msg.words.len < seg_words + total + tree_words) return error.BadStepPayload;
                    var segments: [8]round.Segment = undefined;
                    var off: usize = 0;
                    var first_row: usize = 0;
                    for (0..nw) |i| {
                        const sl = msg.words[off];
                        const nr = msg.words[off + 1];
                        off += 2;
                        if (sl >= m.slots.len or nr == 0 or nr > window) return error.BadStepPayload;
                        segments[i] = .{ .slot = sl, .rows = nr, .commit = false };
                        m.slots[sl].start = m.state.streams[sl].pos;
                        m.slots[sl].first = first_row;
                        m.slots[sl].verified = nr;
                        first_row += nr;
                    }
                    if (first_row != total) return error.BadStepPayload;
                    const ids_slice = msg.words[off..][0..total];
                    off += total;
                    if (is_tree) {
                        var pars: [16]i32 = undefined;
                        for (0..total) |r| pars[r] = @bitCast(msg.words[off + r]);
                        try m.scratch.loadTree(&m.state, segments[0].slot, ids_slice, pars[0..total], m.stream);
                    } else {
                        try m.scratch.load(&m.state, segments[0..nw], ids_slice, m.stream);
                    }
                    if (nw == 1) {
                        try m.graphs.runVerifySingle(m.model, m.k, &m.state, &m.scratch, m.stream, total, !any_needs_logits, null, m.sync.tp);
                    } else {
                        try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{
                            .logits_rows = total,
                            .argmax_only = !any_needs_logits,
                            .adaptive_topk = m.adaptive_topk,
                            .tp = m.sync.tp,
                        });
                    }
                    if (m.use_mtp) {
                        for (segments[0..nw]) |seg| {
                            const sl = seg.slot;
                            const dst_off = @as(usize, sl) * window * H * 2;
                            const src_ptr = try m.scratch.h_final.at(m.slots[sl].first * H * 2);
                            try m.slot_verify_h.copyFrom(dst_off, src_ptr, seg.rows * H * 2, m.stream.handle);
                        }
                    }
                    try m.stream.synchronize();
                    try m.sync.tp.check();
                    for (segments[0..nw]) |seg| windowPosition(&m.state, seg.slot, m.slots[seg.slot], seg.rows);
                },
                .keep => {
                    if (h.p0 > 8) return error.BadStepPayload;
                    var off: usize = 0;
                    var any_compacted = false;
                    for (0..h.p0) |_| {
                        if (off + 2 > msg.words.len) return error.BadStepPayload;
                        const sl = msg.words[off];
                        const plen = msg.words[off + 1];
                        off += 2;
                        if (sl >= m.slots.len or plen == 0 or plen > window or off + plen > msg.words.len) return error.BadStepPayload;
                        const path = msg.words[off..][0..plen];
                        off += plen;
                        const rec = m.slots[sl];
                        m.state.streams[sl].pos = rec.start;
                        const packed_path = m.state.advancePath(sl, path);
                        try tree_draft.compactDsaPath(m.model, m.k, &m.state, m.stream, sl, rec.start, path, packed_path);
                        for (path, 0..) |p, idx| if (p != idx) {
                            any_compacted = true;
                        };
                        m.slots[sl].verified = 0;
                    }
                    if (any_compacted) try m.stream.synchronize();
                },
                .draft_chain => {
                    const from_h_last = (h.p1 & 2) != 0;
                    const sync_len: usize = h.p3;
                    const need_words: usize = if (from_h_last) sync_len else sync_len * 2;
                    if (h.slot >= m.slots.len or sync_len == 0 or sync_len > window or msg.words.len < need_words) return error.BadStepPayload;
                    const sync_ids = msg.words[0..sync_len];
                    if (from_h_last) {
                        try m.scratch.h_final.upload(0, m.hLastBytes(h.slot));
                    } else {
                        const rows = msg.words[sync_len..][0..sync_len];
                        try helpers.copyVerifyRows(&m.scratch.h_final, &m.slot_verify_h, h.slot, rows, H, m.stream);
                    }
                    try tree_draft.runDraftSlot(m.model, m.k, &m.state, &m.scratch, m.stream, h.slot, &m.slots[h.slot], sync_ids, h.p2, h.p0, (h.p1 & 1) != 0, &m.graphs, m.sync.tp);
                    try m.sync.tp.check();
                },
                .snap_save => {
                    if (h.slot >= m.slots.len) return error.BadStepPayload;
                    const saved = try snapshot.save(m.a, &m.state, h.slot, h.p0, m.hLastBytes(h.slot), m.logits(h.slot), 0);
                    errdefer saved.deinit(m.a);
                    try m.sync.storePeerSnap(m.a, h.a64, saved);
                },
                .snap_restore => {
                    if (h.slot >= m.slots.len) return error.BadStepPayload;
                    const snap = m.sync.peer_snaps.get(h.a64) orelse return error.SnapshotIncompatible;
                    try snapshot.restore(&m.state, h.slot, snap, m.hLastBytes(h.slot), m.logits(h.slot));
                    m.slots[h.slot].mtp_pos = if (snap.at > 0) snap.at - 1 else 0;
                    m.slots[h.slot].held_count = 0;
                },
                .snap_drop => {
                    var i: usize = 0;
                    while (i + 1 < msg.words.len) : (i += 2) {
                        const id: u64 = @as(u64, msg.words[i]) | (@as(u64, msg.words[i + 1]) << 32);
                        if (m.sync.peer_snaps.fetchRemove(id)) |kv| kv.value.deinit(m.a);
                    }
                },
                .idle => cuda.tp_watch.sleep(io),
                .end => return,
            }
        }
    }
};

fn makeDummySnap(a: std.mem.Allocator, at: u32) !*snapshot.Snap {
    const s = try a.create(snapshot.Snap);
    errdefer a.destroy(s);
    const gdp_s = try a.alloc(u8, 8);
    errdefer a.free(gdp_s);
    const gdp_conv = try a.alloc(u8, 8);
    errdefer a.free(gdp_conv);
    const dsa_kv = try a.alloc(u8, 8);
    errdefer a.free(dsa_kv);
    const dsa_ix = try a.alloc(u8, 8);
    errdefer a.free(dsa_ix);
    const mtp_kv = try a.alloc(u8, 0);
    errdefer a.free(mtp_kv);
    const mtp_ix = try a.alloc(u8, 0);
    errdefer a.free(mtp_ix);
    const h_last = try a.alloc(u8, 8);
    errdefer a.free(h_last);
    const last_logits = try a.alloc(f32, 4);
    errdefer a.free(last_logits);
    s.* = .{
        .at = at,
        .has_mtp = false,
        .last_argmax = 0,
        .gdp_s = gdp_s,
        .gdp_conv = gdp_conv,
        .dsa_kv = dsa_kv,
        .dsa_ix = dsa_ix,
        .mtp_kv = mtp_kv,
        .mtp_ix = mtp_ix,
        .h_last = h_last,
        .last_logits = last_logits,
    };
    return s;
}

test "backend_tp: non-final MTP prefill relays extra next-token word and decodes without overrun" {
    const t = std.testing;
    var prompt: [2060]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(100 + i);

    const plan = PrefillPlan.init(0, 0, 2048, false, true);
    try t.expectEqual(@as(u32, 2048), plan.target_rows);
    try t.expectEqual(@as(u32, 2048), plan.mtp_rows);
    try t.expectEqual(@as(u32, 2049), plan.relayWords());

    const relayed = prompt[0..plan.relayWords()];
    const step = try PrefillStep.decode(plan.header(), relayed, 8, 2048, true);
    try t.expectEqual(@as(u32, 2048), step.target_rows);
    try t.expectEqual(@as(u32, 2048), step.mtp_rows);
    try t.expectEqualSlices(u32, prompt[0..2048], step.target_ids);
    try t.expectEqualSlices(u32, prompt[1..2049], step.mtp_ids);

    // Truncated 2048-word payload for a non-final 2048-row MTP chunk is rejected before slicing.
    try t.expectError(error.BadStepPayload, PrefillStep.decode(plan.header(), prompt[0..2048], 8, 2048, true));
}

test "backend_tp: final and non-MTP prefill chunks relay exact lengths and reject malformed headers" {
    const t = std.testing;
    const prompt = [_]u32{ 10, 20, 30, 40, 50 };

    const fin = PrefillPlan.init(1, 2048, 5, true, true);
    try t.expectEqual(@as(u32, 5), fin.target_rows);
    try t.expectEqual(@as(u32, 4), fin.mtp_rows);
    try t.expectEqual(@as(u32, 5), fin.relayWords());
    const fin_step = try PrefillStep.decode(fin.header(), prompt[0..fin.relayWords()], 8, 2048, true);
    try t.expectEqualSlices(u32, &prompt, fin_step.target_ids);
    try t.expectEqualSlices(u32, prompt[1..5], fin_step.mtp_ids);

    const fin1 = PrefillPlan.init(0, 4, 1, true, true);
    try t.expectEqual(@as(u32, 0), fin1.mtp_rows);
    try t.expectEqual(@as(u32, 1), fin1.relayWords());
    const fin1_step = try PrefillStep.decode(fin1.header(), prompt[0..1], 8, 2048, true);
    try t.expectEqual(@as(usize, 0), fin1_step.mtp_ids.len);

    const plain = PrefillPlan.init(0, 0, 5, false, false);
    try t.expectEqual(@as(u32, 0), plain.mtp_rows);
    try t.expectEqual(@as(u32, 5), plain.relayWords());
    const plain_step = try PrefillStep.decode(plain.header(), &prompt, 8, 2048, false);
    try t.expectEqual(@as(usize, 0), plain_step.mtp_ids.len);

    // Reject MTP rows when follower has MTP disabled, bad slot, zero rows, or unknown StepKind.
    try t.expectError(error.BadStepPayload, PrefillStep.decode(fin.header(), &prompt, 8, 2048, false));
    try t.expectError(error.BadStepPayload, PrefillStep.decode(PrefillPlan.init(8, 0, 5, true, true).header(), &prompt, 8, 2048, true));
    try t.expectError(error.BadStepPayload, PrefillStep.decode(PrefillPlan.init(0, 0, 0, true, false).header(), &.{}, 8, 2048, false));
    try t.expectError(error.BadStepKind, decodeKind(7));
    try t.expectError(error.BadStepKind, decodeKind(99));
}

test "backend_tp: peer snapshot map frees snapshot on insert OOM and frees overwritten entries" {
    const t = std.testing;
    const Helper = struct {
        fn saveAndStore(sy: *Sync, snap_a: std.mem.Allocator, map_a: std.mem.Allocator, id: u64, at: u32) !void {
            const saved = try makeDummySnap(snap_a, at);
            errdefer saved.deinit(snap_a);
            try sy.storePeerSnap(map_a, id, saved);
        }
    };
    var sy = Sync{};
    defer sy.deinit(t.allocator);

    var fail = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, Helper.saveAndStore(&sy, t.allocator, fail.allocator(), 0x1234, 12));
    try t.expectEqual(@as(usize, 0), sy.peer_snaps.count());

    try Helper.saveAndStore(&sy, t.allocator, t.allocator, 0xabcd, 16);
    try Helper.saveAndStore(&sy, t.allocator, t.allocator, 0xabcd, 32);
    try t.expectEqual(@as(u32, 32), sy.peer_snaps.get(0xabcd).?.at);
}
