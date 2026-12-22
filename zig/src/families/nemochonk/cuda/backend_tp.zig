// Rank 0 -> Rank 1 step relay, idle sleep/wake, snapshot synchronization, and follower loop for NemoChonk CUDA TP=2.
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

    pub fn flushPendingDrops(sy: *Sync, k: *const kernels.Kernels) !void {
        const l = sy.link orelse return;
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
            const kind: tp_mod.StepKind = @fromBackingInt(@intCast(h.kind));
            switch (kind) {
                .reset => {
                    try m.state.reset(h.slot, m.stream.handle);
                    try m.stream.synchronize();
                    m.slots[h.slot] = .{};
                },
                .mtp_bridge => {
                    const bmr = [_]kernels.DsaRow{.{ .slot = h.slot, .pos = h.p0 - 1 }};
                    try m.scratch.uploadMtpMeta(msg.words[0..1], &bmr, m.stream);
                    try m.scratch.h_final.upload(0, m.hLastBytes(h.slot));
                    try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, 1, h.p0 - 1, m.sync.tp);
                    try m.stream.synchronize();
                    try m.sync.tp.check();
                    m.slots[h.slot].mtp_pos = h.p0;
                },
                .prefill => {
                    const slot = h.slot;
                    const rows = h.p0;
                    const is_final = (h.p1 & 1) != 0;
                    const mtp_rows = h.p2;
                    const pos = h.p3;
                    try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = rows, .commit = true }}, msg.words[0..rows], m.stream);
                    if (mtp_rows > 0) {
                        const pmr = m.scratch.h_mtp_mrows.slice(kernels.DsaRow)[0..mtp_rows];
                        for (0..mtp_rows) |i| pmr[i] = .{ .slot = slot, .pos = pos + @as(u32, @intCast(i)) };
                        try m.scratch.uploadMtpMeta(msg.words[1 .. 1 + mtp_rows], pmr, m.stream);
                    }
                    try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{
                        .logits_rows = if (is_final) 1 else 0,
                        .adaptive_topk = m.adaptive_topk,
                        .tp = m.sync.tp,
                    });
                    if (mtp_rows > 0) {
                        try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, mtp_rows, pos + mtp_rows - 1, m.sync.tp);
                    }
                    try m.stream.synchronize();
                    try m.sync.tp.check();
                    if (m.use_mtp) {
                        m.slots[slot].mtp_pos = pos + mtp_rows;
                        try m.scratch.h_final.download(@as(usize, rows - 1) * H * 2, m.hLastBytes(slot));
                    }
                    m.state.advance(slot, rows, true, rows);
                },
                .decode1 => {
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
                    var segments: [8]round.Segment = undefined;
                    var off: usize = 0;
                    var first_row: usize = 0;
                    for (0..nw) |i| {
                        const sl = msg.words[off];
                        const nr = msg.words[off + 1];
                        off += 2;
                        segments[i] = .{ .slot = sl, .rows = nr, .commit = false };
                        m.slots[sl].start = m.state.streams[sl].pos;
                        m.slots[sl].first = first_row;
                        m.slots[sl].verified = nr;
                        first_row += nr;
                    }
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
                    var off: usize = 0;
                    var any_compacted = false;
                    for (0..h.p0) |_| {
                        const sl = msg.words[off];
                        const plen = msg.words[off + 1];
                        off += 2;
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
                    const sync_ids = msg.words[0..h.p3];
                    if ((h.p1 & 2) != 0) {
                        try m.scratch.h_final.upload(0, m.hLastBytes(h.slot));
                    } else {
                        const rows = msg.words[h.p3..][0..h.p3];
                        try helpers.copyVerifyRows(&m.scratch.h_final, &m.slot_verify_h, h.slot, rows, H, m.stream);
                    }
                    try tree_draft.runDraftSlot(m.model, m.k, &m.state, &m.scratch, m.stream, h.slot, &m.slots[h.slot], sync_ids, h.p2, h.p0, (h.p1 & 1) != 0, &m.graphs, m.sync.tp);
                    try m.sync.tp.check();
                },
                .snap_save => {
                    const saved = try snapshot.save(m.a, &m.state, h.slot, h.p0, m.hLastBytes(h.slot), m.logits(h.slot), 0);
                    try m.sync.peer_snaps.put(m.a, h.a64, saved);
                },
                .snap_restore => {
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
