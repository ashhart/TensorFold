//! `tf-dsv41 front-serve PACK ASSETS LINK_JSON`: TP front stage (layers 0..31) serving the Metal tail over MCDMA RoCE.
const std = @import("std");
const env = @import("sys").environment;
const model = @import("cuda_model.zig");
const ced = @import("ced.zig");
const stage = @import("stage_range.zig");
const rpc = @import("front_rpc.zig");
const geo = @import("handoff/geometry.zig");

const log = std.log.scoped(.dsv41_front);

/// Poll interval while idle between tail requests; healthy peers stay connected across >5 min idle spans.
pub const idle_poll_ns: u64 = 5 * std.time.ns_per_s;

/// Retry initial MCDMA connect timeouts/refusals indefinitely unless `TF_DSV41_FRONT_ONCE=1`.
pub fn shouldRetryConnect(err: anyerror, once: bool) bool {
    return !once and (err == error.Timeout or err == error.ConnectFailed);
}

/// Receive one packet, ignoring poll timeouts while `ep.peerStatus` is null (alive) and returning on fault or drop.
pub fn receiveWithHealthCheck(peer: anytype, ep: anytype, peer_rank: u32, poll_ns: u64) @TypeOf(peer.receive(poll_ns)) {
    while (true) {
        return peer.receive(poll_ns) catch |err| {
            if (err == error.Timeout) {
                var status_buf: [128]u8 = undefined;
                if (ep.peerStatus(peer_rank, &status_buf) == null) continue;
            }
            return err;
        };
    }
}

pub fn main(gpa: std.mem.Allocator, io: std.Io, pack: []const u8, assets: []const u8, link_json: []const u8) !u8 {
    log.info("opening TP front stage (layers 0..{d}) from {s}", .{ stage.front_end - 1, pack });
    const m = try model.Model.open(gpa, io, pack, assets, .{
        .drafts = false,
        .own_prefill = true,
        .front_stage = true,
    });
    defer {
        m.f.stop() catch {};
        m.close();
    }
    if (m.rank() != 0) return error.RankZeroServes;

    const tx = try gpa.alloc(u8, rpc.max_payload);
    defer gpa.free(tx);
    const ids_buf = try gpa.alloc(u32, @intCast(m.f.opts.limit));
    defer gpa.free(ids_buf);
    const kv_pool = try gpa.alloc(rpc.PoolRow, rpc.max_kv_chunk);
    defer gpa.free(kv_pool);
    const kv_keys = try gpa.alloc(rpc.KeyRow, rpc.max_kv_chunk);
    defer gpa.free(kv_keys);
    const res_buf = try gpa.alloc(u16, stage.max_window * rpc.residual_words_per_row);
    defer gpa.free(res_buf);
    const pre_buf = try gpa.alloc(u32, stage.max_window * rpc.premix_words_per_row);
    defer gpa.free(pre_buf);
    const cand_buf = try gpa.alloc(i32, stage.max_window * rpc.cand_blocks);
    defer gpa.free(cand_buf);

    const once = try env.read(bool, "TF_DSV41_FRONT_ONCE", false);
    const timing = try env.read(bool, "TF_DSV41_FRONT_TIMING", false);

    accept_loop: while (true) {
        log.info("connecting MCDMA RoCE link from {s} (waiting for tail stage)", .{link_json});
        var ch = rpc.Channel.open(gpa, io, link_json) catch |err| {
            if (shouldRetryConnect(err, once)) continue :accept_loop;
            return err;
        };
        defer ch.close();
        log.info("MCDMA RoCE connected (rank {d} <-> peer {d}); ready to serve tail stage", .{ ch.cfg.rank, ch.cfg.peer });

        while (true) {
            const rec = receiveWithHealthCheck(&ch.peer, ch.ep, ch.cfg.peer, idle_poll_ns) catch |err| {
                log.warn("recv ended ({s}); resetting front stage", .{@errorName(err)});
                m.f.release() catch {};
                if (once) return 0;
                continue :accept_loop;
            };
            if (rec.payload.len < 4) {
                try ch.release();
                try sendStatus(&ch, .bad_request);
                continue;
            }
            const cmd_raw = rpc.readU32(rec.payload, 0);
            switch (cmd_raw) {
                @backingInt(rpc.Cmd.reset) => {
                    try ch.release();
                    m.f.release() catch |err| {
                        log.err("reset failed: {s}", .{@errorName(err)});
                        try sendStatus(&ch, .failed);
                        continue;
                    };
                    try sendStatus(&ch, .ok);
                },
                @backingInt(rpc.Cmd.prefill) => {
                    try handlePrefill(io, m, &ch, rec.payload, tx, ids_buf, kv_pool, kv_keys, res_buf, pre_buf, cand_buf);
                },
                @backingInt(rpc.Cmd.window) => {
                    try handleWindow(io, m, &ch, rec.payload, tx, ids_buf, kv_pool, kv_keys, res_buf, pre_buf, cand_buf, timing);
                },
                @backingInt(rpc.Cmd.keep) => {
                    try handleKeep(m, &ch, rec.payload);
                },
                @backingInt(rpc.Cmd.shutdown) => {
                    try ch.release();
                    log.info("tail disconnected cleanly; resetting front stage", .{});
                    m.f.release() catch {};
                    if (once) return 0;
                    continue :accept_loop;
                },
                else => {
                    try ch.release();
                    try sendStatus(&ch, .bad_request);
                },
            }
        }
    }
}

fn handlePrefill(
    io: std.Io,
    m: *model.Model,
    ch: *rpc.Channel,
    payload: []const u8,
    tx: []u8,
    ids_buf: []u32,
    kv_pool: []rpc.PoolRow,
    kv_keys: []rpc.KeyRow,
    res_buf: []u16,
    pre_buf: []u32,
    cand_buf: []i32,
) !void {
    if (payload.len < 12) {
        try ch.release();
        try sendStatus(ch, .bad_request);
        return;
    }
    const total = rpc.readU32(payload, 4);
    const tail_have_kv = rpc.readU32(payload, 8);
    if (total == 0 or total > ids_buf.len or payload.len != 12 + @as(usize, total) * 4) {
        try ch.release();
        try sendStatus(ch, .bad_request);
        return;
    }
    @memcpy(std.mem.sliceAsBytes(ids_buf[0..total]), payload[12..][0 .. @as(usize, total) * 4]);
    try ch.release();

    var resumed: usize = 0;
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    const ok: ?anyerror = blk: {
        if (m.f.slot.pending != null) m.f.drop() catch |err| break :blk err;
        if (m.f.slot.pos == 0) {
            if (m.sessions) |ss| {
                resumed = @intCast(ss.resume_(ids_buf[0..total], null) catch |err| break :blk err);
            }
        } else {
            resumed = @intCast(m.f.slot.pos);
        }
        const save_at: ?u64 = if (m.sessions != null) ced.savePoint(total + 1, resumed) else null;
        if (save_at) |s_at| {
            const cut: usize = @intCast(s_at);
            if (cut > resumed) m.f.prefill(ids_buf[resumed..cut]) catch |err| break :blk err;
            _ = m.sessions.?.savePrompt() catch |err| {
                log.warn("savePrompt at {d} skipped: {s}", .{ cut, @errorName(err) });
            };
            if (total > cut) m.f.prefill(ids_buf[cut..total]) catch |err| break :blk err;
        } else if (total > resumed) {
            m.f.prefill(ids_buf[resumed..total]) catch |err| break :blk err;
        }
        m.f.finishPrompt() catch |err| break :blk err;
        break :blk null;
    };
    if (ok) |err| {
        log.err("prefill {d} tokens failed: {s}", .{ total, @errorName(err) });
        try sendStatus(ch, .failed);
        return;
    }
    const pos_end: u32 = @intCast(m.f.slot.pos);
    const tail = ced.tailOf(m.f.slot.pos);
    const has_cand = pos_end > 16384;
    // Only stream layer-20 KV rows the tail does not already hold (always covering [tail.r0, pos_end)).
    const kv_from: u32 = @min(tail_have_kv, @min(@as(u32, @intCast(tail.r0)), pos_end));
    const kv_rows: u32 = pos_end - kv_from;

    var hdr: [24]u8 = undefined;
    rpc.writeU32(&hdr, 0, @backingInt(rpc.Status.ok));
    rpc.writeU32(&hdr, 4, pos_end);
    rpc.writeU32(&hdr, 8, @intCast(tail.r0));
    rpc.writeU32(&hdr, 12, tail.m);
    rpc.writeU32(&hdr, 16, @intFromBool(has_cand));
    rpc.writeU32(&hdr, 20, kv_rows);
    try ch.sendBytes(&hdr);

    var sent_kv: u32 = 0;
    while (sent_kv < kv_rows) {
        const n: u32 = @intCast(@min(rpc.max_kv_chunk, kv_rows - sent_kv));
        try m.f.frontCache(@as(u64, kv_from) + sent_kv, kv_pool[0..n], kv_keys[0..n]);
        rpc.writeU32(tx, 0, n);
        const p_bytes = @as(usize, n) * geo.cuda_record_bytes;
        const k_bytes = @as(usize, n) * geo.cuda_index_fp8_bytes;
        @memcpy(tx[4..][0..p_bytes], std.mem.sliceAsBytes(kv_pool[0..n]));
        @memcpy(tx[4 + p_bytes ..][0..k_bytes], std.mem.sliceAsBytes(kv_keys[0..n]));
        try ch.sendBytes(tx[0 .. 4 + p_bytes + k_bytes]);
        sent_kv += n;
    }

    if (tail.m > 0) {
        const m_usize: usize = tail.m;
        try m.f.frontReplayOutput(tail.m, .{
            .residual = res_buf[0 .. m_usize * rpc.residual_words_per_row],
            .premix = pre_buf[0 .. m_usize * rpc.premix_words_per_row],
            .candidates = if (has_cand) cand_buf[0 .. m_usize * rpc.cand_blocks] else null,
        });
        rpc.writeU32(tx, 0, tail.m);
        rpc.writeU32(tx, 4, @intFromBool(has_cand));
        var off: usize = 8;
        const r_bytes = m_usize * rpc.residual_bytes_per_row;
        const m_bytes = m_usize * rpc.premix_bytes_per_row;
        @memcpy(tx[off..][0..r_bytes], std.mem.sliceAsBytes(res_buf[0 .. m_usize * rpc.residual_words_per_row]));
        off += r_bytes;
        @memcpy(tx[off..][0..m_bytes], std.mem.sliceAsBytes(pre_buf[0 .. m_usize * rpc.premix_words_per_row]));
        off += m_bytes;
        if (has_cand) {
            const c_bytes = m_usize * rpc.cand_bytes_per_row;
            @memcpy(tx[off..][0..c_bytes], std.mem.sliceAsBytes(cand_buf[0 .. m_usize * rpc.cand_blocks]));
            off += c_bytes;
        }
        try ch.sendBytes(tx[0..off]);
    }
    const dt_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;
    log.info("prefill {d} tok (resumed={d}, kv_sent={d}, end={d}, tail={d}, cand={}) in {d:.1} ms ({d:.0} tok/s)", .{ total, resumed, kv_rows, pos_end, tail.m, has_cand, dt_ms, @as(f64, @floatFromInt(total - resumed)) * 1000.0 / @max(dt_ms, 0.1) });
}

fn handleWindow(
    io: std.Io,
    m: *model.Model,
    ch: *rpc.Channel,
    payload: []const u8,
    tx: []u8,
    ids_buf: []u32,
    kv_pool: []rpc.PoolRow,
    kv_keys: []rpc.KeyRow,
    res_buf: []u16,
    pre_buf: []u32,
    cand_buf: []i32,
    timing: bool,
) !void {
    if (payload.len < 20) {
        try ch.release();
        try sendStatus(ch, .bad_request);
        return;
    }
    const expected_pos = rpc.readU32(payload, 4);
    const n = rpc.readU32(payload, 8);
    const want_cand = rpc.readU32(payload, 12) != 0;
    const prev_keep = rpc.readU32(payload, 16);
    if (n == 0 or n > stage.max_window or payload.len != 20 + @as(usize, n) * 4) {
        try ch.release();
        try sendStatus(ch, .bad_request);
        return;
    }
    @memcpy(std.mem.sliceAsBytes(ids_buf[0..n]), payload[20..][0 .. @as(usize, n) * 4]);
    try ch.release();

    if (prev_keep == std.math.maxInt(u32)) {
        if (m.f.slot.pending != null) {
            m.f.drop() catch |err| {
                log.err("piggyback drop failed: {s}", .{@errorName(err)});
                try sendStatus(ch, .failed);
                return;
            };
        }
    } else if (prev_keep != rpc.no_keep) {
        m.f.keep(prev_keep) catch |err| {
            log.err("piggyback keep={d} failed: {s}", .{ prev_keep, @errorName(err) });
            try sendStatus(ch, .failed);
            return;
        };
    } else if (m.f.slot.pending != null) {
        m.f.drop() catch |err| {
            log.err("drop stale pending failed: {s}", .{@errorName(err)});
            try sendStatus(ch, .failed);
            return;
        };
    }
    if (m.f.slot.pos != expected_pos) {
        log.err("window pos mismatch: tail={d} front={d}", .{ expected_pos, m.f.slot.pos });
        try sendStatus(ch, .position_mismatch);
        return;
    }
    const n_usize: usize = n;
    const t_w0: i96 = if (timing) std.Io.Clock.awake.now(io).toNanoseconds() else 0;
    var t_w1: i96 = 0;
    var t_w2: i96 = 0;
    const win_err: ?anyerror = blk: {
        m.f.windowFront(ids_buf[0..n_usize], .{
            .residual = res_buf[0 .. n_usize * rpc.residual_words_per_row],
            .premix = pre_buf[0 .. n_usize * rpc.premix_words_per_row],
            .candidates = if (want_cand) cand_buf[0 .. n_usize * rpc.cand_blocks] else null,
        }) catch |err| break :blk err;
        if (timing) t_w1 = std.Io.Clock.awake.now(io).toNanoseconds();
        m.f.stageCache(kv_pool[0..n_usize], kv_keys[0..n_usize]) catch |err| break :blk err;
        if (timing) t_w2 = std.Io.Clock.awake.now(io).toNanoseconds();
        break :blk null;
    };
    if (win_err) |err| {
        log.err("window n={d} pos={d} failed: {s}", .{ n, expected_pos, @errorName(err) });
        try sendStatus(ch, .failed);
        return;
    }
    rpc.writeU32(tx, 0, @backingInt(rpc.Status.ok));
    rpc.writeU32(tx, 4, n);
    rpc.writeU32(tx, 8, @intFromBool(want_cand));
    var off: usize = 12;
    const p_bytes = n_usize * geo.cuda_record_bytes;
    const k_bytes = n_usize * geo.cuda_index_fp8_bytes;
    const r_bytes = n_usize * rpc.residual_bytes_per_row;
    const m_bytes = n_usize * rpc.premix_bytes_per_row;
    @memcpy(tx[off..][0..p_bytes], std.mem.sliceAsBytes(kv_pool[0..n_usize]));
    off += p_bytes;
    @memcpy(tx[off..][0..k_bytes], std.mem.sliceAsBytes(kv_keys[0..n_usize]));
    off += k_bytes;
    @memcpy(tx[off..][0..r_bytes], std.mem.sliceAsBytes(res_buf[0 .. n_usize * rpc.residual_words_per_row]));
    off += r_bytes;
    @memcpy(tx[off..][0..m_bytes], std.mem.sliceAsBytes(pre_buf[0 .. n_usize * rpc.premix_words_per_row]));
    off += m_bytes;
    if (want_cand) {
        const c_bytes = n_usize * rpc.cand_bytes_per_row;
        @memcpy(tx[off..][0..c_bytes], std.mem.sliceAsBytes(cand_buf[0 .. n_usize * rpc.cand_blocks]));
        off += c_bytes;
    }
    try ch.sendBytes(tx[0..off]);
    if (timing) {
        const t_w3 = std.Io.Clock.awake.now(io).toNanoseconds();
        log.info("front window: pos={d} n={d} keep={d} win={d:.2}ms cache={d:.2}ms send={d:.2}ms", .{
            expected_pos,
            n,
            prev_keep,
            @as(f64, @floatFromInt(t_w1 - t_w0)) / 1e6,
            @as(f64, @floatFromInt(t_w2 - t_w1)) / 1e6,
            @as(f64, @floatFromInt(t_w3 - t_w2)) / 1e6,
        });
    }
}

fn handleKeep(m: *model.Model, ch: *rpc.Channel, payload: []const u8) !void {
    if (payload.len < 8) {
        try ch.release();
        try sendStatus(ch, .bad_request);
        return;
    }
    const accepted = rpc.readU32(payload, 4);
    try ch.release();
    const keep_err: ?anyerror = blk: {
        if (accepted == std.math.maxInt(u32)) {
            if (m.f.slot.pending != null) m.f.drop() catch |err| break :blk err;
        } else {
            m.f.keep(accepted) catch |err| break :blk err;
        }
        break :blk null;
    };
    if (keep_err) |err| {
        log.err("keep accepted={d} failed: {s}", .{ accepted, @errorName(err) });
        try sendStatus(ch, .failed);
        return;
    }
    var resp: [8]u8 = undefined;
    rpc.writeU32(&resp, 0, @backingInt(rpc.Status.ok));
    rpc.writeU32(&resp, 4, @intCast(m.f.slot.pos));
    try ch.sendBytes(&resp);
}

fn sendStatus(ch: *rpc.Channel, st: rpc.Status) !void {
    var resp: [4]u8 = undefined;
    rpc.writeU32(&resp, 0, @backingInt(st));
    try ch.sendBytes(&resp);
}

test "EXL3 stage C2: idle receive survives >5 min of poll timeouts while peerStatus is healthy" {
    const t = std.testing;
    const FakePeer = struct {
        timeouts_left: u32,
        fail_with: ?anyerror = null,
        polls: u32 = 0,
        last_ns: u64 = 0,

        fn receive(self: *@This(), ns: u64) !u32 {
            self.polls += 1;
            self.last_ns = ns;
            if (self.fail_with) |e| return e;
            if (self.timeouts_left > 0) {
                self.timeouts_left -= 1;
                return error.Timeout;
            }
            return 0xCAFE;
        }
    };
    const FakeEp = struct {
        fail_after: ?u32 = null,
        checks: u32 = 0,
        last_peer: u32 = 0,

        fn peerStatus(self: *@This(), peer: u32, buf: []u8) ?[]const u8 {
            self.checks += 1;
            self.last_peer = peer;
            if (self.fail_after) |limit| if (self.checks >= limit) {
                const msg = "peer disconnected";
                @memcpy(buf[0..msg.len], msg);
                return buf[0..msg.len];
            };
            return null;
        }
    };

    // 70 consecutive 5s timeouts (= 350s > 300s idle window) with healthy peerStatus -> receives cleanly.
    var peer = FakePeer{ .timeouts_left = 70 };
    var ep = FakeEp{};
    const got = try receiveWithHealthCheck(&peer, &ep, 2, idle_poll_ns);
    try t.expectEqual(@as(u32, 0xCAFE), got);
    try t.expectEqual(@as(u32, 71), peer.polls);
    try t.expectEqual(@as(u32, 70), ep.checks);
    try t.expectEqual(@as(u32, 2), ep.last_peer);
    try t.expectEqual(idle_poll_ns, peer.last_ns);

    // Dead peer reported on the 3rd health check -> breaks immediately with error.Timeout so accept_loop reconnects.
    var dead_peer = FakePeer{ .timeouts_left = 100 };
    var dead_ep = FakeEp{ .fail_after = 3 };
    try t.expectError(error.Timeout, receiveWithHealthCheck(&dead_peer, &dead_ep, 2, idle_poll_ns));
    try t.expectEqual(@as(u32, 3), dead_peer.polls);
    try t.expectEqual(@as(u32, 3), dead_ep.checks);

    // Non-timeout transport error propagates immediately without consulting peerStatus.
    var broken_peer = FakePeer{ .timeouts_left = 0, .fail_with = error.LinkDown };
    var untouched_ep = FakeEp{};
    try t.expectError(error.LinkDown, receiveWithHealthCheck(&broken_peer, &untouched_ep, 2, idle_poll_ns));
    try t.expectEqual(@as(u32, 0), untouched_ep.checks);

    // Accept loop retry policy.
    try t.expect(shouldRetryConnect(error.Timeout, false));
    try t.expect(shouldRetryConnect(error.ConnectFailed, false));
    try t.expect(!shouldRetryConnect(error.InvalidConfig, false));
    try t.expect(!shouldRetryConnect(error.Timeout, true));
    try t.expect(!shouldRetryConnect(error.ConnectFailed, true));
}
