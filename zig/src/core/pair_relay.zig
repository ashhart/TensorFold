//! RDMA relay thread and parallel peer workers for Pair/Mesh TP and PP exchanges.
const std = @import("std");
const platform = @import("sys");
const failure = @import("peer_failure.zig");
const layout_mod = @import("pair_layout.zig");
const pair_mod = @import("pair.zig");

const Pair = pair_mod.Pair;
const PeerTx = pair_mod.PeerTx;
const JOBS = pair_mod.JOBS;
const GPU_PACKED_BIT = pair_mod.GPU_PACKED_BIT;
const BEAT = layout_mod.BEAT;
const reached = layout_mod.reached;
const ticks_per_ms: u64 = 24_000;
const beat_ms: u64 = 1_000;

fn spinOrSleep(spins: *usize, limit: usize) void {
    spins.* += 1;
    if (spins.* > limit) {
        const ts: platform.c.timespec = .{ .sec = 0, .nsec = 20_000 };
        _ = platform.c.nanosleep(&ts, null);
    } else std.atomic.spinLoopHint();
}

pub fn markAllArrived(p: *Pair, x: u32, pipe_s: u32, pick_s: u32) void {
    for (0..p.tp) |i| @atomicStore(u64, p.word64(p.l.flags() + layout_mod.tpFlag(@intCast(i))), x, .release);
    @atomicStore(u64, p.word64(p.l.flags() + layout_mod.PIPE_FLAG), pipe_s, .release);
    @atomicStore(u64, p.word64(p.l.flags() + layout_mod.PICK_FLAG), pick_s, .release);
}

pub fn sendOnePeer(p: *Pair, dst_tp: u32, next_x: u32, len: u32, gpu_packed: bool) void {
    const ep = p.ep orelse return;
    const src_off = p.l.sendPeer(next_x, p.tp_rank);
    const peer_send = if (gpu_packed or p.tp > 2) p.l.sendPeer(next_x, dst_tp) else src_off;
    if (!gpu_packed and p.tp > 2 and len > 0) @memcpy(p.win[peer_send..][0..len], p.win[src_off..][0..len]);
    ep.writeSignalFrom(p.tp_peers[dst_tp], peer_send, p.l.recv(next_x, p.tp_rank), len, p.l.flags() + layout_mod.tpFlag(p.tp_rank), next_x) catch |err| {
        std.log.err("mesh rank {d}: TP exchange {d} to peer {d} failed: {s}", .{ p.rank, next_x, p.tp_peers[dst_tp], @errorName(err) });
        failure.note(p, err);
    };
}

pub fn peerWorker(h: *PeerTx) void {
    pair_mod.raise();
    const p = h.p;
    var last_gen: u32 = 0;
    var idle: usize = 0;
    while (!p.stop.load(.acquire)) {
        const g = h.gen.load(.acquire);
        if (g != last_gen) {
            last_gen = g;
            idle = 0;
            if (!p.failed.load(.acquire)) sendOnePeer(p, h.dst_tp, p.tx_x, p.tx_len, p.tx_packed);
            h.done.store(g, .release);
        } else spinOrSleep(&idle, 1_000_000);
    }
}

/// Relay thread: watches GPU-posted TP/PP sends and fires parallel RDMA write-signals across all TB5 links.
pub fn service(p: *Pair) void {
    pair_mod.raise();
    const ep = p.ep orelse return;
    var next_x: u32 = 1;
    var next_pipe: u32 = 1;
    var next_pick: u32 = 1;
    var idle: usize = 0;
    var beat_at: u64 = 0;
    var probe_at: u64 = 0;
    while (!p.stop.load(.acquire)) {
        if (p.ranks == 2) {
            const now = platform.c.mach_absolute_time();
            if (now -% probe_at >= 24_000) {
                probe_at = now;
                if (failure.poll(p, p.word64(p.l.flags() + layout_mod.tpFlag(p.peer)), next_x -% 1)) |err|
                    std.log.err("pair rank {d}: peer lost: {s}", .{ p.rank, @errorName(err) });
            }
            if (!p.failed.load(.acquire) and (beat_at == 0 or now -% beat_at > beat_ms * ticks_per_ms)) {
                beat_at = now;
                p.beats += 1;
                p.rd.?.signal(p.peer, p.l.flags() + BEAT, p.beats) catch |err| {
                    std.log.err("pair rank {d}: beat {d} failed: {s}", .{ p.rank, p.beats, @errorName(err) });
                    failure.note(p, err);
                };
            }
        }
        var did_work = false;
        if (p.tp > 1) {
            const posted = @atomicLoad(u32, p.word32(p.l.sync() + layout_mod.SYNC_POSTED), .acquire);
            if (reached(posted, next_x) and reached(p.queued.load(.acquire), next_x)) {
                did_work = true;
                const skip_off = p.l.sync() + layout_mod.SYNC_SKIP_BASE + (@as(usize, next_x & 2047) * 4);
                if (@atomicLoad(u32, p.word32(skip_off), .acquire) == next_x) {
                    next_x +%= 1;
                    continue;
                }
                const raw_len = p.bytes[next_x % JOBS];
                const gpu_packed = (raw_len & GPU_PACKED_BIT) != 0;
                const len = raw_len & ~GPU_PACKED_BIT;
                const t0 = platform.c.mach_absolute_time();
                if (!p.failed.load(.acquire)) {
                    if (p.tp == 2) {
                        sendOnePeer(p, p.first_tp_peer, next_x, len, gpu_packed);
                    } else if (len <= p.inline_tx_max) {
                        for (1..p.tp) |step| {
                            sendOnePeer(p, (p.tp_rank + @as(u32, @intCast(step))) % p.tp, next_x, len, gpu_packed);
                        }
                    } else {
                        p.tx_x = next_x;
                        p.tx_len = len;
                        p.tx_packed = gpu_packed;
                        p.tx_gen +%= 1;
                        const g = p.tx_gen;
                        for (&p.peer_tx) |*h| if (h.thread != null) h.gen.store(g, .release);
                        sendOnePeer(p, p.first_tp_peer, next_x, len, gpu_packed);
                        for (&p.peer_tx) |*h| {
                            if (h.thread == null) continue;
                            while (h.done.load(.acquire) != g and !p.stop.load(.acquire)) std.atomic.spinLoopHint();
                        }
                    }
                }
                const dt = platform.c.mach_absolute_time() - t0;
                _ = p.exchanges_total.fetchAdd(1, .monotonic);
                _ = p.bytes_sent_total.fetchAdd(@as(u64, len) * (p.tp - 1), .monotonic);
                _ = p.rdma_send_ns_total.fetchAdd(dt * 1000 / 24, .monotonic);
                if (p.failed.load(.acquire)) markAllArrived(p, next_x, next_pipe, next_pick);
                next_x +%= 1;
            }
        }
        if (p.next_stage_peer) |peer_id| {
            const posted = @atomicLoad(u32, p.word32(p.l.sync() + layout_mod.SYNC_PIPE_POSTED), .acquire);
            if (reached(posted, next_pipe) and reached(p.pipe_queued.load(.acquire), next_pipe)) {
                did_work = true;
                const len = p.pipe_bytes[next_pipe % JOBS];
                if (!p.failed.load(.acquire)) {
                    ep.writeSignalFrom(peer_id, p.l.pipeSend(next_pipe), p.l.pipeRecv(next_pipe), len, p.l.flags() + layout_mod.PIPE_FLAG, next_pipe) catch |err| {
                        std.log.err("mesh rank {d}: PP send {d} to peer {d} failed: {s}", .{ p.rank, next_pipe, peer_id, @errorName(err) });
                        failure.note(p, err);
                    };
                }
                _ = p.bytes_sent_total.fetchAdd(len, .monotonic);
                if (p.failed.load(.acquire)) markAllArrived(p, next_x, next_pipe, next_pick);
                next_pipe +%= 1;
            }
        }
        if (p.pp > 1 and p.rank == p.last_stage_rank0) {
            const posted = @atomicLoad(u32, p.word32(p.l.sync() + layout_mod.SYNC_PICK_POSTED), .acquire);
            if (reached(posted, next_pick) and reached(p.pick_queued.load(.acquire), next_pick)) {
                did_work = true;
                const len = p.pick_bytes[next_pick % JOBS];
                if (!p.failed.load(.acquire)) {
                    ep.writeSignalFrom(0, p.l.pickSend(next_pick), p.l.pickRecv(next_pick), len, p.l.flags() + layout_mod.PICK_FLAG, next_pick) catch |err| {
                        std.log.err("mesh rank {d}: PP picks {d} to rank 0 failed: {s}", .{ p.rank, next_pick, @errorName(err) });
                        failure.note(p, err);
                    };
                }
                if (p.failed.load(.acquire)) markAllArrived(p, next_x, next_pipe, next_pick);
                next_pick +%= 1;
            }
        }
        if (did_work) {
            idle = 0;
        } else spinOrSleep(&idle, 1_000_000);
    }
}
