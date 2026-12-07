//! Mesh relay threads and RDMA send ownership.
const std = @import("std");
const platform = @import("sys");
const layout_mod = @import("pair_layout.zig");
const tpFlag = layout_mod.tpFlag;
const PIPE_FLAG = layout_mod.PIPE_FLAG;
const PICK_FLAG = layout_mod.PICK_FLAG;
const JOBS = 4096;
const GPU_PACKED_BIT: u32 = 0x8000_0000;
const reached = layout_mod.reached;
const raise = @import("pair_mesh.zig").raise;
const spinOrSleep = @import("pair_mesh.zig").spinOrSleep;

pub fn markAllArrived(p: anytype, x: u32, pipe_s: u32, pick_s: u32) void {
    for (0..p.tp) |i| @atomicStore(u64, p.word64(p.l.flags() + tpFlag(@intCast(i))), x, .release);
    @atomicStore(u64, p.word64(p.l.flags() + PIPE_FLAG), pipe_s, .release);
    @atomicStore(u64, p.word64(p.l.flags() + PICK_FLAG), pick_s, .release);
}

pub fn sendOnePeer(p: anytype, dst_tp: u32, next_x: u32, len: u32, gpu_packed: bool) void {
    const ep = p.ep orelse return;
    const src_off = p.l.sendPeer(next_x, p.tp_rank);
    const peer_send = if (gpu_packed or p.tp > 2) p.l.sendPeer(next_x, dst_tp) else src_off;
    if (!gpu_packed and p.tp > 2 and len > 0) @memcpy(p.win[peer_send..][0..len], p.win[src_off..][0..len]);
    ep.writeSignalFrom(p.tp_peers[dst_tp], peer_send, p.l.recv(next_x, p.tp_rank), len, p.l.flags() + tpFlag(p.tp_rank), next_x) catch |err| {
        std.log.err("mesh rank {d}: TP exchange {d} to peer {d} failed: {s}", .{ p.rank, next_x, p.tp_peers[dst_tp], @errorName(err) });
        @import("peer_failure.zig").note(p, err);
    };
}

pub fn peerWorker(h: anytype) void {
    raise();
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
pub fn service(p: anytype) void {
    raise();
    const ep = p.ep orelse return;
    var next_x: u32 = 1;
    var next_pipe: u32 = 1;
    var next_pick: u32 = 1;
    var idle: usize = 0;
    var beat_at: u64 = 0;
    var probe_at: u64 = 0;
    while (!p.stop.load(.acquire)) {
        @import("pair_mesh_alive.zig").tick(p, &beat_at, &probe_at);
        if (p.failed.load(.acquire)) markAllArrived(p, next_x, next_pipe, next_pick);
        var did_work = false;
        // 1. TP all-reduce exchange across all tp-1 peers in parallel (one dedicated sender thread per TB5 link).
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
        // 2. PP hidden-state send to next pipeline stage.
        if (p.next_stage_peer) |peer_id| {
            const posted = @atomicLoad(u32, p.word32(p.l.sync() + layout_mod.SYNC_PIPE_POSTED), .acquire);
            if (reached(posted, next_pipe) and reached(p.pipe_queued.load(.acquire), next_pipe)) {
                did_work = true;
                const len = p.pipe_bytes[next_pipe % JOBS];
                if (!p.failed.load(.acquire)) {
                    ep.writeSignalFrom(peer_id, p.l.pipeSend(next_pipe), p.l.pipeRecv(next_pipe), len, p.l.flags() + PIPE_FLAG, next_pipe) catch |err| {
                        std.log.err("mesh rank {d}: PP send {d} to peer {d} failed: {s}", .{ p.rank, next_pipe, peer_id, @errorName(err) });
                        @import("peer_failure.zig").note(p, err);
                    };
                }
                _ = p.bytes_sent_total.fetchAdd(len, .monotonic);
                if (p.failed.load(.acquire)) markAllArrived(p, next_x, next_pipe, next_pick);
                next_pipe +%= 1;
            }
        }
        // 3. PP final-stage token picks return to rank 0.
        if (p.pp > 1 and p.rank == p.last_stage_rank0) {
            const posted = @atomicLoad(u32, p.word32(p.l.sync() + layout_mod.SYNC_PICK_POSTED), .acquire);
            if (reached(posted, next_pick) and reached(p.pick_queued.load(.acquire), next_pick)) {
                did_work = true;
                const len = p.pick_bytes[next_pick % JOBS];
                if (!p.failed.load(.acquire)) {
                    ep.writeSignalFrom(0, p.l.pickSend(next_pick), p.l.pickRecv(next_pick), len, p.l.flags() + PICK_FLAG, next_pick) catch |err| {
                        std.log.err("mesh rank {d}: PP picks {d} to rank 0 failed: {s}", .{ p.rank, next_pick, @errorName(err) });
                        @import("peer_failure.zig").note(p, err);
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
