//! Mistral 5 HIP TP2 collectives (coherent pinned-SHM spin-barrier AllReduce, RCCL, P2P, host) and hot-KV flush.
const std = @import("std");
const hip_api = @import("hip_api.zig");
const tp_plan = @import("tp_plan.zig");
const kv_nvme = @import("kv_nvme.zig");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const comm_p2p = @import("hip_comm_p2p.zig");
const kv_tiered = @import("hip_kv_tiered.zig");

pub const ReduceBuf = enum {
    mixer_out,
    ffn_out,
    latent_out,
};

pub fn initCollectives(eng: anytype, devs: []const hip_api.HipDevice, prefill_chunk_max: usize) void {
    if (devs.len == 2 and eng.policy.shm_ar) {
        const slot_elems = @min(prefill_chunk_max, 16) * (eng.cfg.dim + eng.cfg.moe.expert_latent_dim + 16);
        const slot_bytes = std.mem.alignForward(usize, slot_elems * 2, 256);
        if (eng.hip.hostAllocCoherent(4 * 2 * slot_bytes)) |dbuf| {
            if (eng.hip.hostAllocCoherent(4 * 2 * 64)) |fbuf| {
                var ok = true;
                for (eng.ranks) |*rk| {
                    eng.hip.setDevice(rk.device_id) catch {
                        ok = false;
                        break;
                    };
                    rk.shm_data_dev = eng.hip.hostDevicePtr(dbuf.host) catch {
                        ok = false;
                        break;
                    };
                    rk.shm_flags_dev = eng.hip.hostDevicePtr(fbuf.host) catch {
                        ok = false;
                        break;
                    };
                }
                if (ok) {
                    eng.shm_data = dbuf;
                    eng.shm_flags = fbuf;
                    eng.shm_slot_elems = slot_elems;
                    eng.shm_slot_bytes = slot_bytes;
                } else {
                    eng.hip.hostFree(fbuf.host);
                    eng.hip.hostFree(dbuf.host);
                }
            } else |_| eng.hip.hostFree(dbuf.host);
        } else |_| {}
    }
    if (hip_api.Rccl.tryOpen()) |r| {
        var comms: [tp_plan.max_ranks]hip_api.RcclComm = @splat(null);
        if (r.ncclCommInitAll(&comms, @intCast(devs.len), devs.ptr) == 0) {
            eng.rccl = r;
            eng.rccl_comms = comms;
        } else {
            var rm = r;
            rm.deinit();
        }
    }
    if (devs.len == 2) {
        const ok01 = eng.hip.tryEnablePeer(devs[0], devs[1]);
        const ok10 = eng.hip.tryEnablePeer(devs[1], devs[0]);
        eng.p2p_enabled = ok01 and ok10;
    }
}

fn exchangeFp8Peers(eng: anytype, bytes: usize) !void {
    if (eng.p2p_enabled) {
        const r0 = &eng.ranks[0];
        const r1 = &eng.ranks[1];
        try eng.hip.setDevice(r0.device_id);
        try eng.hip.recordEvent(r0.p2p_ev_ready, r0.stream);
        try eng.hip.setDevice(r1.device_id);
        try eng.hip.recordEvent(r1.p2p_ev_ready, r1.stream);
        try eng.hip.setDevice(r0.device_id);
        try eng.hip.streamWaitEvent(r0.stream, r1.p2p_ev_ready);
        try eng.hip.peerCopyAsync(r1.fp8_ar_recv, r1.device_id, r0.fp8_ar_send, r0.device_id, bytes, r0.stream);
        try eng.hip.recordEvent(r0.p2p_ev_done, r0.stream);
        try eng.hip.setDevice(r1.device_id);
        try eng.hip.streamWaitEvent(r1.stream, r0.p2p_ev_ready);
        try eng.hip.peerCopyAsync(r0.fp8_ar_recv, r0.device_id, r1.fp8_ar_send, r1.device_id, bytes, r1.stream);
        try eng.hip.recordEvent(r1.p2p_ev_done, r1.stream);
        try eng.hip.setDevice(r0.device_id);
        try eng.hip.streamWaitEvent(r0.stream, r1.p2p_ev_done);
        try eng.hip.setDevice(r1.device_id);
        try eng.hip.streamWaitEvent(r1.stream, r0.p2p_ev_done);
        return;
    }
    const r = eng.rccl.?;
    _ = r.ncclGroupStart();
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        const peer: c_int = @intCast(1 - ri);
        if (r.ncclSend(hip_api.u64ToPtr(rk.fp8_ar_send), bytes, hip_api.rccl_dtype_u8, peer, eng.rccl_comms[ri], rk.stream) != 0 or
            r.ncclRecv(hip_api.u64ToPtr(rk.fp8_ar_recv), bytes, hip_api.rccl_dtype_u8, peer, eng.rccl_comms[ri], rk.stream) != 0)
        {
            _ = r.ncclGroupEnd();
            return error.RcclAllReduceFailed;
        }
    }
    if (r.ncclGroupEnd() != 0) return error.RcclAllReduceFailed;
}

/// Zero-CPU-stall bidirectional P2P swap of TP2 row-sharded DSA `topk_indices_buf` halves.
pub fn exchangeTopkHalfPeers(eng: anytype, rows_r0: usize, rows_r1: usize, topk: usize) !void {
    const r0 = &eng.ranks[0];
    const r1 = &eng.ranks[1];
    const b0: usize = rows_r0 * topk * 4;
    const b1: usize = rows_r1 * topk * 4;
    try eng.hip.setDevice(r0.device_id);
    try eng.hip.recordEvent(r0.p2p_ev_ready, r0.stream);
    try eng.hip.setDevice(r1.device_id);
    try eng.hip.recordEvent(r1.p2p_ev_ready, r1.stream);
    try eng.hip.setDevice(r0.device_id);
    try eng.hip.streamWaitEvent(r0.stream, r1.p2p_ev_ready);
    if (b0 > 0) try eng.hip.peerCopyAsync(r1.topk_indices_buf, r1.device_id, r0.topk_indices_buf, r0.device_id, b0, r0.stream);
    try eng.hip.recordEvent(r0.p2p_ev_done, r0.stream);
    try eng.hip.setDevice(r1.device_id);
    try eng.hip.streamWaitEvent(r1.stream, r0.p2p_ev_ready);
    if (b1 > 0) try eng.hip.peerCopyAsync(r0.topk_indices_buf + b0, r0.device_id, r1.topk_indices_buf + b0, r1.device_id, b1, r1.stream);
    try eng.hip.recordEvent(r1.p2p_ev_done, r1.stream);
    try eng.hip.setDevice(r0.device_id);
    try eng.hip.streamWaitEvent(r0.stream, r1.p2p_ev_done);
    try eng.hip.setDevice(r1.device_id);
    try eng.hip.streamWaitEvent(r1.stream, r0.p2p_ev_done);
}

pub fn allReduceBf16(eng: anytype, count: i32, which: ReduceBuf) !void {
    if (eng.world <= 1) return;
    const n: usize = @intCast(count);
    if (comm_p2p.canUseP2pAr(eng, n)) {
        return comm_p2p.launchP2pArBf16(eng, count, .{ selectBuf(&eng.ranks[0], which), selectBuf(&eng.ranks[1], which) });
    }
    const ar_cols: usize = if (which == .latent_out) eng.cfg.moe.expert_latent_dim else eng.cfg.dim;
    if (n > 65536 and ar_cols > 0 and (n % ar_cols) == 0) {
        const ar_rows: i32 = @intCast(n / ar_cols);
        if (comm_p2p.canUseP2pFp8Prefill(eng, ar_rows, @intCast(ar_cols), 0)) {
            return comm_p2p.launchP2pFp8ArBf16(eng, ar_rows, @intCast(ar_cols), .{ selectBuf(&eng.ranks[0], which), selectBuf(&eng.ranks[1], which) });
        }
    }
    const prefer_rccl = (n > 65536 and eng.rccl != null);
    if (!prefer_rccl and eng.policy.shm_ar and eng.world == 2 and eng.shm_data.host.len > 0 and n <= eng.shm_slot_elems) {
        const si: usize = eng.shm_seq & 3;
        eng.shm_seq +%= 1;
        const sb = eng.shm_slot_bytes;
        for (eng.ranks, 0..) |*rk, ri| {
            try eng.hip.setDevice(rk.device_id);
            var pbuf = selectBuf(rk, which);
            var pmy = rk.shm_data_dev + (si * 2 + ri) * sb;
            var ppeer = rk.shm_data_dev + (si * 2 + (1 - ri)) * sb;
            var pfmy = rk.shm_flags_dev + (si * 2 + ri) * 64;
            var pfpeer = rk.shm_flags_dev + (si * 2 + (1 - ri)) * 64;
            var pn: i64 = count;
            var args = [_]?*anyopaque{ &pbuf, &pmy, &ppeer, &pfmy, &pfpeer, &pn };
            try eng.hip.launchOn(rk.stream, rk.k.shm_allreduce_bf16_graph, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        return;
    }
    if (eng.rccl) |r| {
        const cols: usize = if (which == .latent_out) eng.cfg.moe.expert_latent_dim else eng.cfg.dim;
        if (eng.world == 2 and prefer_rccl and (n % cols) == 0 and eng.ranks[0].fp8_ar_send != 0) {
            const ar_rows: usize = n / cols;
            const pack_bytes: usize = std.mem.alignForward(usize, n, 16) + ar_rows * 4;
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                var psrc = selectBuf(rk, which); var pdst = rk.fp8_ar_send; var pr: i32 = @intCast(ar_rows); var pc: i32 = @intCast(cols);
                var args = [_]?*anyopaque{ &psrc, &pdst, &pr, &pc };
                try eng.hip.launchOn(rk.stream, rk.k.bf16_to_fp8_pack, .{ @intCast(ar_rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            }
            _ = r.ncclGroupStart();
            for (eng.ranks, 0..) |*rk, ri| {
                try eng.hip.setDevice(rk.device_id);
                const peer: c_int = @intCast(1 - ri);
                if (r.ncclSend(hip_api.u64ToPtr(rk.fp8_ar_send), pack_bytes, hip_api.rccl_dtype_u8, peer, eng.rccl_comms[ri], rk.stream) != 0 or
                    r.ncclRecv(hip_api.u64ToPtr(rk.fp8_ar_recv), pack_bytes, hip_api.rccl_dtype_u8, peer, eng.rccl_comms[ri], rk.stream) != 0)
                {
                    _ = r.ncclGroupEnd();
                    return error.RcclAllReduceFailed;
                }
            }
            if (r.ncclGroupEnd() != 0) return error.RcclAllReduceFailed;
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                var pbuf = selectBuf(rk, which); var ppeer = rk.fp8_ar_recv; var pr: i32 = @intCast(ar_rows); var pc: i32 = @intCast(cols);
                var args = [_]?*anyopaque{ &pbuf, &ppeer, &pr, &pc };
                try eng.hip.launchOn(rk.stream, rk.k.fp8_peer_add_bf16, .{ @intCast(ar_rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            }
            return;
        }
        _ = r.ncclGroupStart();
        for (eng.ranks, 0..) |*rk, ri| {
            try eng.hip.setDevice(rk.device_id);
            const ptr = selectBuf(rk, which);
            if (r.ncclAllReduce(hip_api.u64ToPtr(ptr), hip_api.u64ToPtr(ptr), n, hip_api.rccl_dtype_bf16, hip_api.rccl_sum, eng.rccl_comms[ri], rk.stream) != 0) {
                _ = r.ncclGroupEnd();
                return error.RcclAllReduceFailed;
            }
        }
        if (r.ncclGroupEnd() != 0) return error.RcclAllReduceFailed;
        return;
    }
    const b0 = selectBuf(&eng.ranks[0], which);
    const b1 = selectBuf(&eng.ranks[1], which);
    if (eng.p2p_enabled) {
        try eng.hip.setDevice(eng.ranks[1].device_id);
        try eng.hip.syncStream(eng.ranks[1].stream);
        try eng.hip.setDevice(eng.ranks[0].device_id);
        try eng.hip.peerCopyAsync(eng.ranks[0].comm_scratch, eng.ranks[0].device_id, b1, eng.ranks[1].device_id, n * 2, eng.ranks[0].stream);
        var pa = b0;
        var pb = eng.ranks[0].comm_scratch;
        var po = b0;
        var pn: i64 = count;
        var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
        try eng.hip.launchOn(eng.ranks[0].stream, eng.ranks[0].k.add_bf16, .{ @intCast((n + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        try eng.hip.peerCopyAsync(b1, eng.ranks[1].device_id, b0, eng.ranks[0].device_id, n * 2, eng.ranks[0].stream);
        try eng.hip.syncStream(eng.ranks[0].stream);
        return;
    }
    try eng.hip.setDevice(eng.ranks[0].device_id);
    try eng.hip.dtohAsync(std.mem.sliceAsBytes(eng.host_reduce_a[0..n]), b0, eng.ranks[0].stream);
    try eng.hip.syncStream(eng.ranks[0].stream);
    try eng.hip.setDevice(eng.ranks[1].device_id);
    try eng.hip.dtohAsync(std.mem.sliceAsBytes(eng.host_reduce_b[0..n]), b1, eng.ranks[1].stream);
    try eng.hip.syncStream(eng.ranks[1].stream);
    for (0..n) |i| {
        const fa: f32 = @bitCast(@as(u32, eng.host_reduce_a[i]) << 16);
        const fb: f32 = @bitCast(@as(u32, eng.host_reduce_b[i]) << 16);
        const u: u32 = @bitCast(fa + fb);
        eng.host_reduce_a[i] = @truncate((u + (((u >> 16) & 1) + 0x7fff)) >> 16);
    }
    const bytes = std.mem.sliceAsBytes(eng.host_reduce_a[0..n]);
    try eng.hip.setDevice(eng.ranks[0].device_id);
    try eng.hip.htodAsync(b0, bytes, eng.ranks[0].stream);
    try eng.hip.setDevice(eng.ranks[1].device_id);
    try eng.hip.htodAsync(b1, bytes, eng.ranks[1].stream);
}

/// Coalesces two BF16 AllReduces into ONE cross-GPU SHM barrier (or one RCCL group for large prefill chunks).
pub fn allReduceBf16Pair(eng: anytype, count_a: i32, which_a: ReduceBuf, count_b: i32, which_b: ReduceBuf) !void {
    if (eng.world <= 1) return;
    const tot: usize = @as(usize, @intCast(count_a)) + @as(usize, @intCast(count_b)) + 4;
    const prefer_rccl = (tot > 98304 and eng.rccl != null);
    if (!prefer_rccl and comm_p2p.canUseP2pAr(eng, tot)) {
        return comm_p2p.launchP2pArPair(eng, count_a, .{ selectBuf(&eng.ranks[0], which_a), selectBuf(&eng.ranks[1], which_a) }, count_b, .{ selectBuf(&eng.ranks[0], which_b), selectBuf(&eng.ranks[1], which_b) });
    }
    if (!prefer_rccl and eng.policy.shm_ar and eng.world == 2 and eng.shm_data.host.len > 0 and tot <= eng.shm_slot_elems) {
        const si: usize = eng.shm_seq & 3;
        eng.shm_seq +%= 1;
        const sb = eng.shm_slot_bytes;
        for (eng.ranks, 0..) |*rk, ri| {
            try eng.hip.setDevice(rk.device_id);
            var pba = selectBuf(rk, which_a);
            var pna: i64 = count_a;
            var pbb = selectBuf(rk, which_b);
            var pnb: i64 = count_b;
            var pmy = rk.shm_data_dev + (si * 2 + ri) * sb;
            var ppeer = rk.shm_data_dev + (si * 2 + (1 - ri)) * sb;
            var pfmy = rk.shm_flags_dev + (si * 2 + ri) * 64;
            var pfpeer = rk.shm_flags_dev + (si * 2 + (1 - ri)) * 64;
            var args = [_]?*anyopaque{ &pba, &pna, &pbb, &pnb, &pmy, &ppeer, &pfmy, &pfpeer };
            try eng.hip.launchOn(rk.stream, rk.k.shm_allreduce_bf16_pair_graph, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        return;
    }
    if (prefer_rccl and eng.world == 2 and eng.rccl != null) {
        try allReduceBf16(eng, count_a, which_a);
        try allReduceBf16(eng, count_b, which_b);
        return;
    }
    if (eng.rccl) |r| {
        _ = r.ncclGroupStart();
        for (eng.ranks, 0..) |*rk, ri| {
            try eng.hip.setDevice(rk.device_id);
            if (r.ncclAllReduce(hip_api.u64ToPtr(selectBuf(rk, which_a)), hip_api.u64ToPtr(selectBuf(rk, which_a)), @intCast(count_a), hip_api.rccl_dtype_bf16, hip_api.rccl_sum, eng.rccl_comms[ri], rk.stream) != 0) {
                _ = r.ncclGroupEnd();
                return error.RcclAllReduceFailed;
            }
            if (r.ncclAllReduce(hip_api.u64ToPtr(selectBuf(rk, which_b)), hip_api.u64ToPtr(selectBuf(rk, which_b)), @intCast(count_b), hip_api.rccl_dtype_bf16, hip_api.rccl_sum, eng.rccl_comms[ri], rk.stream) != 0) {
                _ = r.ncclGroupEnd();
                return error.RcclAllReduceFailed;
            }
        }
        if (r.ncclGroupEnd() != 0) return error.RcclAllReduceFailed;
        return;
    }
    try allReduceBf16(eng, count_a, which_a);
    try allReduceBf16(eng, count_b, which_b);
}

/// Fused FP8-packed bidirectional exchange + `wide_write` + optional next-layer `wide_read_rms_norm`.
pub fn allReduceBf16WideWrite(eng: anytype, rows: i32, which: ReduceBuf, li: usize, is_ffn: bool) !void {
    _ = try allReduceBf16WideWriteNext(eng, rows, which, li, is_ffn, null, 0);
}

pub fn allReduceBf16WideWriteNext(eng: anytype, rows: i32, which: ReduceBuf, li: usize, is_ffn: bool, read_li: ?usize, read_kind: u8) !bool {
    const dim: i32 = @intCast(eng.cfg.dim);
    const n: usize = @as(usize, @intCast(rows)) * eng.cfg.dim;
    if (n > 65536 and comm_p2p.canUseP2pFp8Prefill(eng, rows, dim, 0)) {
        try comm_p2p.launchP2pFp8ArWres(eng, rows, .{ selectBuf(&eng.ranks[0], which), selectBuf(&eng.ranks[1], which) }, li, is_ffn, read_li, read_kind);
        return read_kind != 0;
    }
    if (eng.world == 2 and n > 65536 and (eng.p2p_enabled or eng.rccl != null) and eng.ranks[0].fp8_ar_send != 0) {
        const ar_rows: usize = @intCast(rows);
        const pack_bytes: usize = std.mem.alignForward(usize, n, 16) + ar_rows * 4;
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            var psrc = selectBuf(rk, which); var pdst = rk.fp8_ar_send; var pr = rows; var pc = dim;
            var args = [_]?*anyopaque{ &psrc, &pdst, &pr, &pc };
            try eng.hip.launchOn(rk.stream, rk.k.bf16_to_fp8_pack, .{ @intCast(ar_rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        try exchangeFp8Peers(eng, pack_bytes);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try comm_p2p.fp8PeerAddWideWriteReadNorm(eng, rk, selectBuf(rk, which), li, is_ffn, read_li, read_kind, rows);
        }
        return read_kind != 0;
    }
    if (eng.world > 1) try allReduceBf16(eng, rows * dim, which);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const conn = if (is_ffn) rk.layers[li].ffn_conn else rk.layers[li].attn_conn;
        try hip_ops.wideWriteRows(eng, rk, selectBuf(rk, which), conn, rows);
    }
    return false;
}

/// Fused FP8-packed pair (`mixer_out` + `latent_out`) in 64-CU P2P ring (or NCCL/SDMA) + `wide_write`.
pub fn allReduceBf16PairWideWrite(eng: anytype, rows: i32, li: usize, latent: i32) !bool {
    const dim: i32 = @intCast(eng.cfg.dim);
    const ar_rows: usize = @intCast(rows);
    const cols_a: usize = eng.cfg.dim;
    const cols_b: usize = @intCast(latent);
    const tot = ar_rows * (cols_a + cols_b) + 4;
    if (tot > 98304 and comm_p2p.canUseP2pFp8Prefill(eng, rows, dim, latent)) {
        try comm_p2p.launchP2pFp8ArPairWres(eng, rows, li, latent);
        return true;
    }
    if (eng.world == 2 and tot > 98304 and (eng.p2p_enabled or eng.rccl != null) and eng.ranks[0].fp8_ar_send != 0) {
        const pack_a = std.mem.alignForward(usize, ar_rows * cols_a, 16) + ar_rows * 4;
        const off_b = std.mem.alignForward(usize, pack_a, 16);
        const pack_b = std.mem.alignForward(usize, ar_rows * cols_b, 16) + ar_rows * 4;
        const total_bytes = off_b + pack_b;
        var pr = rows;
        var pca = dim;
        var pcb = latent;
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            var pa = rk.mixer_out;
            var pb = rk.latent_out;
            var pdst = rk.fp8_ar_send;
            var args = [_]?*anyopaque{ &pa, &pca, &pb, &pcb, &pdst, &pr };
            try eng.hip.launchOn(rk.stream, rk.k.bf16_to_fp8_pack_pair, .{ @intCast(ar_rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        try exchangeFp8Peers(eng, total_bytes);
        var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
        var pmf: f32 = eng.cfg.wide_residual.max_forget;
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            const conn = rk.layers[li].attn_conn;
            var pa = rk.mixer_out; var pb = rk.latent_out; var ppeer = rk.fp8_ar_recv; var pst = rk.streams; var pwl = conn.write_logit; var prl = conn.retention_logit;
            var args = [_]?*anyopaque{ &pa, &pb, &ppeer, &pst, &pwl, &prl, &pr, &pca, &pcb, &pnres, &pmf };
            try eng.hip.launchOn(rk.stream, rk.k.fp8_peer_add_pair_wide_write, .{ @intCast(ar_rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        return false;
    }
    if (eng.world > 1) try allReduceBf16Pair(eng, rows * dim, .mixer_out, rows * latent, .latent_out);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try hip_ops.wideWriteRows(eng, rk, rk.mixer_out, rk.layers[li].attn_conn, rows);
    }
    return false;
}

/// Fused P2P (rows 1..256 dim<=4096) or SHM (rows 1..5) AllReduce + wide_write + optional wide_read_rms_norm.
pub fn canFuseArWres(eng: anytype, rows: i32) bool {
    if (eng.world != 2 or !eng.policy.shm_ar or rows < 1) return false;
    const n: usize = @as(usize, @intCast(rows)) * eng.cfg.dim;
    const pair_n: usize = @as(usize, @intCast(rows)) * (eng.cfg.dim + eng.cfg.moe.expert_latent_dim) + 8;
    if (rows <= 256 and eng.cfg.dim <= 4096 and comm_p2p.canUseP2pAr(eng, pair_n)) return true;
    const max_dim: usize = if (rows <= 4) 4096 else 3072;
    return eng.shm_data.host.len > 0 and rows <= 5 and eng.cfg.dim <= max_dim and n <= eng.shm_slot_elems;
}

pub fn launchFusedArPairWres(eng: anytype, rows: i32, li: usize, n_b: i32) !void {
    if (comm_p2p.canUseP2pAr(eng, @as(usize, @intCast(rows)) * eng.cfg.dim + @as(usize, @intCast(n_b)) + 8)) {
        return comm_p2p.launchP2pArPairWres(eng, rows, li, n_b);
    }
    const si: usize = eng.shm_seq & 3;
    eng.shm_seq +%= 1;
    const sb = eng.shm_slot_bytes;
    var pr = rows;
    var pdim: i32 = @intCast(eng.cfg.dim);
    var pnb = n_b;
    var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var pmf: f32 = eng.cfg.wide_residual.max_forget;
    var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        const l = &rk.layers[li];
        var pba = rk.mixer_out;
        var pbb = rk.latent_out;
        var pmy = rk.shm_data_dev + (si * 2 + ri) * sb;
        var ppeer = rk.shm_data_dev + (si * 2 + (1 - ri)) * sb;
        var pfmy = rk.shm_flags_dev + (si * 2 + ri) * 64;
        var pfpeer = rk.shm_flags_dev + (si * 2 + (1 - ri)) * 64;
        var pst = rk.streams;
        var pwl = l.attn_conn.write_logit;
        var prl_w = l.attn_conn.retention_logit;
        var prl_r = l.ffn_conn.read_logit;
        var pnw = l.ffn_norm;
        var pout = rk.ffn_in;
        var args = [_]?*anyopaque{ &pba, &pr, &pdim, &pbb, &pnb, &pmy, &ppeer, &pfmy, &pfpeer, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pnres, &pmf, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.shm_ar_pair_wres_graph, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        if (pout == rk.dense_q_src) rk.clearDenseQuant();
    }
}

pub fn launchFusedArWres(
    eng: anytype,
    rows: i32,
    which: ReduceBuf,
    write_li: usize,
    write_is_ffn: bool,
    read_li: ?usize,
    read_kind: enum { none, attn, ffn, shortcut, final_readout },
) !void {
    if (comm_p2p.canUseP2pAr(eng, @as(usize, @intCast(rows)) * eng.cfg.dim)) {
        const rk_code: u8 = switch (read_kind) { .none => 0, .attn => 1, .ffn => 2, .shortcut => 3, .final_readout => 4 };
        return comm_p2p.launchP2pArWres(eng, rows, .{ selectBuf(&eng.ranks[0], which), selectBuf(&eng.ranks[1], which) }, write_li, write_is_ffn, read_li, rk_code);
    }
    const si: usize = eng.shm_seq & 3;
    eng.shm_seq +%= 1;
    const sb = eng.shm_slot_bytes;
    var pr = rows;
    var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var pdim: i32 = @intCast(eng.cfg.dim);
    var pmf: f32 = eng.cfg.wide_residual.max_forget;
    var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        const wconn = if (write_is_ffn) rk.layers[write_li].ffn_conn else rk.layers[write_li].attn_conn;
        var pbuf = selectBuf(rk, which);
        var pmy = rk.shm_data_dev + (si * 2 + ri) * sb;
        var ppeer = rk.shm_data_dev + (si * 2 + (1 - ri)) * sb;
        var pfmy = rk.shm_flags_dev + (si * 2 + ri) * 64;
        var pfpeer = rk.shm_flags_dev + (si * 2 + (1 - ri)) * 64;
        var pst = rk.streams;
        var pwl = wconn.write_logit;
        var prl_w = wconn.retention_logit;
        var prl_r: u64 = 0;
        var pnw: u64 = 0;
        var pout: u64 = 0;
        switch (read_kind) {
            .none => {},
            .attn => {
                prl_r = rk.layers[read_li.?].attn_conn.read_logit;
                pnw = rk.layers[read_li.?].attn_norm;
                pout = rk.norm_buf;
            },
            .ffn => {
                prl_r = rk.layers[read_li.?].ffn_conn.read_logit;
                pnw = rk.layers[read_li.?].ffn_norm;
                pout = rk.ffn_in;
            },
            .shortcut => {
                prl_r = rk.layers[read_li.?].moe.shortcut_read_logit;
                pnw = rk.layers[read_li.?].moe.shortcut_pre_norm;
                pout = rk.shortcut_buf;
            },
            .final_readout => {
                prl_r = rk.readout_logit;
                pnw = rk.final_norm;
                pout = rk.norm_buf;
            },
        }
        var args = [_]?*anyopaque{ &pbuf, &pmy, &ppeer, &pfmy, &pfpeer, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pr, &pnres, &pdim, &pmf, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.shm_ar_wres_m4_graph, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        if (pout != 0 and pout == rk.dense_q_src) rk.clearDenseQuant();
    }
}

/// Flushes unflushed VRAM hot-window KV tokens `[already..min(token_count, slot_hot))` into the tiered NVMe store.
pub fn flushHotKvToStore(eng: anytype, slot: usize, mqa_layer_idx: usize, mc: *const types.MqaCache, token_count: u32) !void {
    return kv_tiered.flushHotKvToStore(eng, slot, mqa_layer_idx, mc, token_count);
}

/// Gathers top-k FP8 KV entries from tiered host/NVMe store and runs fast tiled WMMA MQA prefill attention.
pub fn finishMqaTieredPrefillAllRanks(eng: anytype, li: usize, slot: usize, start_pos: u32, rows: i32, has_indexer: bool, use_sparse: bool, shard_idx: bool, shard_half: usize, dim: i32) !void {
    return kv_tiered.finishMqaTieredPrefillAllRanks(eng, li, slot, start_pos, rows, has_indexer, use_sparse, shard_idx, shard_half, dim);
}

fn selectBuf(rk: anytype, which: ReduceBuf) u64 {
    return switch (which) {
        .mixer_out => rk.mixer_out,
        .ffn_out => rk.ffn_out,
        .latent_out => rk.latent_out,
    };
}
