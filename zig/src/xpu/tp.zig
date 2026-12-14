//! Multi-GPU Level Zero P2P collectives (TP=1, 2, 4) on Intel Xe2 using cross-device events and a 4-slot P2P ring.
const std = @import("std");
const ze = @import("ze");
const tp_sp = @import("tp_sp.zig");

pub const SpSlice = tp_sp.SpSlice;
pub const spSlice = tp_sp.spSlice;
pub const RsPlan = tp_sp.RsPlan;
pub const rsPlan = tp_sp.rsPlan;
pub const RsSlices = tp_sp.RsSlices;

pub const MAX_TP = 4;
pub const RING_SLOTS = 4;
pub const MAX_PIPE_STEPS = 256; // 64 layers * 2 collectives = 128 steps per forward; 256 leaves ample headroom
/// Threshold above which 2-shot P2P ReduceScatter + DMA AllGather replaces 1-shot P2P AllReduce.
pub const RS_THRESHOLD_BYTES: usize = 512 * 1024;
/// XPU_TP_SPIN=1: max floats per spin AllReduce (48 rows of up to 2560); larger prompt chunks use events.
pub const SPIN_MAX_ROWS: usize = 48;
pub const SPIN_MAX_F32: usize = SPIN_MAX_ROWS * 2560;
/// Spin flag buffer layout in u32 words (64B stride): 0=flag, 16=epoch, 64..831=row flags, 832..1599=row epochs.
pub const SPIN_FLAG_AT: usize = 0;
pub const SPIN_EPOCH_AT: usize = 16;
pub const SPIN_ROW_FLAG_BASE: usize = 64;
pub const SPIN_ROW_EPOCH_BASE: usize = SPIN_ROW_FLAG_BASE + SPIN_MAX_ROWS * 16;
pub const SPIN_FLAG_WORDS: usize = SPIN_ROW_EPOCH_BASE + SPIN_MAX_ROWS * 16;
pub const SPIN_WG: usize = 256;
pub const SPIN_HC_NORM_WG: usize = 256;

/// True when an AllReduce of `count_f32` floats runs on the spin kernel: spin mode on, TP=2, and within cap.
pub fn spinEligible(spin_mode: bool, tp: usize, count_f32: usize) bool {
    return spin_mode and tp == 2 and count_f32 > 0 and count_f32 <= SPIN_MAX_F32 and count_f32 % 4 == 0;
}

/// True when a fused TP=2 spin AllReduce + HC writeback + RMSNorm call is eligible.
pub fn spinHcNormEligibleArgs(spin_mode: bool, tp: usize, rows: usize, dims: usize) bool {
    return spin_mode and tp == 2 and rows >= 1 and rows <= SPIN_MAX_ROWS and (dims == 2048 or dims == 2560) and rows * dims <= SPIN_MAX_F32;
}

/// The receive slot of epoch `ep` (tp.cl: `ep & 1`).
pub fn spinSlot(ep: u32) u32 {
    return ep & 1;
}

/// The spin loop's exit test in tp.cl: the peer's flag has reached `ep` (wrap-safe signed difference).
pub fn spinArrived(flag: u32, ep: u32) bool {
    return @as(i32, @bitCast(flag -% ep)) >= 0;
}

/// The rank-ordered sum of tp2_allreduce_f32_spin: rank 0 adds peer to its own, rank 1 its own to rank 0's.
pub fn spinSum(rank: usize, mine: f32, peer: f32) f32 {
    return if (rank == 0) mine + peer else peer + mine;
}

pub const Kernels = struct {
    ar2_f16: ze.H,
    ar4_f16: ze.H,
    rs2_f16: ze.H,
    rs4_f16: ze.H,
    ar2_bf16: ze.H,
    ar4_bf16: ze.H,
    ar2_f32: ze.H,
    ar4_f32: ze.H,
    rs4_f32: ze.H,
};

pub const TpComm = struct {
    tp: usize,
    max_bytes: usize,
    rs_cap: usize = 0,
    paired_f32: bool = false,
    peer_uncompressed: bool = false,
    send_buf: [MAX_TP][RING_SLOTS]*anyopaque = undefined,
    rs_buf: [MAX_TP][RING_SLOTS]*anyopaque = undefined,
    k: [MAX_TP]Kernels = undefined,
    // [step * 2 * MAX_TP + kind * MAX_TP + rank], kind 0 = send ready, kind 1 = rs ready
    events: [MAX_PIPE_STEPS * 2 * MAX_TP]ze.H = @splat(null),
    step: usize = 0,
    mods: [MAX_TP]ze.H = @splat(null),
    // XPU_TP_SPIN=1 (enableSpin): peer-store AllReduce with device epoch flags and no Level Zero events
    spin_mode: bool = false,
    spin_used: bool = false,
    spin_k: [MAX_TP]ze.H = @splat(null),
    spin_hc_norm_k: [MAX_TP]ze.H = @splat(null),
    recv_buf: [MAX_TP]*anyopaque = undefined,
    hc_recv_buf: [MAX_TP]*anyopaque = undefined,
    flag_buf: [MAX_TP]*anyopaque = undefined,
    spin_err: []u32 = &.{},

    pub const InitOpts = struct {
        paired_f32: bool = false,
        peer_uncompressed: bool = false,
    };

    pub fn init(gpus: []ze.Gpu, tp_bin: []const u8, max_bytes: usize) !TpComm {
        return initWith(gpus, tp_bin, max_bytes, .{});
    }

    /// Two physical ranks may each publish two contiguous FP32 partials for the four-rank summation order.
    pub fn initPartitions(gpus: []ze.Gpu, tp_bin: []const u8, max_bytes: usize, paired_f32: bool) !TpComm {
        return initWith(gpus, tp_bin, max_bytes, .{ .paired_f32 = paired_f32 });
    }

    /// Initializes collectives with optional paired FP32 partitions and opt-in uncompressed peer ring buffers.
    pub fn initWith(gpus: []ze.Gpu, tp_bin: []const u8, max_bytes: usize, opts: InitOpts) !TpComm {
        if (gpus.len != 1 and gpus.len != 2 and gpus.len != 4) return error.InvalidTpDegree;
        if (opts.paired_f32 and gpus.len != 2) return error.InvalidTpDegree;
        var c: TpComm = .{
            .tp = gpus.len,
            .max_bytes = (max_bytes + 4095) / 4096 * 4096,
            .paired_f32 = opts.paired_f32,
            .peer_uncompressed = opts.peer_uncompressed,
        };
        if (c.tp == 1) return c;

        const send_bytes = c.max_bytes * @as(usize, if (opts.paired_f32) 2 else 1);
        const rs_cap = (c.max_bytes / c.tp + 4095) / 4096 * 4096;
        c.rs_cap = rs_cap;
        for (gpus, 0..) |*g, r| {
            for (0..RING_SLOTS) |s| {
                c.send_buf[r][s] = if (opts.peer_uncompressed) try g.deviceAllocUncompressed(send_bytes) else try g.deviceAlloc(send_bytes);
                c.rs_buf[r][s] = if (opts.peer_uncompressed) try g.deviceAllocUncompressed(rs_cap) else try g.deviceAlloc(rs_cap);
            }
            const m = try g.module(tp_bin);
            c.mods[r] = m;
            c.k[r] = .{
                .ar2_f16 = try loadK(g, m, "tp2_allreduce_f16"),
                .ar4_f16 = try loadK(g, m, "tp4_allreduce_f16"),
                .rs2_f16 = try loadK(g, m, "tp2_rs_f16"),
                .rs4_f16 = try loadK(g, m, "tp4_rs_f16"),
                .ar2_bf16 = try loadK(g, m, "tp2_allreduce_bf16"),
                .ar4_bf16 = try loadK(g, m, "tp4_allreduce_bf16"),
                .ar2_f32 = try loadK(g, m, "tp2_allreduce_f32"),
                .ar4_f32 = try loadK(g, m, "tp4_allreduce_f32"),
                .rs4_f32 = try loadK(g, m, "tp4_rs_f32"),
            };
        }
        // Make all ring buffers P2P-resident on every peer device in the shared context.
        for (gpus) |*g_dst| {
            for (0..c.tp) |r_src| {
                for (0..RING_SLOTS) |s| {
                    try g_dst.makeResident(c.send_buf[r_src][s], send_bytes);
                    try g_dst.makeResident(c.rs_buf[r_src][s], rs_cap);
                }
            }
        }
        try ze.Gpu.sharedEvents(gpus, c.events[0 .. MAX_PIPE_STEPS * 2 * c.tp]);
        return c;
    }

    fn loadK(g: *ze.Gpu, m: ze.H, name: [*:0]const u8) !ze.H {
        const k = try g.kernel(m, name);
        try ze.check(g.api.zeKernelSetGroupSize(k, 256, 1, 1));
        try g.indirect(k);
        return k;
    }

    /// XPU_TP_SPIN=1 on TP=2 (unpaired): allocates uncompressed P2P receive slots and epoch flags on both ranks.
    pub fn enableSpin(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !void {
        if (c.tp != 2 or c.paired_f32 or c.spin_mode) return;
        const recv_bytes = 2 * SPIN_MAX_F32 * 4;
        const flag_bytes = SPIN_FLAG_WORDS * 4;
        const err_bytes = MAX_TP * 16 * 4;
        const err_ptr: [*]u32 = @ptrCast(@alignCast(try gpus[0].hostAlloc(err_bytes)));
        c.spin_err = err_ptr[0 .. MAX_TP * 16];
        @memset(c.spin_err, 0);
        for (gpus, 0..) |*g, r| {
            c.recv_buf[r] = try g.deviceAllocUncompressed(recv_bytes);
            c.hc_recv_buf[r] = try g.deviceAllocUncompressed(recv_bytes);
            c.flag_buf[r] = try g.deviceAllocUncompressed(flag_bytes);
            c.spin_k[r] = try loadK(g, c.mods[r], "tp2_allreduce_f32_spin");
            c.spin_hc_norm_k[r] = try loadK(g, c.mods[r], "tp2_allreduce_hc_norm_spin");
        }
        for (gpus) |*g_dst| {
            for (0..c.tp) |r_src| {
                try g_dst.makeResident(c.recv_buf[r_src], recv_bytes);
                try g_dst.makeResident(c.hc_recv_buf[r_src], recv_bytes);
                try g_dst.makeResident(c.flag_buf[r_src], flag_bytes);
            }
        }
        var zeros: [SPIN_FLAG_WORDS]u32 = @splat(0);
        for (gpus, lists, 0..) |*g, l, r| {
            try ze.check(g.api.zeCommandListAppendMemoryCopy(l, c.flag_buf[r], &zeros, flag_bytes, null, 0, null));
            try ze.check(g.api.zeCommandListHostSynchronize(l, std.math.maxInt(u64)));
        }
        c.spin_mode = true;
    }

    fn flagWord(c: *const TpComm, r: usize, at: usize) *anyopaque {
        return @ptrFromInt(@intFromPtr(c.flag_buf[r]) + at * 4);
    }

    fn spinAllReduceF32(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src: [MAX_TP]*anyopaque, dst: []const *anyopaque, count_f32: usize) !void {
        const n4: i32 = @intCast(count_f32 / 4);
        const slot_n4: i32 = @intCast(SPIN_MAX_F32 / 4);
        const one: ze.GroupCount = .{ .x = 1 };
        for (0..2) |r| {
            const g = &gpus[r];
            const k = c.spin_k[r];
            const peer = 1 - r;
            try g.arg(k, 0, src[r]);
            try g.arg(k, 1, c.recv_buf[peer]);
            try g.arg(k, 2, c.recv_buf[r]);
            try g.arg(k, 3, c.flagWord(peer, SPIN_FLAG_AT));
            try g.arg(k, 4, c.flagWord(r, SPIN_FLAG_AT));
            try g.arg(k, 5, c.flagWord(r, SPIN_EPOCH_AT));
            try g.arg(k, 6, @as(*anyopaque, @ptrCast(&c.spin_err[r * 16])));
            try g.arg(k, 7, dst[r]);
            try g.arg(k, 8, n4);
            try g.arg(k, 9, slot_n4);
            try g.arg(k, 10, @as(i32, @intCast(r)));
            try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &one, null, 0, null));
        }
        c.spin_used = true;
    }

    /// True when this TpComm can run the fused TP=2 spin AllReduce + HC writeback + RMSNorm kernel.
    pub fn spinHcNormEligible(c: *const TpComm, rows: usize, dims: usize) bool {
        return !c.paired_f32 and spinHcNormEligibleArgs(c.spin_mode, c.tp, rows, dims);
    }

    /// Queues tp2_allreduce_hc_norm_spin: fused TP=2 spin AllReduce + 4-stream HC writeback + RMSNorm.
    pub fn allReduceHcNormSpin(
        c: *TpComm,
        gpus: []ze.Gpu,
        lists: []const ze.H,
        src_opt: ?[]const *anyopaque,
        h_ptrs: []const *anyopaque,
        inj_ptrs: []const *anyopaque,
        scale_ptrs: []const *anyopaque,
        norm_ptrs: []const *anyopaque,
        eps: f32,
        rows: usize,
        dims: usize,
    ) !void {
        if (!c.spinHcNormEligible(rows, dims)) return error.InvalidAllReduceSize;
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const s = c.step;
        const slot = s % RING_SLOTS;
        c.step += 1;
        const slot_n4: i32 = @intCast(SPIN_MAX_F32 / 4);
        const d_i: i32 = @intCast(dims);
        const groups: ze.GroupCount = .{ .x = @intCast(rows) };
        for (0..2) |r| {
            const g = &gpus[r];
            const k = c.spin_hc_norm_k[r];
            const peer = 1 - r;
            const src_r = if (src_opt) |so| so[r] else c.send_buf[r][slot];
            try g.arg(k, 0, src_r);
            try g.arg(k, 1, c.hc_recv_buf[peer]);
            try g.arg(k, 2, c.hc_recv_buf[r]);
            try g.arg(k, 3, c.flagWord(peer, SPIN_ROW_FLAG_BASE));
            try g.arg(k, 4, c.flagWord(r, SPIN_ROW_FLAG_BASE));
            try g.arg(k, 5, c.flagWord(r, SPIN_ROW_EPOCH_BASE));
            try g.arg(k, 6, @as(*anyopaque, @ptrCast(&c.spin_err[r * 16])));
            try g.arg(k, 7, h_ptrs[r]);
            try g.arg(k, 8, inj_ptrs[r]);
            try g.arg(k, 9, scale_ptrs[r]);
            try g.arg(k, 10, norm_ptrs[r]);
            try g.arg(k, 11, eps);
            try g.arg(k, 12, d_i);
            try g.arg(k, 13, slot_n4);
            try g.arg(k, 14, @as(i32, @intCast(r)));
            try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 0, null));
        }
        c.spin_used = true;
    }

    /// Rank `r`'s current P2P send buffer so the preceding GEMM can write directly into it without an extra copy.
    pub fn currentSendBuf(c: *const TpComm, r: usize) *anyopaque {
        return c.send_buf[r][c.step % RING_SLOTS];
    }

    pub fn secondSendBuf(c: *const TpComm, r: usize) *anyopaque {
        std.debug.assert(c.paired_f32);
        return @ptrFromInt(@intFromPtr(c.currentSendBuf(r)) + c.max_bytes);
    }

    pub fn readyEv(c: *TpComm, s: usize, r: usize) ze.H {
        return c.events[(s * 2 + 0) * c.tp + r];
    }

    pub fn nextStep(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !usize {
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const s = c.step;
        c.step += 1;
        return s;
    }

    fn rsEv(c: *TpComm, s: usize, r: usize) ze.H {
        return c.events[(s * 2 + 1) * c.tp + r];
    }

    /// Synchronizes all `gpus` command lists and resets all consumed pipeline events on the host.
    pub fn syncAll(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !void {
        for (gpus, lists) |*g, l| {
            try ze.check(g.api.zeCommandListHostSynchronize(l, std.math.maxInt(u64)));
        }
        if (c.tp > 1 and c.step > 0) {
            const total_evs = c.step * 2 * c.tp;
            for (c.events[0..total_evs]) |ev| {
                try ze.check(gpus[0].api.zeEventHostReset(ev));
            }
            c.step = 0;
        }
        if (c.spin_used) {
            c.spin_used = false;
            for (0..c.tp) |r| if (c.spin_err[r * 16] != 0) {
                std.log.err("XPU_TP_SPIN: rank {d} waited past the watchdog for its peer; the AllReduce result is invalid", .{r});
                c.spin_err[r * 16] = 0;
                return error.TpSpinTimeout;
            };
        }
    }

    /// Rendezvous the in-order device lists around reads of peer-owned storage.
    pub fn peerBarrier(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !void {
        if (c.tp == 1) return;
        if (c.step == MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        var ready: [MAX_TP]ze.H = undefined;
        for (gpus, lists, 0..) |*gpu, list, rank| {
            ready[rank] = c.readyEv(c.step, rank);
            try ze.check(gpu.api.zeCommandListAppendSignalEvent(list, ready[rank]));
        }
        c.step += 1;
        for (gpus, lists) |*gpu, list| {
            try ze.check(gpu.api.zeCommandListAppendWaitOnEvents(list, @intCast(c.tp), &ready));
        }
    }

    /// Publish each rank's preceding writes before peers consume them on the same ordered lists.
    pub fn barrier(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !void {
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const s = c.step;
        c.step += 1;
        var waits: [MAX_TP]ze.H = undefined;
        for (gpus, lists, 0..) |*g, list, rk| {
            waits[rk] = c.readyEv(s, rk);
            try ze.check(g.api.zeCommandListAppendSignalEvent(list, waits[rk]));
        }
        for (gpus, lists) |*g, list| try ze.check(g.api.zeCommandListAppendBarrier(list, null, @intCast(c.tp), &waits));
    }

    /// Queues an async cross-GPU FP16 AllReduce from `src_opt` (or `currentSendBuf(r)` if null) into `dst[r]`.
    pub fn allReduceF16(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src_opt: ?[]const *anyopaque, dst: []const *anyopaque, count_f16: usize) !void {
        if (c.tp == 1) {
            if (src_opt) |src| if (src[0] != dst[0]) {
                try ze.check(gpus[0].api.zeCommandListAppendMemoryCopy(lists[0], dst[0], src[0], count_f16 * 2, null, 0, null));
            };
            return;
        }
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const bytes = count_f16 * 2;
        if (bytes > c.max_bytes or count_f16 % 4 != 0) return error.InvalidAllReduceSize;

        const s = c.step;
        const slot = s % RING_SLOTS;
        c.step += 1;

        var waits: [MAX_TP]ze.H = undefined;
        for (0..c.tp) |r| {
            const sb = c.send_buf[r][slot];
            if (src_opt) |src| if (src[r] != sb) {
                try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], sb, src[r], bytes, null, 0, null));
            };
            const ev = c.readyEv(s, r);
            try ze.check(gpus[r].api.zeCommandListAppendSignalEvent(lists[r], ev));
            waits[r] = ev;
        }

        const n4: u32 = @intCast(count_f16 / 4);
        const use_rs = bytes > RS_THRESHOLD_BYTES and (n4 % @as(u32, @intCast(c.tp)) == 0);

        if (!use_rs) {
            const groups: ze.GroupCount = .{ .x = (n4 + 255) / 256 };
            for (0..c.tp) |r| {
                const g = &gpus[r];
                if (c.tp == 2) {
                    const k = c.k[r].ar2_f16;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, dst[r]);
                    try g.arg(k, 3, @as(i32, @intCast(n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 2, &waits));
                } else {
                    const k = c.k[r].ar4_f16;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, c.send_buf[2][slot]);
                    try g.arg(k, 3, c.send_buf[3][slot]);
                    try g.arg(k, 4, dst[r]);
                    try g.arg(k, 5, @as(i32, @intCast(n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 4, &waits));
                }
            }
        } else {
            const slice_n4: u32 = n4 / @as(u32, @intCast(c.tp));
            const slice_bytes: usize = @as(usize, slice_n4) * 8;
            const groups: ze.GroupCount = .{ .x = (slice_n4 + 255) / 256 };
            var rs_waits: [MAX_TP]ze.H = undefined;
            for (0..c.tp) |r| {
                const g = &gpus[r];
                const off4: i32 = @intCast(@as(u32, @intCast(r)) * slice_n4);
                const rev = c.rsEv(s, r);
                rs_waits[r] = rev;
                if (c.tp == 2) {
                    const k = c.k[r].rs2_f16;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, c.rs_buf[r][slot]);
                    try g.arg(k, 3, off4);
                    try g.arg(k, 4, @as(i32, @intCast(slice_n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, rev, 2, &waits));
                } else {
                    const k = c.k[r].rs4_f16;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, c.send_buf[2][slot]);
                    try g.arg(k, 3, c.send_buf[3][slot]);
                    try g.arg(k, 4, c.rs_buf[r][slot]);
                    try g.arg(k, 5, off4);
                    try g.arg(k, 6, @as(i32, @intCast(slice_n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, rev, 4, &waits));
                }
            }
            for (0..c.tp) |r| {
                // Local slice first (already ordered on lists[r]), then cyclic ring so peers run 1:1 bidirectional DMA.
                const local_dst: *anyopaque = @ptrFromInt(@intFromPtr(dst[r]) + r * slice_bytes);
                try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], local_dst, c.rs_buf[r][slot], slice_bytes, null, 0, null));
                for (1..c.tp) |step| {
                    const src_r = (r + step) % c.tp;
                    const dst_slice: *anyopaque = @ptrFromInt(@intFromPtr(dst[r]) + src_r * slice_bytes);
                    try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], dst_slice, c.rs_buf[src_r][slot], slice_bytes, null, 1, rs_waits[src_r..].ptr));
                }
            }
        }
    }

    /// Queues an asynchronous cross-GPU deterministic FP32 AllReduce (used by FlashNext / FP32 partials).
    pub fn allReduceF32(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src_opt: ?[]const *anyopaque, dst: []const *anyopaque, count_f32: usize) !void {
        if (c.paired_f32 and src_opt != null) return error.InvalidAllReduceSize;
        if (c.tp == 1) {
            if (src_opt) |src| if (src[0] != dst[0]) {
                try ze.check(gpus[0].api.zeCommandListAppendMemoryCopy(lists[0], dst[0], src[0], count_f32 * 4, null, 0, null));
            };
            return;
        }
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const bytes = count_f32 * 4;
        if (bytes > c.max_bytes or count_f32 % 4 != 0) return error.InvalidAllReduceSize;

        const s = c.step;
        const slot = s % RING_SLOTS;
        c.step += 1;

        if (!c.paired_f32 and spinEligible(c.spin_mode, c.tp, count_f32)) {
            var src: [MAX_TP]*anyopaque = undefined;
            for (0..c.tp) |r| src[r] = if (src_opt) |so| so[r] else c.send_buf[r][slot];
            return c.spinAllReduceF32(gpus, lists, src, dst, count_f32);
        }

        var waits: [MAX_TP]ze.H = undefined;
        for (0..c.tp) |r| {
            const sb = c.send_buf[r][slot];
            if (src_opt) |src| if (src[r] != sb) {
                try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], sb, src[r], bytes, null, 0, null));
            };
            const ev = c.readyEv(s, r);
            try ze.check(gpus[r].api.zeCommandListAppendSignalEvent(lists[r], ev));
            waits[r] = ev;
        }

        const n4: u32 = @intCast(count_f32 / 4);
        const use_rs = c.tp == 4 and bytes > RS_THRESHOLD_BYTES and (n4 % 4 == 0);
        if (!use_rs) {
            const groups: ze.GroupCount = .{ .x = (n4 + 255) / 256 };
            for (0..c.tp) |r| {
                const g = &gpus[r];
                if (c.tp == 2 and !c.paired_f32) {
                    const k = c.k[r].ar2_f32;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, dst[r]);
                    try g.arg(k, 3, @as(i32, @intCast(n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 2, &waits));
                } else {
                    const k = c.k[r].ar4_f32;
                    const a = c.send_buf[0][slot];
                    const b = c.send_buf[1][slot];
                    const parts: [4]*anyopaque = if (c.paired_f32)
                        .{ a, @ptrFromInt(@intFromPtr(a) + c.max_bytes), b, @ptrFromInt(@intFromPtr(b) + c.max_bytes) }
                    else
                        .{ a, b, c.send_buf[2][slot], c.send_buf[3][slot] };
                    for (parts, 0..) |part, idx| try g.arg(k, @intCast(idx), part);
                    try g.arg(k, 4, dst[r]);
                    try g.arg(k, 5, @as(i32, @intCast(n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, @intCast(c.tp), &waits));
                }
            }
        } else {
            const slice_n4: u32 = n4 / 4;
            const slice_bytes: usize = @as(usize, slice_n4) * 16;
            const groups: ze.GroupCount = .{ .x = (slice_n4 + 255) / 256 };
            var rs_waits: [MAX_TP]ze.H = undefined;
            for (0..4) |r| {
                const g = &gpus[r];
                const off4: i32 = @intCast(@as(u32, @intCast(r)) * slice_n4);
                const rev = c.rsEv(s, r);
                rs_waits[r] = rev;
                const k = c.k[r].rs4_f32;
                try g.arg(k, 0, c.send_buf[0][slot]);
                try g.arg(k, 1, c.send_buf[1][slot]);
                try g.arg(k, 2, c.send_buf[2][slot]);
                try g.arg(k, 3, c.send_buf[3][slot]);
                try g.arg(k, 4, c.rs_buf[r][slot]);
                try g.arg(k, 5, off4);
                try g.arg(k, 6, @as(i32, @intCast(slice_n4)));
                try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, rev, 4, &waits));
            }
            for (0..4) |r| {
                const local_dst: *anyopaque = @ptrFromInt(@intFromPtr(dst[r]) + r * slice_bytes);
                try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], local_dst, c.rs_buf[r][slot], slice_bytes, null, 0, null));
                for (1..4) |step| {
                    const src_r = (r + step) % 4;
                    const dst_slice: *anyopaque = @ptrFromInt(@intFromPtr(dst[r]) + src_r * slice_bytes);
                    try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], dst_slice, c.rs_buf[src_r][slot], slice_bytes, null, 1, rs_waits[src_r..].ptr));
                }
            }
        }
    }

    pub fn spFits(c: *const TpComm, rows: usize, dims: usize) bool {
        return tp_sp.spFits(c, rows, dims);
    }

    pub fn barrierEvents(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !void {
        return tp_sp.barrierEvents(c, gpus, lists);
    }

    pub fn reduceScatterPushF32(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, rows: usize, dims: usize) !RsSlices {
        return tp_sp.reduceScatterPushF32(c, gpus, lists, rows, dims, RING_SLOTS);
    }

    pub fn allGatherBf16Direct(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, bufs: []const *anyopaque, rows: usize, dims: usize) !void {
        return tp_sp.allGatherBf16Direct(c, gpus, lists, bufs, rows, dims);
    }

    pub fn pushToRank0(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src_rk1: *anyopaque, bytes: usize) !*anyopaque {
        return tp_sp.pushToRank0(c, gpus, lists, src_rk1, bytes, RING_SLOTS);
    }

    pub fn broadcastRowBf16(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src_rk1: *anyopaque, dsts_rk0: []const *anyopaque, bytes: usize) !void {
        return tp_sp.broadcastRowBf16(c, gpus, lists, src_rk1, dsts_rk0, bytes, RING_SLOTS);
    }
};
