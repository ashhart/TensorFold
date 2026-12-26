//! GPU-core-aware host planning for Muse Glimmer's Metal passes: it picks no kernel and changes no arithmetic.
const std = @import("std");
pub const config = @import("config.zig");

/// The smallest Metal 4 tensor GPU (the 10-core M5) sizes a pass when the IORegistry gives no core count.
pub const fallback_cores: u32 = 10;
/// FLOPs a command buffer may give each core: the 2048-row pass seen past 10 s on 40 cores splits 11 ways.
pub const flops_per_core: u64 = 1 << 38;

/// The core count `exl3_projection.takesRows` sizes rows by: the device's own, else the earlier fixed guess.
pub fn exl3Cores(detected: u32, tensor_units: bool) u32 {
    if (detected > 0) return detected;
    return if (tensor_units) 64 else 32;
}

/// FLOPs one command buffer may hold on `cores` cores (0: unknown, sized as `fallback_cores`).
pub fn budget(cores: u32) u64 {
    return @as(u64, if (cores == 0) fallback_cores else cores) * flops_per_core;
}

/// Upper-bound FLOPs of layer `li` over `rows` rows whose keys end at `kv_end`: every row is charged every key.
pub fn layerFlops(c: *const config.Config, li: usize, rows: u32, kv_end: u32) u64 {
    const h: u64 = c.hidden;
    const q: u64 = c.qDim();
    const kv: u64 = c.kvDim();
    const dense = 2 * (h * (2 * q + 2 * kv) + q * h + 3 * h * @as(u64, c.intermediate));
    const keys: u64 = if (c.is_full[li]) kv_end else @min(kv_end, c.sliding_window);
    const attn = keys * 4 * @as(u64, c.n_heads) * c.head_dim;
    return std.math.mul(u64, rows, dense + attn) catch std.math.maxInt(u64);
}

/// Greedy layer grouping under one budget: a group closes before the layer that would overflow it.
pub const Cuts = struct {
    budget: u64,
    held: u64 = 0,

    /// Charges a layer; true when the current buffer must end before it (a lone layer is never split).
    pub fn take(self: *Cuts, cost: u64) bool {
        const cut = self.held > 0 and self.held +| cost > self.budget;
        if (cut) self.held = 0;
        self.held +|= cost;
        return cut;
    }
};

/// Command buffers a pass of `rows` rows ending at `kv_end` takes on `cores` cores.
pub fn bufferCount(c: *const config.Config, rows: u32, kv_end: u32, cores: u32) u32 {
    var cuts: Cuts = .{ .budget = budget(cores) };
    var n: u32 = 1;
    for (0..c.layers) |li| {
        if (cuts.take(layerFlops(c, li, rows, kv_end))) n += 1;
    }
    return n;
}

/// The largest key end of any segment: its slot's position plus the rows it adds.
pub fn kvEnd(streams: anytype, segments: anytype) u32 {
    var end: u32 = 0;
    for (segments) |s| end = @max(end, streams[s.slot].pos + s.rows);
    return end;
}

/// Ends one pass's command buffer between layers and opens the next, so no buffer runs for many seconds.
pub fn Seam(comptime Queue: type) type {
    const Cb = @typeInfo(@TypeOf(Queue.commandBufferUnretained)).@"fn".return_type.?;
    const Enc = @typeInfo(@TypeOf(Cb.compute)).@"fn".return_type.?;
    return struct {
        const Self = @This();

        queue: Queue,
        cb: Cb,
        enc: Enc,
        c: *const config.Config,
        rows: u32,
        kv_end: u32,
        cuts: Cuts,
        buffers: u32 = 1,
        failed: bool = false,

        /// A concurrent encoder on a new unretained command buffer, with layer 0 charged.
        pub fn open(queue: Queue, c: *const config.Config, rows: u32, streams: anytype, segs: anytype, cores: u32) Self {
            const cb = queue.commandBufferUnretained();
            var s: Self = .{
                .queue = queue,
                .cb = cb,
                .enc = cb.compute(.concurrent),
                .c = c,
                .rows = rows,
                .kv_end = kvEnd(streams, segs),
                .cuts = .{ .budget = budget(cores) },
            };
            if (c.layers > 0) _ = s.cuts.take(layerFlops(c, 0, rows, s.kv_end));
            return s;
        }

        /// After layer `li` and its trailing barrier: the encoder its next commands go to.
        pub fn after(s: *Self, li: usize, e: Enc) Enc {
            std.debug.assert(e.id == s.enc.id);
            if (li + 1 >= s.c.layers or !s.cuts.take(layerFlops(s.c, li + 1, s.rows, s.kv_end))) return e;
            const mode = e.dispatchType();
            s.close();
            s.cb = s.queue.commandBufferUnretained();
            s.enc = s.cb.compute(mode);
            s.buffers += 1;
            return s.enc;
        }

        /// Ends and waits the last buffer; false when any buffer of the pass failed.
        pub fn finish(s: *Self) bool {
            s.close();
            return !s.failed;
        }

        fn close(s: *Self) void {
            s.enc.end();
            s.cb.commit();
            s.cb.wait();
            if (s.cb.failure() != null) s.failed = true;
        }
    };
}
