//! Muse-Glimmer-1.5-30B CUDA hybrid 3:1 SWA/NoPE verbatim BF16/FP16 KV cache allocator and budget admission.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const tp = @import("cuda_tp.zig");

const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;

/// Owns per-stream 64-bit aligned KV buffers across sliding-window (ring-safe) and full-context NoPE layers.
pub const KvCache = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    config: Config,
    plan: layout.KvPlan,
    streams: usize,
    max_chunk_rows: usize,
    stream_bufs: []DeviceBuffer,
    tp: ?*tp.Link = null, // rank 0 at --tp: its snapshot saves and restores go to the other ranks too

    /// Allocate `streams` chunk-safe verbatim BF16/FP16 KV caches for `context` tokens.
    pub fn init(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        s: cuda.Stream,
        cfg: *const Config,
        context: usize,
        streams: usize,
        max_chunk_rows: usize,
    ) !KvCache {
        if (streams == 0 or max_chunk_rows == 0) return error.UnsupportedOption;
        const plan = try layout.kvPlanForChunk(cfg, context, max_chunk_rows);
        const stream_len = std.math.cast(usize, plan.stream_bytes) orelse return error.OutOfMemory;
        const bufs = try gpa.alloc(DeviceBuffer, streams);
        errdefer gpa.free(bufs);
        var built: usize = 0;
        errdefer for (bufs[0..built]) |*b| b.free();
        for (bufs) |*b| {
            b.* = try DeviceBuffer.alloc(d, stream_len);
            built += 1;
            try b.fill8(0, s.handle);
        }
        try s.synchronize();
        return .{
            .gpa = gpa,
            .d = d,
            .config = cfg.*,
            .plan = plan,
            .streams = streams,
            .max_chunk_rows = max_chunk_rows,
            .stream_bufs = bufs,
        };
    }

    /// Admit `opts` against `free_bytes` (refusing kv8/vision/over-memory) and allocate fitting streams.
    pub fn initWithBudget(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        s: cuda.Stream,
        cfg: *const Config,
        free_bytes: u64,
        opts: layout.ServeOptions,
    ) !KvCache {
        const budget = try layout.fitStreamsForChunk(cfg, free_bytes, opts, opts.max_batch_rows);
        return init(gpa, d, s, cfg, opts.context, budget.streams, opts.max_batch_rows);
    }

    /// Admit `opts` against `remaining_bytes` left AFTER weights and linear workspace are already allocated.
    pub fn initAfterWeights(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        s: cuda.Stream,
        cfg: *const Config,
        remaining_bytes: u64,
        opts: layout.ServeOptions,
    ) !KvCache {
        try layout.admitOptions(cfg, opts);
        const scratch = try layout.scratchBytes(cfg, opts.max_batch_rows);
        const need_base = try std.math.add(u64, scratch, opts.safety_reserve);
        if (need_base >= remaining_bytes) {
            return if (opts.lanes_fixed) error.ParallelPastMemory else error.NoStreamFits;
        }
        const avail_kv = remaining_bytes - need_base;
        const plan = try layout.kvPlanForChunk(cfg, opts.context, opts.max_batch_rows);
        const max_fit: usize = @intCast(avail_kv / plan.stream_bytes);
        if (max_fit == 0) return if (opts.lanes_fixed) error.ParallelPastMemory else error.NoStreamFits;
        if (opts.lanes_fixed and max_fit < opts.lanes) return error.ParallelPastMemory;
        const chosen = @min(opts.lanes, max_fit);
        return init(gpa, d, s, cfg, opts.context, chosen, opts.max_batch_rows);
    }

    pub fn deinit(kv: *KvCache) void {
        for (kv.stream_bufs) |*b| b.free();
        kv.gpa.free(kv.stream_bufs);
        kv.* = undefined;
    }

    pub fn kPtr(kv: *const KvCache, slot: usize, layer: usize) u64 {
        return kv.stream_bufs[slot].ptr + kv.plan.per_layer[layer].k_offset;
    }

    pub fn vPtr(kv: *const KvCache, slot: usize, layer: usize) u64 {
        return kv.stream_bufs[slot].ptr + kv.plan.per_layer[layer].v_offset;
    }

    pub fn slotsForLayer(kv: *const KvCache, layer: usize) u64 {
        return kv.plan.per_layer[layer].slots;
    }

    pub fn ringWindowForLayer(kv: *const KvCache, layer: usize) u32 {
        return if (kv.plan.per_layer[layer].is_full) 0 else @intCast(kv.config.sliding_window);
    }

    pub fn totalBytes(kv: *const KvCache) u64 {
        return kv.plan.stream_bytes * @as(u64, kv.streams);
    }

    pub fn resetSlot(kv: *const KvCache, s: cuda.Stream, slot: usize) !void {
        if (slot >= kv.streams) return error.BadChain;
        try kv.stream_bufs[slot].fill8(0, s.handle);
    }
};
