//! Dory 1.0 Metal state: per_loop KV caches (full contexts and sliding rings) and forward scratch buffers.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const schedule = @import("schedule.zig");
const memory = @import("memory.zig");

pub const promptRowsForRam = memory.promptRowsForRam;
pub const prompt_row_tiers = memory.prompt_row_tiers;

const Config = config.Config;
const Schedule = schedule.Schedule;

/// Widest single-stream verify window (decode path).
pub const window_rows: usize = 16;
/// Default shared decode batch width; larger Macs lift this up to `max_batch_rows` via `batchRowsFor`.
pub const batch_rows: usize = 64;
/// Maximum shared decode/verify batch rows across all Mac tiers (n=16 drafted streams x 16 rows on 128+ GiB hosts).
pub const max_batch_rows: usize = 256;
/// Widest prompt chunk: promptRowsForRam's top tier (over 36 GiB, or RAM unknown); the model holds the one it picked.
pub const prompt_rows: usize = prompt_row_tiers[prompt_row_tiers.len - 1];
/// GPU top-k sampler slice count and max-k matching nemotron_sample.metal / inkling2/sample.metal.
pub const sample_slices: usize = 32;
pub const sample_kmax: usize = 64;

/// RAM-aware decode/verify batch width scaled by device working set.
pub fn batchRowsFor(device: mtl.Device) usize {
    const ws = device.maxWorkingSet();
    if (ws <= (14 << 30)) return batch_rows;
    if (ws <= (64 << 30)) return 128;
    return max_batch_rows;
}

/// RAM-aware prompt prefill chunk width so 8 GB / 16 GB Macs avoid prompt-scratch and sliding-ring bloat.
pub fn promptRowsFor(device: mtl.Device) usize {
    const ws = device.maxWorkingSet();
    if (ws <= (6 << 30)) return 128;
    if (ws <= (14 << 30)) return 256;
    return 1024;
}

/// Fixed key block width for sliding-window decode attention.
pub const sliding_chunk: usize = 256;
/// Maximum decode attention blocks per head.
pub const max_blocks: usize = 544;
/// Longest context supported by full-attention decode blocks (512 blocks of 2048 keys).
pub const max_capacity: usize = 512 * 2048;

/// Monotonic upper bound on full-attention decode key blocks for any stream length up to `capacity`.
pub fn blocksFor(capacity: usize) usize {
    const cap: usize = @max(capacity, @as(usize, 1));
    const ch = fullChunk(cap);
    const full_b = std.math.divCeil(usize, cap, ch) catch max_blocks;
    const worst_sub: usize = if (ch > 256) 128 else full_b;
    return @min(@as(usize, max_blocks), @max(full_b, worst_sub) + 2);
}

/// Sliding ring length: holds window + one prompt chunk, rounded up to 128 (DH=256 NAX BKT=128) so no key block wraps.
pub fn slidingRing(window: usize, chunk_rows: usize) usize {
    return std.mem.alignForward(usize, window + chunk_rows, 128);
}

/// Full-cache slot count rounded up to 128 (DH=256 NAX BKT=128).
pub fn fullSlots(capacity: usize) usize {
    return std.mem.alignForward(usize, capacity, 128);
}

/// Key block width for full-attention decode: at most 128 blocks up to 256K, 256 to 2048 keys each.
pub fn fullChunk(capacity: usize) usize {
    const cap: usize = @max(capacity, @as(usize, 1));
    return std.math.clamp(std.math.ceilPowerOfTwo(usize, std.math.divCeil(usize, cap, 128) catch unreachable) catch 2048, 256, 2048);
}

/// Maximum decode attention key blocks needed for any request up to `capacity` full keys and `c.window` sliding keys.
pub fn neededBlocks(c: Config, capacity: usize) usize {
    const cap: usize = @max(capacity, @as(usize, 1));
    const chunk = fullChunk(cap);
    const need_full: usize = (std.math.divCeil(usize, cap, chunk) catch max_blocks) + 1;
    const full_b: usize = if (chunk > 256) @max(@as(usize, 129), need_full) else need_full;
    const slide_b: usize = (std.math.divCeil(usize, c.window + window_rows, sliding_chunk) catch max_blocks) + 1;
    return @min(max_blocks, @max(@max(full_b, slide_b), @as(usize, 1)));
}

/// RAM-aware split-KV partial row capacity for batched multi-stream decode attention.
pub fn partRowsFor(device: mtl.Device, c: Config, rows: usize, n_blocks: usize) usize {
    const ws = device.maxWorkingSet();
    const min_rows = @min(rows, window_rows);
    if (ws <= (6 << 30)) return min_rows;
    const budget: u64 = if (ws <= (14 << 30)) (144 << 20) else if (ws <= (64 << 30)) (600 << 20) else (1200 << 20);
    const per_row: u64 = @as(u64, c.heads) * @as(u64, @max(n_blocks, 1)) * @as(u64, c.head_dim + 2) * 4;
    const fit: usize = @intCast(@min(@as(u64, rows), budget / @max(per_row, 1)));
    return @max(min_rows, @min(rows, fit));
}

pub const ScratchOptions = struct {
    /// Skip decode attention split-KV partials when prompt attention handles multi-block rows.
    skip_decode_parts: bool = false,
    /// When true, fused EXL3 leaves intermediate BF16 projection buffers as 16 B placeholders.
    fused_exl3: bool = false,
    /// Upper bound on attention key blocks per row (demand-sized from context capacity).
    max_blocks: usize = max_blocks,
    /// True for multi-stream decode/verify scratch, false for single-stream prompt scratch.
    multi_stream: bool = true,
    /// Defer allocating shared FP32 `logits` buffer until first sampled/logprob/grammar request.
    lazy_logits: bool = false,
    /// Override split-KV partial row count (0 selects the RAM-aware default).
    part_rows: usize = 0,
};

/// Bytes of BF16 K and V for one token in one KV cache.
pub fn tokenBytes(c: Config) usize {
    return c.kvDim() * 2 * 2;
}

/// Number of attention caches in the output block of `c`.
pub fn outputCacheCount(c: Config) usize {
    var n: usize = 0;
    for (c.input + c.recurrent..c.sublayers) |i| {
        if (c.kinds[i] != .mlp) n += 1;
    }
    return n;
}

/// Total GPU bytes for one stream Cache at `capacity` positions and `ring` sliding slots.
pub fn cacheBytes(c: Config, sched: Schedule, capacity: usize, ring: usize) u64 {
    return cacheBytesWithR1(c, sched, capacity, ring, false);
}

/// Total GPU bytes for one stream Cache, plus optional r1 cascade buffers when `with_r1`.
pub fn cacheBytesWithR1(c: Config, sched: Schedule, capacity: usize, ring: usize, with_r1: bool) u64 {
    var full_n = sched.cacheCount(.full);
    var slide_n = sched.cacheCount(.sliding);
    var extra_prefix: u64 = 0;
    if (with_r1 and c.loops > 1) {
        for (c.input + c.recurrent..c.sublayers) |i| {
            if (c.kinds[i] == .full) full_n += 1 else if (c.kinds[i] == .sliding) slide_n += 1;
        }
        // r1 prefix reuse buffers: input + state + up to 5 input taps [window_rows, hidden] bf16
        extra_prefix = 7 * @as(u64, window_rows) * c.hidden * 2;
    }
    const kv: u64 = (@as(u64, full_n) * fullSlots(capacity) + @as(u64, slide_n) * ring) * tokenBytes(c);
    return kv + @as(u64, c.vocab) * 4 + extra_prefix;
}

/// Last tapped rows captured for a stream (device buffer slice [rows, taps, hidden] bf16).
pub const Tap = struct {
    buf: ?mtl.Buffer = null,
    off: usize = 0,
    start: u64 = 0,
    rows: usize = 0,
};

pub const Cache = struct {
    kv: mtl.Buffer, // per_loop caches packed: for cache i, K [slots, kvDim] bf16 then V [slots, kvDim] bf16
    logits: mtl.Buffer, // last-row fp32 logits [vocab] (shared)
    r1_prefix_input: ?mtl.Buffer = null, // private bf16 [window_rows, hidden] saved after input block
    r1_prefix_state: ?mtl.Buffer = null, // private bf16 [window_rows, hidden] saved after loop 0
    r1_prefix_taps: ?mtl.Buffer = null, // private bf16 [5, window_rows, hidden] saved input taps
    cache_at: [schedule.max_steps]usize = @splat(0),
    cache_slots: [schedule.max_steps]usize = @splat(0),
    cache_ring: [schedule.max_steps]usize = @splat(0),
    caches: usize,
    out_start: usize = 0,
    r1_out_start: usize = 0,
    r1_out_count: usize = 0,
    kv_dim: usize,
    vocab: usize,
    capacity: usize,
    len: usize = 0,
    r1_p0: usize = 0,
    r1_len: usize = 0,
    r1_ids: [window_rows]u32 = @splat(0),
    r1_out_synced: usize = 0,
    tap: Tap = .{},
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn init(device: mtl.Device, c: Config, sched: Schedule, capacity: usize, sliding_ring: usize) !Cache {
        return initWithR1(device, c, sched, capacity, sliding_ring, false);
    }

    pub fn initWithR1(device: mtl.Device, c: Config, sched: Schedule, capacity: usize, sliding_ring: usize, with_r1: bool) !Cache {
        const use_r1 = with_r1 and c.loops > 1;
        const out_n = outputCacheCount(c);
        const out_start = sched.caches - out_n;
        var out: Cache = .{
            .kv = undefined,
            .logits = undefined,
            .caches = sched.caches,
            .out_start = out_start,
            .r1_out_start = if (use_r1 and out_n > 0) sched.caches else out_start,
            .r1_out_count = out_n,
            .kv_dim = c.kvDim(),
            .vocab = c.vocab,
            .capacity = capacity,
        };
        var off: usize = 0;
        const per_tok = tokenBytes(c);
        for (0..sched.caches) |i| {
            const full = sched.cache_kind[i] == .full;
            const slots = if (full) fullSlots(capacity) else sliding_ring;
            out.cache_at[i] = off;
            out.cache_slots[i] = slots;
            out.cache_ring[i] = if (full) 0 else sliding_ring;
            off += slots * per_tok;
        }
        if (use_r1 and out_n > 0) {
            for (0..out_n) |oi| {
                const src_i = out_start + oi;
                const dst_i = sched.caches + oi;
                const full = sched.cache_kind[src_i] == .full;
                const slots = if (full) fullSlots(capacity) else sliding_ring;
                out.cache_at[dst_i] = off;
                out.cache_slots[dst_i] = slots;
                out.cache_ring[dst_i] = if (full) 0 else sliding_ring;
                off += slots * per_tok;
            }
        }
        out.kv = try device.buffer(@max(off, 16), mtl.ResourceOptions.private);
        errdefer out.kv.deinit();
        out.logits = try device.buffer(@max(c.vocab * 4, 16), mtl.ResourceOptions.shared);
        errdefer out.logits.deinit();
        if (use_r1) {
            const row_bytes = @max(window_rows * c.hidden * 2, 16);
            out.r1_prefix_input = try device.buffer(row_bytes, mtl.ResourceOptions.private);
            errdefer if (out.r1_prefix_input) |b| b.deinit();
            out.r1_prefix_state = try device.buffer(row_bytes, mtl.ResourceOptions.private);
            errdefer if (out.r1_prefix_state) |b| b.deinit();
            out.r1_prefix_taps = try device.buffer(@max(5 * window_rows * c.hidden * 2, 16), mtl.ResourceOptions.private);
        }
        return out;
    }

    pub fn deinit(self: *Cache) void {
        self.setResident(null);
        if (self.r1_prefix_taps) |b| b.deinit();
        if (self.r1_prefix_state) |b| b.deinit();
        if (self.r1_prefix_input) |b| b.deinit();
        self.kv.deinit();
        self.logits.deinit();
    }

    pub fn setResident(self: *Cache, hook: ?mtl.ResidencySet.Follow) void {
        if (self.follow) |f| {
            f.leave(f.ctx, self.kv);
            f.leave(f.ctx, self.logits);
            if (self.r1_prefix_input) |b| f.leave(f.ctx, b);
            if (self.r1_prefix_state) |b| f.leave(f.ctx, b);
            if (self.r1_prefix_taps) |b| f.leave(f.ctx, b);
        }
        self.follow = hook;
        if (hook) |f| {
            f.join(f.ctx, self.kv);
            f.join(f.ctx, self.logits);
            if (self.r1_prefix_input) |b| f.join(f.ctx, b);
            if (self.r1_prefix_state) |b| f.join(f.ctx, b);
            if (self.r1_prefix_taps) |b| f.join(f.ctx, b);
        }
    }

    pub fn keys(self: *const Cache, idx: usize) usize {
        return self.cache_at[idx];
    }

    pub fn values(self: *const Cache, idx: usize) usize {
        return self.cache_at[idx] + self.cache_slots[idx] * self.kv_dim * 2;
    }

    pub fn ring(self: *const Cache, idx: usize) usize {
        return self.cache_ring[idx];
    }
};

pub const Scratch = struct {
    rows: usize,
    logits_rows: usize,
    part_rows: usize = window_rows,
    part_slots: usize,
    max_blocks: usize = max_blocks,
    logits_ready: bool = true,
    ids: mtl.Buffer, // shared u32 [2 * rows] (2-banked for async multi-chunk prefill)
    h: mtl.Buffer, // private bf16 [rows, hidden]
    h2: mtl.Buffer, // private bf16 [rows, hidden]
    state: mtl.Buffer, // private bf16 [rows, hidden]
    input: mtl.Buffer, // private bf16 [rows, hidden]
    out: mtl.Buffer, // private bf16 [rows, hidden]
    q: mtl.Buffer, // private bf16 [rows, qDim]
    k: mtl.Buffer, // private bf16 [rows, kvDim]
    v: mtl.Buffer, // private bf16 [rows, kvDim]
    g: mtl.Buffer, // private bf16 [rows, qDim]
    qn: mtl.Buffer, // private bf16 [rows, qDim]
    att: mtl.Buffer, // private bf16 [rows, qDim]
    gated: mtl.Buffer, // private bf16 [rows, qDim]
    mg: mtl.Buffer, // private bf16 [rows, intermediate]
    mu: mtl.Buffer, // private bf16 [rows, intermediate]
    m: mtl.Buffer, // private bf16 [rows, intermediate]
    raw_logits: mtl.Buffer, // private bf16 [logits_rows, vocab]
    logits: mtl.Buffer, // shared f32 [logits_rows, vocab] (16B placeholder until ensureLogits when lazy_logits=true)
    argmax_id: mtl.Buffer, // shared u32 [logits_rows]
    pm: mtl.Buffer, // private f32 [part_rows * heads * max_blocks]
    pl: mtl.Buffer, // private f32 [part_rows * heads * max_blocks]
    po: mtl.Buffer, // private f32 [part_rows * heads * max_blocks * head_dim]
    rope_cs: mtl.Buffer, // private f32 [2 * rows * head_dim] precomputed cos/sin
    exl3: ?mtl.Buffer = null, // private EXL3 projection scratch
    sample_scratch: ?mtl.Buffer = null, // lazy private fallback scratch for tf_dory_sample_full when exl3 is absent/smaller
    sample_ck: ?mtl.Buffer = null, // lazy private u32 [min(logits_rows, max_batch_rows) * 32 * 64] for FP32 SamplePipes
    sample_ci: ?mtl.Buffer = null, // lazy private u32 [min(logits_rows, max_batch_rows) * 32 * 64] for FP32 SamplePipes
    taps: ?mtl.Buffer = null, // shared tapped hidden states for DFlash2 drafter
    total_bytes: u64 = 0,

    pub const InitOpts = ScratchOptions;

    pub fn partSlots(rows: usize, opts: ScratchOptions) usize {
        if (opts.skip_decode_parts) return 0;
        const cap_blocks: usize = @min(@max(opts.max_blocks, @as(usize, 1)), max_blocks);
        if (opts.part_rows > 0) return @min(rows, opts.part_rows) * cap_blocks;
        const w_rows: usize = @min(rows, window_rows);
        const cap_slots: usize = w_rows * max_blocks;
        if (!opts.multi_stream) return w_rows * cap_blocks;
        const m_rows: usize = @max(rows, window_rows);
        return @min(cap_slots, m_rows * cap_blocks);
    }

    pub fn bytes(c: Config, rows: usize, logits_rows: usize, exl3_bytes: usize) u64 {
        return bytesWith(c, rows, logits_rows, exl3_bytes, .{});
    }

    pub fn bytesOpts(c: Config, rows: usize, logits_rows: usize, exl3_bytes: usize, opts: ScratchOptions) u64 {
        return bytesWith(c, rows, logits_rows, exl3_bytes, opts);
    }

    pub fn bytesWith(c: Config, rows: usize, logits_rows: usize, exl3_bytes: usize, opts: ScratchOptions) u64 {
        const d = c.hidden;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const inter = c.intermediate;
        const qn_rows = std.mem.alignForward(usize, rows, 32);
        const pslots = partSlots(rows, opts);
        const parts = pslots * c.heads;
        const unfused_d: u64 = if (opts.fused_exl3) 16 else @max(rows * d * 2, 16);
        const unfused_qd: u64 = if (opts.fused_exl3) 16 else @max(rows * qd * 2, 16);
        const unfused_kvd: u64 = if (opts.fused_exl3) 16 else @max(rows * kvd * 2, 16);
        const unfused_inter: u64 = if (opts.fused_exl3) 16 else @max(rows * inter * 2, 16);
        var total: u64 = 0;
        total += @max(2 * rows * 4, 16);
        total += 4 * @max(rows * d * 2, 16) + unfused_d;
        total += 3 * unfused_qd + @max(rows * qd * 2, 16) + @max(qn_rows * qd * 2, 16);
        total += 2 * unfused_kvd;
        total += 3 * unfused_inter;
        total += @max(logits_rows * c.vocab * 2, 16);
        total += if (opts.lazy_logits) 16 else @max(logits_rows * c.vocab * 4, 16);
        total += @max(logits_rows * 4, 16);
        if (opts.skip_decode_parts) {
            total += 3 * 16;
        } else {
            total += 2 * @max(parts * 4, 16);
            total += @max(parts * c.head_dim * 4, 16);
        }
        total += @max(2 * rows * c.head_dim * 4, 16);
        if (exl3_bytes > 0) total += @max(exl3_bytes, 16);
        return total;
    }

    pub fn init(device: mtl.Device, c: Config, rows: usize, logits_rows: usize, exl3_bytes: usize) !Scratch {
        return initWith(device, c, rows, logits_rows, exl3_bytes, .{});
    }

    pub fn initOpts(device: mtl.Device, c: Config, rows: usize, logits_rows: usize, exl3_bytes: usize, opts: ScratchOptions) !Scratch {
        return initWith(device, c, rows, logits_rows, exl3_bytes, opts);
    }

    pub fn initWith(device: mtl.Device, c: Config, rows: usize, logits_rows: usize, exl3_bytes: usize, opts: ScratchOptions) !Scratch {
        const d = c.hidden;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const inter = c.intermediate;
        const qn_rows = std.mem.alignForward(usize, rows, 32);
        const cap_blocks: usize = @min(@max(opts.max_blocks, @as(usize, 1)), max_blocks);
        const part_rows: usize = if (opts.skip_decode_parts)
            0
        else if (opts.part_rows > 0)
            @min(rows, opts.part_rows)
        else if (!opts.multi_stream)
            @min(rows, window_rows)
        else
            partRowsFor(device, c, rows, cap_blocks);
        var resolved_opts = opts;
        resolved_opts.part_rows = part_rows;
        const pslots = partSlots(rows, resolved_opts);
        const parts = pslots * c.heads;
        const priv = mtl.ResourceOptions.private;
        const sh = mtl.ResourceOptions.shared;
        const unfused_d: usize = if (opts.fused_exl3) 16 else @max(rows * d * 2, 16);
        const unfused_qd: usize = if (opts.fused_exl3) 16 else @max(rows * qd * 2, 16);
        const unfused_kvd: usize = if (opts.fused_exl3) 16 else @max(rows * kvd * 2, 16);
        const unfused_inter: usize = if (opts.fused_exl3) 16 else @max(rows * inter * 2, 16);

        var s: Scratch = undefined;
        s.rows = rows;
        s.logits_rows = logits_rows;
        s.part_rows = part_rows;
        s.part_slots = pslots;
        s.max_blocks = if (opts.skip_decode_parts) 1 else cap_blocks;
        s.logits_ready = !opts.lazy_logits;
        s.exl3 = null;
        s.sample_scratch = null;
        s.sample_ck = null;
        s.sample_ci = null;
        s.taps = null;
        s.total_bytes = bytesWith(c, rows, logits_rows, exl3_bytes, resolved_opts);

        s.ids = try device.buffer(@max(2 * rows * 4, 16), sh);
        errdefer s.ids.deinit();
        s.h = try device.buffer(@max(rows * d * 2, 16), priv);
        errdefer s.h.deinit();
        s.h2 = try device.buffer(@max(rows * d * 2, 16), priv);
        errdefer s.h2.deinit();
        s.state = try device.buffer(@max(rows * d * 2, 16), priv);
        errdefer s.state.deinit();
        s.input = try device.buffer(@max(rows * d * 2, 16), priv);
        errdefer s.input.deinit();
        s.out = try device.buffer(unfused_d, priv);
        errdefer s.out.deinit();
        s.q = try device.buffer(unfused_qd, priv);
        errdefer s.q.deinit();
        s.k = try device.buffer(unfused_kvd, priv);
        errdefer s.k.deinit();
        s.v = try device.buffer(unfused_kvd, priv);
        errdefer s.v.deinit();
        s.g = try device.buffer(unfused_qd, priv);
        errdefer s.g.deinit();
        s.qn = try device.buffer(@max(qn_rows * qd * 2, 16), priv);
        errdefer s.qn.deinit();
        s.att = try device.buffer(@max(rows * qd * 2, 16), priv);
        errdefer s.att.deinit();
        s.gated = try device.buffer(unfused_qd, priv);
        errdefer s.gated.deinit();
        s.mg = try device.buffer(unfused_inter, priv);
        errdefer s.mg.deinit();
        s.mu = try device.buffer(unfused_inter, priv);
        errdefer s.mu.deinit();
        s.m = try device.buffer(unfused_inter, priv);
        errdefer s.m.deinit();
        s.raw_logits = try device.buffer(@max(logits_rows * c.vocab * 2, 16), priv);
        errdefer s.raw_logits.deinit();
        s.logits = try device.buffer(if (opts.lazy_logits) 16 else @max(logits_rows * c.vocab * 4, 16), sh);
        errdefer s.logits.deinit();
        s.argmax_id = try device.buffer(@max(logits_rows * 4, 16), sh);
        errdefer s.argmax_id.deinit();
        s.pm = try device.buffer(if (opts.skip_decode_parts) 16 else @max(parts * 4, 16), priv);
        errdefer s.pm.deinit();
        s.pl = try device.buffer(if (opts.skip_decode_parts) 16 else @max(parts * 4, 16), priv);
        errdefer s.pl.deinit();
        s.po = try device.buffer(if (opts.skip_decode_parts) 16 else @max(parts * c.head_dim * 4, 16), priv);
        errdefer s.po.deinit();
        s.rope_cs = try device.buffer(@max(2 * rows * c.head_dim * 4, 16), priv);
        errdefer s.rope_cs.deinit();
        if (exl3_bytes > 0) {
            s.exl3 = try device.buffer(@max(exl3_bytes, 16), priv);
        }
        return s;
    }

    pub fn ensureLogits(s: *Scratch, device: mtl.Device, c: Config, follow: ?mtl.ResidencySet.Follow) !mtl.Buffer {
        if (s.logits_ready) return s.logits;
        const need = @max(s.logits_rows * c.vocab * 4, 16);
        const buf = try device.buffer(need, mtl.ResourceOptions.shared);
        if (follow) |f| {
            f.leave(f.ctx, s.logits);
            f.join(f.ctx, buf);
        }
        s.logits.deinit();
        s.logits = buf;
        s.logits_ready = true;
        s.total_bytes += need -| 16;
        return buf;
    }

    /// Return device scratch for `tf_dory_sample_full` C=1024 fallback, reusing `exl3` when large enough.
    pub fn ensureSampleScratch(s: *Scratch, device: mtl.Device, rows: usize, follow: ?mtl.ResidencySet.Follow) !mtl.Buffer {
        const need = @max(rows * 2048 * 4, 8192);
        if (s.exl3) |ex| if (ex.length() >= need) return ex;
        if (s.sample_scratch) |buf| if (buf.length() >= need) return buf;
        const alloc_sz = @max(s.logits_rows * 2048 * 4, need);
        const buf = try device.buffer(alloc_sz, mtl.ResourceOptions.private);
        if (s.sample_scratch) |old| {
            if (follow) |f| f.leave(f.ctx, old);
            s.total_bytes -|= old.length();
            old.deinit();
        }
        if (follow) |f| f.join(f.ctx, buf);
        s.sample_scratch = buf;
        s.total_bytes += alloc_sz;
        return buf;
    }

    /// Lazily allocate private top-k slice buffers for FP32 `SamplePipes` (`encodeSampleDraws`).
    pub fn ensureSampleTopk(s: *Scratch, device: mtl.Device, rows: usize, follow: ?mtl.ResidencySet.Follow) !void {
        const need_rows: usize = @min(@max(s.logits_rows, rows), max_batch_rows);
        const need = @max(need_rows * sample_slices * sample_kmax * 4, 16);
        if (s.sample_ck != null and s.sample_ci != null and s.sample_ck.?.length() >= need) return;
        const ck = try device.buffer(need, mtl.ResourceOptions.private);
        errdefer ck.deinit();
        const ci = try device.buffer(need, mtl.ResourceOptions.private);
        errdefer ci.deinit();
        if (s.sample_ck) |old| {
            if (follow) |f| f.leave(f.ctx, old);
            s.total_bytes -|= old.length();
            old.deinit();
        }
        if (s.sample_ci) |old| {
            if (follow) |f| f.leave(f.ctx, old);
            s.total_bytes -|= old.length();
            old.deinit();
        }
        if (follow) |f| {
            f.join(f.ctx, ck);
            f.join(f.ctx, ci);
        }
        s.sample_ck = ck;
        s.sample_ci = ci;
        s.total_bytes += 2 * need;
    }

    pub fn deinit(s: *Scratch) void {
        if (s.taps) |b| b.deinit();
        if (s.sample_ci) |b| b.deinit();
        if (s.sample_ck) |b| b.deinit();
        if (s.sample_scratch) |b| b.deinit();
        if (s.exl3) |b| b.deinit();
        s.rope_cs.deinit();
        s.po.deinit();
        s.pl.deinit();
        s.pm.deinit();
        s.argmax_id.deinit();
        s.logits.deinit();
        s.raw_logits.deinit();
        s.m.deinit();
        s.mu.deinit();
        s.mg.deinit();
        s.gated.deinit();
        s.att.deinit();
        s.qn.deinit();
        s.g.deinit();
        s.v.deinit();
        s.k.deinit();
        s.q.deinit();
        s.out.deinit();
        s.input.deinit();
        s.state.deinit();
        s.h2.deinit();
        s.h.deinit();
        s.ids.deinit();
    }

    pub fn setResident(s: *Scratch, hook: mtl.ResidencySet.Follow, on: bool) void {
        inline for (.{ s.ids, s.h, s.h2, s.state, s.input, s.out, s.q, s.k, s.v, s.g, s.qn, s.att, s.gated, s.mg, s.mu, s.m, s.raw_logits, s.logits, s.argmax_id, s.pm, s.pl, s.po, s.rope_cs }) |buf| {
            if (on) hook.join(hook.ctx, buf) else hook.leave(hook.ctx, buf);
        }
        if (s.exl3) |b| if (on) hook.join(hook.ctx, b) else hook.leave(hook.ctx, b);
        if (s.sample_scratch) |b| if (on) hook.join(hook.ctx, b) else hook.leave(hook.ctx, b);
        if (s.sample_ck) |b| if (on) hook.join(hook.ctx, b) else hook.leave(hook.ctx, b);
        if (s.sample_ci) |b| if (on) hook.join(hook.ctx, b) else hook.leave(hook.ctx, b);
        if (s.taps) |b| if (on) hook.join(hook.ctx, b) else hook.leave(hook.ctx, b);
    }
};
